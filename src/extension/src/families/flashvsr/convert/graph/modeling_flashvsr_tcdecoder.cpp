// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/graph/modeling_flashvsr_tcdecoder.hpp"

#include "modeling/ops/nn.hpp"
#include "modeling/ops/ops.hpp"
#include "modeling/ops/shape.hpp"
#include "modeling/weights/weight_loader.hpp"
#include "modeling/weights/weight_source.hpp"

#include <nlohmann/json.hpp>

#include <cmath>
#include <openvino/core/except.hpp>
#include <openvino/op/assign.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/read_value.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/util/variable.hpp>
#include <openvino/openvino.hpp>

// DESIGN NOTE -- DFS/LIFO work-queue replication.
//
// `apply_model_with_memblocks(parallel=False)` (`$DATA/torch_ref/TCDecoder.py`) processes a
// `work_queue` via `xt, i = work_queue.pop(0)` (pop the FRONT) and, after applying schedule op `i`,
// re-inserts the result via `work_queue.insert(0, TWorkItem(xt_new, i+1))` (insert at the FRONT).
// Popping and re-inserting at the SAME end makes this a LIFO stack, not a FIFO queue: item `t=0`'s
// continuation is always processed immediately next, before item `t=1` is ever touched, so `t=0`
// runs to full completion (recursively depth-first through all 27 schedule ops, including every
// `TGrow`-induced branch) before `t=1` starts. A `TGrow` with `stride>1` produces multiple
// children; the reference pushes them via `for xt_next in reversed(chunks): work_queue.insert(0,
// ...)`, which (insert-at-front, repeated) actually preserves `chunks`' ORIGINAL order at the front
// of the queue (the `reversed()` is an implementation detail of using repeated front-inserts to get
// forward order, not a semantic reversal) -- i.e. `chunks[0]` is processed (to completion) before
// `chunks[1]`.
//
// This file reproduces the identical order using a plain `std::vector`-backed stack
// (`push_back`/`pop_back`, i.e. LIFO from the back instead of the front -- topologically identical
// to the reference's front-LIFO): to make `pop_back()` yield items in the reference's front-to-back
// reading order, every point that would `insert(0, ...)` a list of items here instead
// `push_back()`s that same list in REVERSE order (so the first logical item ends up on top of the
// stack, popped first) -- this exactly mirrors the reference's own `reversed(...)` calls, item for
// item. Getting this order right matters because `MemBlock`'s `mem[i]` is a single running value
// mutated in visitation order across ALL work items that reach schedule index `i` (from any `t` or
// `TGrow`-expanded sub-branch) -- a different visitation order changes which `past` value a given
// `MemBlock` invocation sees, i.e. produces numerically different (silently wrong) output.
//
// All of this happens at GRAPH-BUILD time here (each "work item" is a distinct `ov::Output<Node>`
// slice of the input, not a runtime tensor), because `T` (`num_latent_frames`) is a static,
// per-compiled-graph constant -- the same "two graphs, not a dynamic dim" call already made for the
// `dit` role's `f=6`/`f=2` shapes.

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

void set_name(const std::shared_ptr<ov::Node>& node, const std::string& name) {
    node->output(0).set_names({name});
    node->set_friendly_name(name);
}

constexpr int64_t kSliceToEnd = 1LL << 30;

int32_t as_int(const nlohmann::json& args, const std::string& key, int32_t fallback = 0) {
    if (args.contains(key) && args.at(key).is_number()) {
        return args.at(key).get<int32_t>();
    }
    return fallback;
}

// `args.kernel_size` / `args.padding` are always `[k, k]` / `[p, p]` (square) in
// `tcdecoder_layers.json`; only the first entry is read (asserted equal to the second at
// construction time via `FlashvsrTcDecoderConfig::validate()`'s schedule-shape checks... actually
// no such check exists there, so this helper defensively falls back to the first entry rather than
// assuming a specific array length).
int32_t as_first_int(const nlohmann::json& args, const std::string& key, int32_t fallback) {
    if (args.contains(key) && args.at(key).is_array() && !args.at(key).empty()) {
        return args.at(key).front().get<int32_t>();
    }
    return fallback;
}

}  // namespace

FlashvsrTcDecoder::FlashvsrTcDecoder(BuilderContext& ctx, const FlashvsrTcDecoderConfig& cfg, Module* parent)
    : Module("tc_decoder", ctx, parent), cfg_(cfg) {
    auto schedule = nlohmann::json::parse(cfg_.schedule_json_str);
    OPENVINO_ASSERT(schedule.is_array(), "FlashvsrTcDecoder: schedule must be a JSON array");

    const size_t n = schedule.size();
    layers_.resize(n);
    weight_.assign(n, nullptr);
    bias_.assign(n, nullptr);
    conv2_weight_.assign(n, nullptr);
    conv2_bias_.assign(n, nullptr);
    conv4_weight_.assign(n, nullptr);
    conv4_bias_.assign(n, nullptr);
    skip_weight_.assign(n, nullptr);

    int32_t next_mem_slot = 0;
    for (size_t i = 0; i < n; ++i) {
        const auto& op = schedule[i];
        const std::string cls = op.value("class", std::string());
        const std::string prefix = op.value("weight_key_prefix", std::string());
        const auto& args = op.contains("args") ? op.at("args") : nlohmann::json::object();

        LayerSpec spec;
        spec.cls = cls;

        if (cls == "Conv2d") {
            spec.in_channels = as_int(args, "in_channels");
            spec.out_channels = as_int(args, "out_channels");
            spec.kernel = as_first_int(args, "kernel_size", 3);
            spec.padding = as_first_int(args, "padding", spec.kernel / 2);
            spec.has_bias = args.value("bias", false);
            weight_[i] = &register_parameter(prefix + ".weight");
            if (spec.has_bias) {
                bias_[i] = &register_parameter(prefix + ".bias");
            }
        } else if (cls == "IdentityConv2d") {
            spec.in_channels = as_int(args, "channels");
            spec.out_channels = spec.in_channels;
            spec.kernel = as_first_int(args, "kernel_size", 3);
            spec.padding = spec.kernel / 2;
            spec.has_bias = args.value("bias", false);
            weight_[i] = &register_parameter(prefix + ".weight");
            if (spec.has_bias) {
                bias_[i] = &register_parameter(prefix + ".bias");
            }
        } else if (cls == "TGrow") {
            spec.in_channels = as_int(args, "n_f");
            spec.tgrow_or_upsample_scale = as_int(args, "stride", 1);
            spec.out_channels = spec.in_channels * spec.tgrow_or_upsample_scale;
            weight_[i] = &register_parameter(prefix + ".conv.weight");
        } else if (cls == "Upsample") {
            spec.tgrow_or_upsample_scale = static_cast<int32_t>(std::lround(args.value("scale_factor", 1.0)));
        } else if (cls == "MemBlock") {
            spec.in_channels = as_int(args, "n_in");
            spec.out_channels = as_int(args, "n_out");
            spec.mem_has_skip_conv = args.value("has_skip_conv", false);
            spec.mem_slot = next_mem_slot++;
            weight_[i] = &register_parameter(prefix + ".conv.0.weight");
            bias_[i] = &register_parameter(prefix + ".conv.0.bias");
            conv2_weight_[i] = &register_parameter(prefix + ".conv.2.weight");
            conv2_bias_[i] = &register_parameter(prefix + ".conv.2.bias");
            conv4_weight_[i] = &register_parameter(prefix + ".conv.4.weight");
            conv4_bias_[i] = &register_parameter(prefix + ".conv.4.bias");
            if (spec.mem_has_skip_conv) {
                skip_weight_[i] = &register_parameter(prefix + ".skip.weight");
            }
        } else if (cls == "ReLU" || cls == "Clamp") {
            // No weights, no shape-affecting args.
        } else {
            OPENVINO_THROW("FlashvsrTcDecoder: unsupported schedule op class '", cls, "' at index ", i);
        }

        layers_[i] = spec;
    }

    OPENVINO_ASSERT(static_cast<size_t>(next_mem_slot) == cfg_.mem_state_indices.size(),
                    "FlashvsrTcDecoder: found ",
                    next_mem_slot,
                    " MemBlock ops in the schedule but mem_state_indices has ",
                    cfg_.mem_state_indices.size(),
                    " entries");

    // Real weight keys (`tcdecoder.f32.safetensors`) are flat ("decoder.5.conv.0.weight", ...) with
    // no top-level "tc_decoder." prefix; mirrors `lq_proj_in`/`dit`'s own empty-match prepend rule.
    packed_mapping().rules.push_back({"", full_path() + "."});
}

// `PixelShuffle3d(ff, hh, ww).forward` (`$DATA/torch_ref/TCDecoder.py`): `rearrange(x, 'b c (f ff)
// (h hh) (w ww) -> b (c ff hh ww) f h w').transpose(1, 2)`. Unlike `lq_proj_in`'s `ff=1` variant
// (where the temporal axis is untouched by the split), `tc_decoder`'s `ff=4` genuinely splits the
// input video's frame axis into `(f, ff)` -- `f` becomes the decoder's own timestep count (matched
// against `num_latent_frames` by the caller), `ff` is folded into the channel axis alongside
// `hh`/`ww`. The `F % ff != 0` replicate-pad fallback in the reference (for a caller that hands in
// a non-aligned frame count) is intentionally NOT implemented (see the header's scope note) --
// `num_latent_frames * pixel_shuffle_ff` is asserted against the actual input shape instead of
// silently padding.
//
// D2: `H`/`W` (`h_total`/`w_total` below) are no longer read via `get_length()` -- the
// `cond_video` `Parameter`'s spatial dims are dynamic (see `build_tc_decoder_model`), so `h`/`w`
// (the post-pixel-shuffle spatial dims) are derived at graph-build time via `shape::dim`/`Divide`
// on the actual runtime input, exactly like `lq_proj_in::pixel_shuffle` (D1's legal-shape contract
// guarantees they divide evenly). `c`/`f_total` stay static reads: channel count and the frame axis
// are NOT part of the dynamic-shape scope (frame count `T` is kept as two static graph variants),
// so both remain compile-time constants on the `Parameter`.
Tensor FlashvsrTcDecoder::pixel_shuffle_cond(const Tensor& cond, int64_t num_latent_frames) const {
    const auto& shape = cond.output().get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() == 5,
                    "FlashvsrTcDecoder::pixel_shuffle_cond expects a rank-5 (B,C,F,H,W) input");
    const int64_t c = shape[1].get_length();
    const int64_t f_total = shape[2].get_length();
    const int64_t ff = cfg_.pixel_shuffle_ff;
    const int64_t hh = cfg_.pixel_shuffle_hh;
    const int64_t ww = cfg_.pixel_shuffle_ww;
    OPENVINO_ASSERT(f_total == num_latent_frames * ff,
                    "FlashvsrTcDecoder: cond_video frame count (",
                    f_total,
                    ") must equal num_latent_frames*pixel_shuffle_ff (",
                    num_latent_frames * ff,
                    ") -- no F%ff!=0 padding fallback is implemented, see header scope note");

    auto* op_ctx = cond.context();
    auto c_c = ops::const_vec(op_ctx, std::vector<int64_t>{c});
    auto f_c = ops::const_vec(op_ctx, std::vector<int64_t>{num_latent_frames});
    auto ff_c = ops::const_vec(op_ctx, std::vector<int64_t>{ff});
    auto hh_c = ops::const_vec(op_ctx, std::vector<int64_t>{hh});
    auto ww_c = ops::const_vec(op_ctx, std::vector<int64_t>{ww});
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    // `H`/`W` are guaranteed (D1) to be exact multiples of `hh`/`ww`, so this integer division is
    // always exact.
    auto h_dim = std::make_shared<ov::op::v1::Divide>(shape::dim(cond, 3), hh_c);
    auto w_dim = std::make_shared<ov::op::v1::Divide>(shape::dim(cond, 4), ww_c);

    auto reshaped = cond.reshape(shape::make({one_c, c_c, f_c, ff_c, h_dim, hh_c, w_dim, ww_c}));
    // axes before permute: [B(0), C(1), f(2), ff(3), h(4), hh(5), w(6), ww(7)]
    // target 'b (c ff hh ww) f h w': group (C, ff, hh, ww), keep f, h, w.
    auto permuted = reshaped.permute({0, 1, 3, 5, 7, 2, 4, 6});
    auto merged_c = ops::const_vec(op_ctx, std::vector<int64_t>{c * ff * hh * ww});
    auto merged = permuted.reshape(shape::make({one_c, merged_c, f_c, h_dim, w_dim}));
    // `.transpose(1, 2)`: (B, C', f, h, w) -> (B, f, C', h, w), i.e. NTCHW.
    return merged.permute({0, 2, 1, 3, 4});
}

Tensor FlashvsrTcDecoder::apply_memblock(size_t i, const Tensor& x, const Tensor& past) const {
    auto cat = ops::concat({x, past}, /*axis=*/1);
    auto h = ops::nn::conv2d(cat, weight_[i]->value(), bias_[i]->value(), {1, 1}, {1, 1}, {1, 1});
    h = ops::nn::relu(h);
    h = ops::nn::conv2d(h, conv2_weight_[i]->value(), conv2_bias_[i]->value(), {1, 1}, {1, 1}, {1, 1});
    h = ops::nn::relu(h);
    h = ops::nn::conv2d(h, conv4_weight_[i]->value(), conv4_bias_[i]->value(), {1, 1}, {1, 1}, {1, 1});
    Tensor skip_out =
        layers_[i].mem_has_skip_conv ? ops::nn::conv2d(x, skip_weight_[i]->value(), {1, 1}, {0, 0}, {0, 0}) : x;
    return ops::nn::relu(h + skip_out);
}

Tensor FlashvsrTcDecoder::apply_tgrow(size_t i, const Tensor& x) const {
    // `TGrow.forward`: `conv(x).reshape(-1, C, H, W)` -- the reshape is a no-op given the conv
    // already produced `(N, C*stride, H, W)`; the actual "grow" (splitting into `stride` separate
    // timesteps) happens in the caller (`apply_model_with_memblocks`'s `.chunk(stride, dim=1)`),
    // reproduced by `forward()`'s work-queue loop, not here.
    return ops::nn::conv2d(x, weight_[i]->value(), {1, 1}, {0, 0}, {0, 0});
}

// `apply_tgrow(i, x).chunk(stride, dim=1)[chunk]`, built WITHOUT ever materializing the full
// `stride * n_f`-channel conv output. A convolution's output channels are independent, so
//     conv(x, W)[:, k*c : (k+1)*c]  ==  conv(x, W[k*c : (k+1)*c])
// exactly (no bias here, and output-channel slicing is exact for any kernel/padding). Slicing the
// WEIGHT instead of the activation is a build-time edit of a constant subgraph that
// `ConstantFolding` collapses, so the runtime graph just gets `stride` independent convolutions.
//
// WHY NOT slice/split the activation (which is what this used to do):
//   * `ov::opset13::Slice` lowers to the GPU's `strided_slice`, whose only kernel requires `bfyx`,
//     forcing a full blocked->bfyx `Reorder` of the conv output. At the last two decoder stages
//     that output is (1,256,1152,1920) f16 = 1080 MB, so each site paid 1080 MB for layout alone.
//   * `ov::op::v1::Split` (GPU `crop`) avoids the reorder but MISCOMPUTES this graph on GPU in f16:
//     measured against an f32 run of the same model, the `Slice` form is within 3e-3 while the
//     `Split` form is off by 0.4 on `frames` and ~0.19 on `mem_state_out.7`/`.8`.
// Splitting the weight sidesteps both: no layout reorder, no `crop`, and the 1080 MB intermediate
// never exists in the first place.
Tensor FlashvsrTcDecoder::apply_tgrow_chunk(size_t i, const Tensor& x, int32_t chunk) const {
    const int64_t out_c = layers_[i].in_channels;
    auto w = ops::slice(weight_[i]->value(), chunk * out_c, (chunk + 1) * out_c, 1, /*axis=*/0);
    return ops::nn::conv2d(x, w, {1, 1}, {0, 0}, {0, 0});
}

Tensor FlashvsrTcDecoder::apply_simple(size_t i, const Tensor& x) const {
    const auto& spec = layers_[i];
    if (spec.cls == "Clamp") {
        return (x * (1.0f / 3.0f)).tanh() * 3.0f;
    }
    if (spec.cls == "ReLU") {
        return ops::nn::relu(x);
    }
    if (spec.cls == "Upsample") {
        return ops::nn::upsample_nearest(x, spec.tgrow_or_upsample_scale, spec.tgrow_or_upsample_scale);
    }
    if (spec.cls == "Conv2d" || spec.cls == "IdentityConv2d") {
        return spec.has_bias
                   ? ops::nn::conv2d(x,
                                     weight_[i]->value(),
                                     bias_[i]->value(),
                                     {1, 1},
                                     {spec.padding, spec.padding},
                                     {spec.padding, spec.padding})
                   : ops::nn::conv2d(
                         x, weight_[i]->value(), {1, 1}, {spec.padding, spec.padding}, {spec.padding, spec.padding});
    }
    OPENVINO_THROW("FlashvsrTcDecoder::apply_simple: unexpected op class '", spec.cls, "' at index ", i);
}

std::vector<ov::Shape> FlashvsrTcDecoder::mem_state_shapes(int64_t latent_height, int64_t latent_width) const {
    std::vector<ov::Shape> shapes(cfg_.mem_state_indices.size());
    int64_t h = latent_height;
    int64_t w = latent_width;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto& spec = layers_[i];
        if (spec.cls == "Upsample") {
            h *= spec.tgrow_or_upsample_scale;
            w *= spec.tgrow_or_upsample_scale;
        } else if (spec.cls == "MemBlock") {
            shapes[static_cast<size_t>(spec.mem_slot)] =
                ov::Shape{1, static_cast<size_t>(spec.out_channels), static_cast<size_t>(h), static_cast<size_t>(w)};
        }
    }
    return shapes;
}

Tensor FlashvsrTcDecoder::forward(const Tensor& latents_chunk,
                                  const Tensor& cond_video,
                                  const std::vector<Tensor>* mem_in,
                                  std::vector<Tensor>* mem_out) const {
    OPENVINO_ASSERT(mem_out, "FlashvsrTcDecoder::forward requires a non-null mem_out");
    if (mem_in) {
        OPENVINO_ASSERT(mem_in->size() == cfg_.mem_state_indices.size(),
                        "FlashvsrTcDecoder::forward: mem_in has ",
                        mem_in->size(),
                        " entries, expected ",
                        cfg_.mem_state_indices.size());
    }

    const auto& lshape = latents_chunk.output().get_partial_shape();
    OPENVINO_ASSERT(lshape.rank().is_static() && lshape.rank().get_length() == 5,
                    "FlashvsrTcDecoder::forward expects a rank-5 (B,C,T,H,W) latents_chunk");
    const int64_t num_latent_frames = lshape[2].get_length();

    // NCTHW -> NTCHW, matching `decode_video`'s own `x.transpose(1,2)` on its latents argument.
    auto latents_ntchw = latents_chunk.permute({0, 2, 1, 3, 4});
    auto cond_ntchw = pixel_shuffle_cond(cond_video, num_latent_frames);
    // `torch.cat([pixel_shuffle(cond), x], dim=2)`: dim=2 of NTCHW is the channel axis.
    auto x = ops::concat({cond_ntchw, latents_ntchw}, /*axis=*/2);

    // `mem_current[slot]` tracks the value most recently written to `mem[schedule_index]` during
    // THIS call (see the file-level DESIGN NOTE); `has_value` distinguishes "never written this
    // call, use `mem_in` (if any) or zero" from "already written this call, use that value".
    const size_t num_slots = cfg_.mem_state_indices.size();
    std::vector<Tensor> mem_current(num_slots);
    std::vector<bool> mem_written(num_slots, false);

    struct WorkItem {
        Tensor value;
        size_t index;
    };
    std::vector<WorkItem> stack;
    stack.reserve(static_cast<size_t>(num_latent_frames) + layers_.size());

    // Initial population mirrors `[TWorkItem(xt, 0) for xt in x.chunk(T, dim=1)]` read via
    // `pop(0)` (front-to-back); pushed in reverse so `pop_back()` yields t=0 first (see DESIGN NOTE).
    for (int64_t t = num_latent_frames - 1; t >= 0; --t) {
        auto xt = ops::slice(x, t, t + 1, 1, /*axis=*/1).squeeze(1);
        stack.push_back(WorkItem{xt, 0});
    }

    std::vector<Tensor> out_list;
    out_list.reserve(static_cast<size_t>(num_latent_frames) * 4);

    while (!stack.empty()) {
        WorkItem item = std::move(stack.back());
        stack.pop_back();

        if (item.index == layers_.size()) {
            out_list.push_back(item.value);
            continue;
        }

        const auto& spec = layers_[item.index];
        if (spec.cls == "MemBlock") {
            const int32_t slot = spec.mem_slot;
            Tensor past;
            if (mem_written[slot]) {
                past = mem_current[slot];
            } else if (mem_in) {
                past = (*mem_in)[slot];
            } else {
                past = item.value * 0.0f;
            }
            auto out = apply_memblock(item.index, item.value, past);
            mem_current[slot] = item.value;
            mem_written[slot] = true;
            stack.push_back(WorkItem{out, item.index + 1});
        } else if (spec.cls == "TGrow") {
            const int32_t stride = spec.tgrow_or_upsample_scale;
            if (stride <= 1) {
                stack.push_back(WorkItem{apply_tgrow(item.index, item.value), item.index + 1});
            } else {
                // `.chunk(stride, dim=1)`, pushed in reverse so pop order matches chunk order.
                // Each chunk is built as its own convolution against the matching slice of the
                // TGrow weight rather than by cutting one wide conv output -- see
                // `apply_tgrow_chunk` for why (it is exact, and it removes both the layout
                // reorder and the wide intermediate from the GPU graph).
                for (int32_t k = stride - 1; k >= 0; --k) {
                    stack.push_back(WorkItem{apply_tgrow_chunk(item.index, item.value, k), item.index + 1});
                }
            }
        } else {
            auto out = apply_simple(item.index, item.value);
            stack.push_back(WorkItem{out, item.index + 1});
        }
    }

    mem_out->clear();
    mem_out->reserve(num_slots);
    for (size_t slot = 0; slot < num_slots; ++slot) {
        OPENVINO_ASSERT(mem_written[slot], "FlashvsrTcDecoder: mem slot ", slot, " was never written (empty T?)");
        mem_out->push_back(mem_current[slot]);
    }

    // `torch.stack(out_list, 1)`: each out_list entry is (1, 3, H, W); stack along a new T axis.
    std::vector<Tensor> unsqueezed;
    unsqueezed.reserve(out_list.size());
    for (auto& t : out_list) {
        unsqueezed.push_back(t.unsqueeze(1));
    }
    auto frames = ops::concat(unsqueezed, /*axis=*/1);

    // `if trim_flag: return x[:, self.frames_to_trim:]` -- `trim_flag` is exactly "this is the
    // first call after a clean mem", i.e. `mem_in == nullptr` here.
    if (!mem_in) {
        frames = ops::slice(frames, cfg_.frames_to_trim, kSliceToEnd, 1, /*axis=*/1);
    }
    // Matches `TAEW2_1DiffusersWrapper.stream_decode_with_cond`/`decode`'s outer
    // `.transpose(1, 2).mul_(2).sub_(1)` applied on top of `taehv.decode_video(...)`: transpose
    // back from NTCHW (this class's internal working layout, `torch.stack(out, 1)`) to the
    // NCTHW convention the rest of the pipeline (and the `frames_pre_color_fix` golden capture)
    // expects, then rescale the taehv decoder's [0,1]-ish output into [-1,1].
    frames = frames.permute({0, 2, 1, 3, 4});
    frames = frames * 2.0f - 1.0f;
    return frames;
}

namespace {

std::shared_ptr<ov::Model> build_tc_decoder_model(const FlashvsrConfig& cfg_in,
                                                  ov::pipeline::modeling::weights::WeightSource& source,
                                                  ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
                                                  int64_t num_latent_frames,
                                                  int64_t latent_height,
                                                  int64_t latent_width,
                                                  bool has_incoming_mem) {
    auto cfg = cfg_in;
    cfg.tc_decoder.validate();

    BuilderContext ctx;
    FlashvsrTcDecoder model(ctx, cfg.tc_decoder);

    ov::pipeline::modeling::weights::load_model(model, source, finalizer);

    const int64_t latent_channels = cfg.tc_decoder.pixel_shuffle_concat_latent_channels;
    // D2: `H`/`W` (both `latents_chunk`'s and `cond_video`'s spatial dims, and every mem slot's)
    // are dynamic -- the SAME compiled model handles any latent resolution, not just the
    // `latent_height`/`latent_width` passed here at build time (still used below only to size the
    // non-spatial dims: `num_latent_frames`/`cond_f` stay static per the plan's "keep `f` as two
    // graph variants" call, and `mem_state_shapes`'s per-slot CHANNEL count -- its spatial entries
    // are discarded in favor of `Dimension::dynamic()`).
    auto latents_chunk = ctx.parameter(
        FlashvsrTcDecoderIO::kLatentsChunk,
        ov::element::f32,
        ov::PartialShape{1, latent_channels, num_latent_frames, ov::Dimension::dynamic(), ov::Dimension::dynamic()});

    const int64_t cond_f = num_latent_frames * cfg.tc_decoder.pixel_shuffle_ff;
    auto cond_video = ctx.parameter(FlashvsrTcDecoderIO::kCondVideo,
                                    ov::element::f32,
                                    ov::PartialShape{1, 3, cond_f, ov::Dimension::dynamic(), ov::Dimension::dynamic()});

    std::vector<Tensor> mem_in_storage;
    std::vector<Tensor>* mem_in_ptr = nullptr;
    std::vector<std::shared_ptr<ov::op::util::Variable>> mem_vars;
    if (has_incoming_mem) {
        // Only `mem_shapes[slot][1]` (channel count) is used below; the spatial entries
        // (`mem_shapes[slot][2..3]`, computed from `latent_height`/`latent_width`) are replaced
        // with `Dimension::dynamic()` since D2 -- see the comment above.
        auto mem_shapes = model.mem_state_shapes(latent_height, latent_width);
        mem_in_storage.reserve(mem_shapes.size());
        mem_vars.reserve(mem_shapes.size());
        auto* op_ctx = &ctx.op_context();
        for (size_t slot = 0; slot < mem_shapes.size(); ++slot) {
            const int64_t channels = static_cast<int64_t>(mem_shapes[slot][1]);
            const std::string var_id = std::string(FlashvsrTcDecoderIO::kMemStateVariablePrefix) + std::to_string(slot);

            // RANK 5, not the mem value's natural rank 4: the state carries a singleton axis at
            // index 2 purely so its cldnn layout is `bfzyx`. intel_gpu's `add_required_reorders`
            // inserts a reorder before an `assign` ONLY when the DATA TYPE differs
            // (`out_layout.data_type != dep_layout.data_type`) -- it never checks the FORMAT, and
            // `reorder_inputs` does not special-case `assign`/`read_value` at all. A rank-4 state
            // therefore ends up with the variable memory in `bfyx` while the `Assign`'s producer
            // (a convolution output) is in `b_fs_yx_fsv16`, and the plugin either throws
            // "[GPU] Layout mismatch" out of `assign_impl` or silently reinterprets the blocked
            // bytes as plain ones. Rank 5 has no blocked equivalent in play, so both sides agree
            // on `bfzyx` and the needed reorder is inserted by the ordinary reshape handling.
            // This is exactly why the `lq_proj_in` role's rank-5 cache Variable has never hit it.
            auto zero_init =
                std::make_shared<ov::op::v0::Constant>(ov::element::f32,
                                                       ov::Shape{1, static_cast<size_t>(channels), 1, 1, 1},
                                                       std::vector<float>(static_cast<size_t>(channels), 0.0f));
            ov::op::util::VariableInfo info{
                ov::PartialShape{1, channels, 1, ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                ov::element::f32,
                var_id};
            auto var = std::make_shared<ov::op::util::Variable>(info);
            auto read = std::make_shared<ov::op::v6::ReadValue>(zero_init->output(0), var);
            read->set_friendly_name(var_id);
            mem_in_storage.push_back(Tensor(read->output(0), op_ctx).squeeze(2));
            mem_vars.push_back(var);
        }
        mem_in_ptr = &mem_in_storage;
    }

    std::vector<Tensor> mem_out;
    auto frames = model.forward(latents_chunk, cond_video, mem_in_ptr, &mem_out);

    ov::OutputVector outputs;
    auto frames_result = std::make_shared<ov::op::v0::Result>(frames.output());
    set_name(frames_result, FlashvsrTcDecoderIO::kFrames);
    outputs.push_back(frames_result->output(0));
    if (has_incoming_mem) {
        // The outgoing state closes the loop on the Variable it was read from, so it is a SINK,
        // not a `Result` -- nothing outside the graph ever reads it. `unsqueeze(2)` restores the
        // rank-5 `bfzyx` form the Variable is declared in (see the ReadValue side above).
        //
        // NOTE the `ReadValue` init is a `(1, C, 1, 1, 1)` zero CONSTANT, not a
        // `ShapeOf(latents_chunk)`-derived `Broadcast` sized to the real mem geometry. That is a
        // hard `intel_cpu` constraint, not a stylistic choice, and the exact same one
        // `create_flashvsr_lq_proj_in_model` already documents: the CPU plugin models `ReadValue`
        // as a graph ENTRY node, so ANY data edge into it -- even a pure shape-derivation chain
        // with no cycle -- fails compilation with "Invalid graph status". `intel_gpu` accepts it,
        // but a graph that only compiles on one device is not acceptable (the unit/golden tests
        // all run on CPU). The 1x1 spatial extent is therefore a placeholder that must never reach
        // the first `MemBlock`'s `Concat`: the caller seeds every state with correctly-shaped
        // zeros before a clip's first `infer()` (`FlashvsrTcDecoder::seed_mem_state`, mirroring
        // `prime_lq_proj_in`). If that seeding is ever dropped, the `Concat` fails loudly on a
        // spatial-dim mismatch rather than silently decoding from garbage.
        OPENVINO_ASSERT(mem_out.size() == mem_vars.size(),
                        "flashvsr tc_decoder: forward() wrote ",
                        mem_out.size(),
                        " mem slots but ",
                        mem_vars.size(),
                        " Variables were created");
        for (size_t slot = 0; slot < mem_out.size(); ++slot) {
            auto assign = std::make_shared<ov::op::v6::Assign>(mem_out[slot].unsqueeze(2).output(), mem_vars[slot]);
            assign->set_friendly_name(std::string(FlashvsrTcDecoderIO::kMemStateVariablePrefix) + std::to_string(slot) +
                                      "/assign");
            ctx.register_sink(assign);
        }
    } else {
        for (size_t slot = 0; slot < mem_out.size(); ++slot) {
            auto result = std::make_shared<ov::op::v0::Result>(mem_out[slot].output());
            set_name(result, std::string(FlashvsrTcDecoderIO::kMemStateOutPrefix) + std::to_string(slot));
            outputs.push_back(result->output(0));
        }
    }

    // `BuilderContext::build_model` does NOT auto-merge its accumulated `sinks()` into a plain
    // `build_model(outputs)` call -- the `Assign`s above must be passed explicitly (same as
    // `create_flashvsr_lq_proj_in_model` / `create_flashvsr_dit_model`).
    auto built = ctx.build_model(outputs, ctx.sinks());

    // Publish the per-slot spatial scale so a streaming consumer can size the state it seeds
    // without re-walking the schedule -- see `FlashvsrTcDecoderIO::kRtInfoMemStateSpatialScale`.
    // Stored as a comma-separated string rather than a `std::vector<int64_t>` because only
    // scalar/string `ov::Any` payloads round-trip reliably through IR (de)serialization.
    const auto mem_shapes_for_rt = model.mem_state_shapes(latent_height, latent_width);
    std::string scales;
    for (size_t slot = 0; slot < mem_shapes_for_rt.size(); ++slot) {
        const int64_t scale = static_cast<int64_t>(mem_shapes_for_rt[slot][2]) / latent_height;
        OPENVINO_ASSERT(scale > 0 && static_cast<int64_t>(mem_shapes_for_rt[slot][2]) == scale * latent_height,
                        "flashvsr tc_decoder: mem slot ",
                        slot,
                        " spatial dim ",
                        mem_shapes_for_rt[slot][2],
                        " is not an integer multiple of latent_height ",
                        latent_height);
        scales += (slot == 0 ? "" : ",") + std::to_string(scale);
    }
    built->set_rt_info(scales, FlashvsrTcDecoderIO::kRtInfoNamespace, FlashvsrTcDecoderIO::kRtInfoMemStateSpatialScale);
    built->set_rt_info(std::to_string(cfg.tc_decoder.frames_to_trim),
                       FlashvsrTcDecoderIO::kRtInfoNamespace,
                       FlashvsrTcDecoderIO::kRtInfoFramesToTrim);

    return built;
}

}  // namespace

std::shared_ptr<ov::Model> create_flashvsr_tc_decoder_first_model(
    const FlashvsrConfig& cfg,
    ov::pipeline::modeling::weights::WeightSource& source,
    ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
    int64_t num_latent_frames,
    int64_t latent_height,
    int64_t latent_width) {
    return build_tc_decoder_model(
        cfg, source, finalizer, num_latent_frames, latent_height, latent_width, /*has_incoming_mem=*/false);
}

std::shared_ptr<ov::Model> create_flashvsr_tc_decoder_model(const FlashvsrConfig& cfg,
                                                            ov::pipeline::modeling::weights::WeightSource& source,
                                                            ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
                                                            int64_t num_latent_frames,
                                                            int64_t latent_height,
                                                            int64_t latent_width) {
    return build_tc_decoder_model(
        cfg, source, finalizer, num_latent_frames, latent_height, latent_width, /*has_incoming_mem=*/true);
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
