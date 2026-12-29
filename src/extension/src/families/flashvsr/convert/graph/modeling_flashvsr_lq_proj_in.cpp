// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/graph/modeling_flashvsr_lq_proj_in.hpp"

#include "modeling/ops/nn.hpp"
#include "modeling/ops/ops.hpp"
#include "modeling/ops/shape.hpp"
#include "modeling/ops/tensor_ops.hpp"
#include "modeling/weights/weight_loader.hpp"
#include "modeling/weights/weight_source.hpp"

#include <cmath>
#include <openvino/core/except.hpp>
#include <openvino/op/assign.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/read_value.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/util/variable.hpp>
#include <openvino/openvino.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

void set_name(const std::shared_ptr<ov::Node>& node, const std::string& name) {
    node->output(0).set_names({name});
    node->set_friendly_name(name);
}

// `CausalConv3d.forward` (`$DATA/torch_ref/utils.py:29`) with the temporal history ALREADY present
// in `x` (see `FlashvsrLqProjInModule`'s class comment, reason 1): `conv1`'s input window carries the two
// preceding source frames itself, so the reference's `torch.cat([cache_x, x], dim=2)` +
// `padding[4] -= cache_x.shape[2]` collapses to "temporal pad 0". Spatial (H/W) padding is
// `spatial_pad` on both sides in replicate/EDGE mode, exactly as the reference's `_padding` tuple
// (which never varies with cache presence on those two entries).
Tensor conv3d_spatial_edge_pad(const Tensor& x,
                               const Tensor& weight,
                               const Tensor& bias,
                               const std::vector<int64_t>& strides,
                               int64_t spatial_pad) {
    auto padded = ops::tensor::pad(
        x, {0, 0, 0, spatial_pad, spatial_pad}, {0, 0, 0, spatial_pad, spatial_pad}, ov::op::PadMode::EDGE);
    return ops::nn::conv3d(padded, weight, bias, strides, {0, 0, 0}, {0, 0, 0});
}

// The SAME convolution as `conv3d_spatial_edge_pad`, expressed as a 4D `Convolution` by folding the
// temporal axis into the channel axis. Legal only when the temporal window is fully contracted --
// `T_in == kernel_t` with any stride, hence `T_out == 1` -- which is exactly `conv2`'s situation
// here (`T_in == kCacheT + kCacheT == kConvKernelT == 4`, see `FlashvsrLqProjInModule::forward`).
//
// WHY (measured on an Arc B390 iGPU at 640x1280, fp16, the `conv2` shape 2048->3072): the 5D
// `Convolution` runs at ~163 ms while this 4D form runs at ~103 ms (+ ~6 ms for the two Reshapes),
// a ~33% saving on what is ~62% of the whole `lq_proj_in` call. The gain is specific to `T_out==1`:
// at `T_out>=4` both forms converge to ~200 ms per output frame, so this must NOT be generalized to
// `conv1` (`T_out == 2`), which stays 5D.
//
// WHY IT IS EXACT (not an approximation): a 5D input `(1, C, T, h, w)` is laid out as `[c][t][h][w]`,
// so reshaping it to `(1, C*T, h, w)` yields channel index `c*T + t`; the 5D weight `(O, C, kt, kh,
// kw)` is laid out as `[o][c][kt][kh][kw]`, so reshaping it to `(O, C*kt, kh, kw)` yields input
// channel index `c*kt + kt_i`. With `T == kt` the two indexings coincide, so both reshapes are pure
// (zero-copy) and the convolution sums over exactly the same (c, kt) pairs. The weight reshape sits
// on a `Constant`, so it is const-folded at compile time and costs nothing at run time.
Tensor conv3d_time_collapsed_to_conv2d(const Tensor& x,
                                       const Tensor& weight,
                                       const Tensor& bias,
                                       int64_t in_channels,
                                       int64_t out_channels,
                                       int64_t kernel_t,
                                       int64_t kernel_hw,
                                       int64_t spatial_pad) {
    const auto& x_shape = x.output().get_partial_shape();
    OPENVINO_ASSERT(x_shape.rank().is_static() && x_shape.rank().get_length() == 5,
                    "conv3d_time_collapsed_to_conv2d expects a rank-5 (B,C,T,H,W) input");
    OPENVINO_ASSERT(x_shape[2].is_static() && x_shape[2].get_length() == kernel_t,
                    "conv3d_time_collapsed_to_conv2d requires T_in == kernel_t (a fully contracted "
                    "temporal window, i.e. T_out == 1)");

    auto* op_ctx = x.context();
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto folded_c = ops::const_vec(op_ctx, std::vector<int64_t>{in_channels * kernel_t});
    auto out_c = ops::const_vec(op_ctx, std::vector<int64_t>{out_channels});

    auto x4 = x.reshape(shape::make({one_c, folded_c, shape::dim(x, 3), shape::dim(x, 4)}));
    // Padding on the 4D view is identical to padding the 5D tensor: H/W are the trailing two axes
    // in both, and EDGE mode replicates within each (c, t) plane either way.
    auto padded =
        ops::tensor::pad(x4, {0, 0, spatial_pad, spatial_pad}, {0, 0, spatial_pad, spatial_pad}, ov::op::PadMode::EDGE);
    auto weight4 = weight.reshape({out_channels, in_channels * kernel_t, kernel_hw, kernel_hw},
                                  /*special_zero=*/false);
    auto conv = ops::nn::conv2d(padded, weight4, bias, {1, 1}, {0, 0}, {0, 0});
    return conv.reshape(shape::make({one_c, out_c, one_c, shape::dim(conv, 2), shape::dim(conv, 3)}));
}

}  // namespace

// ============================= FlashvsrChannelRMSNorm =============================

FlashvsrChannelRMSNorm::FlashvsrChannelRMSNorm(BuilderContext& ctx,
                                               const std::string& name,
                                               int32_t dim,
                                               Module* parent)
    : Module(name, ctx, parent), scale_(std::sqrt(static_cast<float>(dim))) {
    gamma_param_ = &register_parameter("gamma");
}

const Tensor& FlashvsrChannelRMSNorm::gamma() const {
    return gamma_param_->value();
}

// `utils.py::RMS_norm(images=False).forward`: `F.normalize(x, dim=1) * scale * gamma`, where
// `scale = dim**0.5` and `gamma` has shape `(dim, 1, 1, 1)`. Distinct from the last-axis
// `wan_video_dit.py::RMSNorm` used by `dit` -- do not conflate.
Tensor FlashvsrChannelRMSNorm::forward(const Tensor& x) const {
    auto orig_dtype = x.dtype();
    auto xf = x.to(ov::element::f32);
    auto sumsq = ops::reduce_sum(xf.pow(2.0f), /*axis=*/1, /*keepdim=*/true);
    auto inv_norm = (sumsq + 1e-12f).rsqrt();
    auto normalized = xf * inv_norm * scale_;
    auto out = normalized * gamma();
    return out.to(orig_dtype);
}

// ============================= FlashvsrLqProjInModule =============================

// `video_height`/`video_width` are a *nominal* profile used only for this build-time sanity check
// (D1's legal-shape contract) -- since D2, `pixel_shuffle()` derives `h`/`w` dynamically from the
// actual runtime input shape (`ShapeOf`-based), so no concrete resolution is baked into the graph;
// a differently-shaped input (any multiple of `kPixelShuffleHh`/`kPixelShuffleWw`) works against
// the same compiled model without rebuilding.
FlashvsrLqProjInModule::FlashvsrLqProjInModule(
    BuilderContext& ctx, const FlashvsrLqProjInConfig& cfg, int64_t video_height, int64_t video_width, Module* parent)
    : Module("lq_proj_in", ctx, parent),
      cfg_(cfg),
      norm1_(ctx, "norm1", kHiddenDim1, this),
      norm2_(ctx, "norm2", kHiddenDim2, this) {
    if (video_height % kPixelShuffleHh != 0 || video_width % kPixelShuffleWw != 0) {
        OPENVINO_THROW("FlashvsrLqProjInModule: video_height/video_width must be multiples of ",
                       kPixelShuffleHh,
                       " (got ",
                       video_height,
                       "x",
                       video_width,
                       ")");
    }
    register_module("norm1", &norm1_);
    register_module("norm2", &norm2_);

    conv1_weight_ = &register_parameter("conv1.weight");
    conv1_bias_ = &register_parameter("conv1.bias");
    conv2_weight_ = &register_parameter("conv2.weight");
    conv2_bias_ = &register_parameter("conv2.bias");

    linear_weight_params_.reserve(static_cast<size_t>(cfg_.layer_num));
    linear_bias_params_.reserve(static_cast<size_t>(cfg_.layer_num));
    for (int32_t i = 0; i < cfg_.layer_num; ++i) {
        const std::string base = "linear_layers." + std::to_string(i);
        linear_weight_params_.push_back(&register_parameter(base + ".weight"));
        linear_bias_params_.push_back(&register_parameter(base + ".bias"));
    }
}

// `PixelShuffle3d(ff=1, hh=16, ww=16).forward`: `rearrange(x, 'b c (f ff) (h hh) (w ww) -> b (c ff
// hh ww) f h w')`. With `ff=1` the temporal axis is untouched by the split; the channel regrouping
// order is `(c, ff, hh, ww)` (c slowest, ww fastest) per einops' `(a b)` convention, and since
// `ff=1` contributes only a trivial (always-zero) index, the effective order collapses to `(c, hh,
// ww)`. Implemented as two reshapes around a permute. D2: `H`/`W` are no longer baked-in constants
// -- `h`/`w` (the post-pixel-shuffle spatial dims) are derived at graph-build time via
// `shape::dim`/`Divide` on the actual runtime input, matching `modeling_flashvsr_dit.cpp`'s own
// `ShapeOf`-derived-reshape convention (D1's legal-shape contract guarantees `H`/`W` are exact
// multiples of `kPixelShuffleHh`/`kPixelShuffleWw`, so this integer division is always exact); `F`
// was already read dynamically here even before D2 (only `H`/`W` were static).
Tensor FlashvsrLqProjInModule::pixel_shuffle(const Tensor& video) const {
    // video: (1, in_dim, F, H, W); F is `kInputFrames` (the 6-frame source window -- this call's
    // 4-frame clip plus the 2 preceding frames that used to arrive as `cache_conv1_in`).
    const auto& shape = video.output().get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() == 5,
                    "FlashvsrLqProjInModule::pixel_shuffle expects a rank-5 (B,C,F,H,W) input");
    const int64_t c = cfg_.in_dim;
    auto* op_ctx = video.context();

    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto c_c = ops::const_vec(op_ctx, std::vector<int64_t>{c});
    auto hh_c = ops::const_vec(op_ctx, std::vector<int64_t>{kPixelShuffleHh});
    auto ww_c = ops::const_vec(op_ctx, std::vector<int64_t>{kPixelShuffleWw});
    auto f_dim = shape::dim(video, 2);
    auto h_dim = std::make_shared<ov::op::v1::Divide>(shape::dim(video, 3), hh_c);
    auto w_dim = std::make_shared<ov::op::v1::Divide>(shape::dim(video, 4), ww_c);

    auto reshaped = video.reshape(shape::make({one_c, c_c, f_dim, h_dim, hh_c, w_dim, ww_c}));
    // axes before permute: [B(0), C(1), F(2), h(3), hh(4), w(5), ww(6)]
    // target order (c, hh, ww), f, h, w -> [B, C, hh, ww, F, h, w]
    auto permuted = reshaped.permute({0, 1, 4, 6, 2, 3, 5});
    auto out_c = ops::const_vec(op_ctx, std::vector<int64_t>{c * kPixelShuffleHh * kPixelShuffleWw});
    return permuted.reshape(shape::make({one_c, out_c, f_dim, h_dim, w_dim}));
}

void FlashvsrLqProjInModule::forward(const Tensor& video_clip,
                               const Tensor& cache2_in,
                               Tensor* cache2_out,
                               std::vector<Tensor>* lq_latents) const {
    // `stream_forward`'s `else` branch (`clip_idx>0`). The `clip_idx==0` branch is NOT a separate
    // code path any more: its 3x-replicate prepend plus conv1's own 2-frame replicate pad is simply
    // `video_clip == frame0 repeated kInputFrames times`, which this same graph evaluates
    // bit-exactly (see the class comment, reason 3).
    auto x = pixel_shuffle(video_clip);  // (1, in_dim*hh*ww, kInputFrames, h, w)

    // conv1: 6 pixel-shuffled frames -> kCacheT output frames. No temporal pad and no `Concat`:
    // the window already carries what `cache['conv1']` used to supply (class comment, reason 1).
    auto conv1_out = conv3d_spatial_edge_pad(x,
                                             conv1_weight_->value(),
                                             conv1_bias_->value(),
                                             /*strides=*/{2, 1, 1},
                                             /*spatial_pad=*/1);
    auto norm1_out = norm1_.forward(conv1_out);
    auto act1_out = ops::silu(norm1_out);  // (1, kHiddenDim1, kCacheT, h, w)

    // conv2: `cache['conv2']` (the previous call's `act1`, carried as ReadValue state) concatenated
    // with this call's `act1` is exactly `kConvKernelT` frames, so the temporal window is fully
    // contracted and the convolution can run in its cheaper 4D form.
    auto conv2_in = ops::concat({cache2_in, act1_out}, /*axis=*/2);
    auto conv2_out = conv3d_time_collapsed_to_conv2d(conv2_in,
                                                     conv2_weight_->value(),
                                                     conv2_bias_->value(),
                                                     kHiddenDim1,
                                                     kHiddenDim2,
                                                     kConvKernelT,
                                                     kConvKernelHw,
                                                     /*spatial_pad=*/1);
    auto norm2_out = norm2_.forward(conv2_out);
    auto act2_out = ops::silu(norm2_out);

    // `rearrange(x, 'b c f h w -> b (f h w) c')`; `f` is always 1 here (`conv3d_time_collapsed_to_
    // conv2d` asserts the fully-contracted temporal window that guarantees it -- verified against
    // `$DATA/golden/tiny/01_lq_proj_in/*/act2_out` shapes, all `(1, 3072, 1, h, w)`). D2: `h`/`w`
    // are dynamic, so `-1` (the standard Reshape "infer this one dim" special value) merges
    // `f*h*w` into a single axis rather than baking in a concrete `height_ * width_` product; this
    // is only valid because `f==1` always holds here, so the merged axis is exactly `h*w`, not a
    // lossy mix of `f` and `h*w`.
    auto permuted = act2_out.permute({0, 2, 3, 4, 1});
    auto out_x = permuted.reshape({1, -1, kHiddenDim2});

    if (cache2_out) {
        // `cache2_x = x[:, :, -CACHE_T:, :, :]` with `x` exactly `kCacheT` frames wide -- the slice
        // is the identity, so `act1_out` is handed over whole. Beyond saving a node, this is what
        // lets `intel_gpu` share the `Assign` buffer with the `Concat` above instead of pinning a
        // dead-end one (see `FlashvsrSelfAttention::forward_dynamic_fhw`'s memory note).
        *cache2_out = act1_out;
    }
    if (lq_latents) {
        lq_latents->clear();
        lq_latents->reserve(linear_weight_params_.size());
        for (size_t i = 0; i < linear_weight_params_.size(); ++i) {
            auto linear_out = ops::linear(out_x, linear_weight_params_[i]->value()) + linear_bias_params_[i]->value();
            lq_latents->push_back(linear_out);
        }
    }
}

// ============================= Factory =============================

std::shared_ptr<ov::Model> create_flashvsr_lq_proj_in_model(const FlashvsrConfig& cfg_in,
                                                            ov::pipeline::modeling::weights::WeightSource& source,
                                                            ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
                                                            int64_t video_height,
                                                            int64_t video_width) {
    auto cfg = cfg_in;
    cfg.lq_proj_in.validate();

    BuilderContext ctx;
    FlashvsrLqProjInModule model(ctx, cfg.lq_proj_in, video_height, video_width);

    auto& mapping = model.packed_mapping();
    // Real weight keys in `lq_proj_in.f32.safetensors` are flat (`conv1.weight`, `norm1.gamma`,
    // `linear_layers.0.weight`, ...) with no top-level "lq_proj_in." prefix; `match=""` matches
    // every source key at position 0, so this rule simply prepends the module's own prefix,
    // mirroring the empty-string `replace_once` trick (rather than mutating `Module`'s full-path
    // derivation, which would affect every other family).
    mapping.rules.push_back({"", model.full_path() + "."});

    ov::pipeline::modeling::weights::load_model(model, source, finalizer);

    // D2: `video_clip`'s H/W are dynamic `Parameter` dims -- the SAME compiled model handles any
    // input resolution that is a multiple of `kPixelShuffleHh`/`kPixelShuffleWw`, not just the
    // `video_height`/`video_width` passed here at build time (see the factory doc comment in the
    // header). The temporal extent is fixed at `kInputFrames`: it is a property of the schedule
    // (this call's 4-frame clip plus the 2 preceding source frames), not of the video.
    auto video_clip = ctx.parameter(FlashvsrLqProjInIO::kVideoClip,
                                    ov::element::f32,
                                    ov::PartialShape{1,
                                                     cfg.lq_proj_in.in_dim,
                                                     FlashvsrLqProjIn::kInputFrames,
                                                     ov::Dimension::dynamic(),
                                                     ov::Dimension::dynamic()});

    // conv2's history as `ReadValue`/`Assign` state (class comment, reason 2). Unlike the `dit`
    // role's caches, this one has a FIXED temporal extent (`kCacheT`) -- `act1` is always exactly
    // that wide -- so the Variable never grows: one allocation serves the whole run.
    //
    // The `ReadValue` init is a `(1, kHiddenDim1, kCacheT, 1, 1)` zero CONSTANT, not a
    // `ShapeOf(video_clip)`-derived `Broadcast`. That is a hard `intel_cpu` constraint, not a
    // stylistic choice: the CPU plugin models `ReadValue` as a graph ENTRY node, so any data edge
    // into it -- even a pure shape-derivation chain with no cycle -- fails compilation with
    // "Invalid graph status" (`intel_cpu/src/graph.cpp`). `intel_gpu` accepts it, but a graph that
    // only compiles on one device is not acceptable (the unit/golden tests all run on CPU).
    //
    // The constant's `1x1` spatial extent is therefore a placeholder that must never reach the
    // `Concat`: the caller seeds the state with correctly-shaped zeros before the run's first
    // `infer()` (`prime_lq_proj_in` in `flashvsr_streaming_runtime.cpp`). If that seeding is ever
    // dropped, the `Concat` fails loudly on a spatial-dim mismatch rather than silently computing
    // something wrong.
    auto* op_ctx = &ctx.op_context();
    auto zero_init = std::make_shared<ov::op::v0::Constant>(
        ov::element::f32,
        ov::Shape{1,
                  static_cast<size_t>(FlashvsrLqProjIn::kHiddenDim1),
                  static_cast<size_t>(FlashvsrLqProjIn::kCacheT),
                  1,
                  1},
        std::vector<float>(static_cast<size_t>(FlashvsrLqProjIn::kHiddenDim1 * FlashvsrLqProjIn::kCacheT), 0.0f));

    ov::op::util::VariableInfo cache2_info{ov::PartialShape{1,
                                                            FlashvsrLqProjIn::kHiddenDim1,
                                                            FlashvsrLqProjIn::kCacheT,
                                                            ov::Dimension::dynamic(),
                                                            ov::Dimension::dynamic()},
                                           ov::element::f32,
                                           FlashvsrLqProjInIO::kCacheConv2State};
    auto cache2_var = std::make_shared<ov::op::util::Variable>(cache2_info);
    auto cache2_read = std::make_shared<ov::op::v6::ReadValue>(zero_init->output(0), cache2_var);

    Tensor cache2_out;
    std::vector<Tensor> lq_latents;
    model.forward(video_clip, Tensor(cache2_read->output(0), op_ctx), &cache2_out, &lq_latents);

    ctx.register_sink(std::make_shared<ov::op::v6::Assign>(cache2_out.output(), cache2_var));

    ov::OutputVector outputs;
    for (size_t i = 0; i < lq_latents.size(); ++i) {
        auto result = std::make_shared<ov::op::v0::Result>(lq_latents[i].output());
        set_name(result, FlashvsrLqProjInIO::kLqLatentsPrefix + std::to_string(i));
        outputs.push_back(result->output(0));
    }

    // `BuilderContext::build_model` does NOT auto-merge its accumulated `sinks()` into a plain
    // `build_model(outputs)` call -- the `Assign` above must be passed explicitly (same as
    // `create_flashvsr_dit_model`).
    return ctx.build_model(outputs, ctx.sinks());
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
