// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
//
// `flashvsr` `dit` role: the WanModel-style DiT backbone
// (`$DATA/torch_ref/wan_video_dit.py::WanModel`).
//
// ONE compiled graph now serves both the
// reference's two chunk shapes (first-chunk `f=6`, no incoming windowed KV cache; steady-state
// `f=2`, a real previous-chunk windowed KV cache per block) -- previously two structurally distinct
// compiled graphs (`dit_first`/`dit_stream`), each holding its own full ~2.48GB fp16 weight copy.
// `x`'s temporal axis is `Dimension::dynamic()` and the per-block cache is a plain `ov::op::v0::
// Parameter` written by each layer's own `ov::op::internal::BlockSparseAttention` op as a fused,
// GPU-side write-back side effect (`write_to_cache=true` -- see `FlashvsrDitIO::kCacheKPrefix`'s doc
// comment) -- host-bound to an external `RemoteTensor`, NOT `ov::op::v6::ReadValue`/`Assign` Variable
// state any more. There is deliberately no extra `.carry_out` `Result` output: cross-chunk
// persistence comes from `BlockSparseAttention`'s own internal kernel stage mutating the Parameter's
// physical memory directly (mirroring `ov::op::internal::PagedAttention`'s `key_cache`/`value_cache`
// inputs), so the next `infer()`'s read of that same Parameter already sees this chunk's write. Both
// shapes share the same per-block Module (`FlashvsrDiTBlock`).
//
// Design decisions deliberately carried over from the reference backbone (do not "simplify"
// these away without re-reading `$DATA/torch_ref/wan_video_dit.py` first):
//   * Cross-attention KV and every AdaLN modulation value (`shift_msa`/.../`head.shift`/`head.scale`)
//     are loaded as ordinary IR Constants (via the same `WeightSource`/`WeightFinalizer` plumbing
//     as any other weight), NOT computed at runtime from a live text encoder / timestep input --
//     `flashvsr_v1_1_tiny.json`'s `run.num_inference_steps == 1` is a single fixed DMD step.
//   * `kv_len`/`topk` are pinned from `$DATA/golden/tiny/03_attn/*` ground truth (see
//     `resolve_flashvsr_dit_hparams`'s doc comment for exactly which files and why), not
//     re-derived from `WanModel.forward`'s own random/default heuristic.

#include "families/flashvsr/convert/graph/modeling_flashvsr_dit.hpp"

#include "engine/core/logger.hpp"
#include "families/flashvsr/convert/graph/modeling_flashvsr_attention_mask.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_dynamic_block_mask.hpp"
#include "families/flashvsr/convert/graph/modeling_flashvsr_rope.hpp"
#include "families/flashvsr/convert/graph/ve1_ops.hpp"
#include <openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp>
#include "modeling/ops/llm.hpp"
#include "modeling/ops/nn.hpp"
#include "modeling/ops/ops.hpp"
#include "modeling/ops/shape.hpp"
#include "modeling/ops/tensor_ops.hpp"
#include "modeling/weights/weight_loader.hpp"
#include "modeling/weights/weight_source.hpp"

#include <cmath>
#include <cstdio>
#include <openvino/core/except.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/divide.hpp>
#include <openvino/op/mod.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/result.hpp>
#include <openvino/openvino.hpp>
#include <optional>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

void set_name(const std::shared_ptr<ov::Node>& node, const std::string& name) {
    node->output(0).set_names({name});
    node->set_friendly_name(name);
}

// `block<NN>.` -- the real key prefix used by `cross_attn_kv.f32.safetensors`/`time_embed.f32.
// safetensors` for per-block constants (2-digit zero-padded, no `blocks.`/`cross_attn.` segments;
// see `FlashvsrCrossAttention`/`FlashvsrDiTBlock`'s doc comments).
std::string block_key_prefix(int32_t block_index) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "block%02d.", block_index);
    return std::string(buf);
}

// Installs a `set_weight_loader` on `*param` that looks up `block_key_prefix(block_index) + suffix`
// directly in whatever `source` is passed to `load_model`, bypassing the module's auto-derived
// qualified path (which would otherwise look for e.g. `blocks.0.cross_attn.cache_k`, not the real
// flat `block00.cache_k`).
void bind_flat_block_key(WeightParameter* param, int32_t block_index, const std::string& suffix) {
    const std::string key = block_key_prefix(block_index) + suffix;
    param->set_weight_loader([key](WeightParameter& p,
                                   weights::WeightSource& source,
                                   weights::WeightFinalizer& finalizer,
                                   const std::string& /*weight_name*/,
                                   const std::optional<int>& /*shard_id*/) {
        auto finalized = finalizer.finalize(key, source, *p.context());
        p.bind(finalized.primary);
    });
}

Tensor linear_bias(const Tensor& x, const WeightParameter& weight, const WeightParameter& bias) {
    return ops::linear(x, weight.value()) + bias.value();
}

/// `wan_video_dit.py::modulate`: x * (1 + scale) + shift.
Tensor modulate(const Tensor& x, const Tensor& shift, const Tensor& scale) {
    return x * (scale + 1.0f) + shift;
}

// Inverse of the reshape/permute `ops::llm::apply_rope_interleave` applies to its input before
// rotating (see its call sites' doc comment): `t`'s last axis is `[x1_0..x1_{half-1},
// x2_0..x2_{half-1}]` (concatenated-halves/"rotate-half" layout); this returns
// `[x1_0,x2_0,x1_1,x2_1,...]` (interleaved layout), i.e. `t.reshape({...,2,half})` (splitting the
// concatenated-halves axis back into its two slots) `.permute` (swap the two new axes) `.reshape`
// (flatten back to `head_dim`, now interleaved).
Tensor rotate_half_to_interleaved(const Tensor& t, int32_t head_dim) {
    const int32_t half_dim = head_dim / 2;
    return t.reshape({0, 0, 0, 2, half_dim}).permute({0, 1, 2, 4, 3}).reshape({0, 0, 0, head_dim});
}

// A large-enough "to the end of the axis" stop value for `ops::slice`.
constexpr int64_t kSliceToEnd = 1LL << 30;

}  // namespace

// `WindowPartition3D.partition` (`$DATA/torch_ref/wan_video_dit.py`): x is `[1, f, h, w, D]`;
// splits into `(f/wf, wf, h/wh, wh, w/ww, ww)`, moves the block-index axes (nf, nh, nw) to the
// front, and flattens to `[nf*nh*nw, wf*wh*ww, D]`. Assumes B=1 (this family never batches).
//
// NOT anonymous-namespace-private (unlike this file's other small helpers): D3's remaining-scope
// spike test (`modeling_flashvsr_dit_dynamic_hw_spike_test.cpp`) needs direct access to both this
// and `window_partition_dynamic_hw`/`window_reverse`/`window_reverse_dynamic_hw` to prove parity
// BEFORE they are wired into `create_flashvsr_dit_model`'s actual dynamic-H/W Parameter path (see
// `modeling_flashvsr_dit.hpp`'s doc comment on these declarations).
Tensor window_partition(
    const Tensor& x5d, int64_t f, int64_t h, int64_t w, int64_t dim, int64_t wf, int64_t wh, int64_t ww) {
    OPENVINO_ASSERT(f % wf == 0 && h % wh == 0 && w % ww == 0, "flashvsr dit: f/h/w must divide the window shape");
    const int64_t nf = f / wf;
    const int64_t nh = h / wh;
    const int64_t nw = w / ww;
    auto reshaped = x5d.reshape({1, nf, wf, nh, wh, nw, ww, dim});
    auto permuted = reshaped.permute({0, 1, 3, 5, 2, 4, 6, 7});  // [1,nf,nh,nw,wf,wh,ww,D]
    return permuted.reshape({nf * nh * nw, wf * wh * ww, dim});
}

// Dynamic-`h`/`w` counterpart of `window_partition`.
// `f`/`dim`/`wf`/`wh`/`ww` stay compile-time `int64_t` (`f` is one of two static graph variants;
// the window shape itself is a fixed config constant); `h`,`w` are runtime `Output<Node>` (e.g.
// `shape::dim`-derived from the actual `dit` `x`/`lq_latents.0` Parameter, once those become
// `Dimension::dynamic()` on these axes). `nh=h/8`,`nw=w/8` are computed via `ov::op::v1::Divide`
// (D1's legal-shape contract guarantees exact divisibility, so this integer division is always
// exact, same rationale as `lq_proj_in::pixel_shuffle`'s `shape::dim`/`Divide` pair). The first
// (window-forming) reshape needs the full `shape::make` (TWO unknown axes, `nh`/`nw`, present
// simultaneously); the second (block-count-merging) reshape can use the simpler `-1` special value
// (only ONE axis, `nf*nh*nw`, is unknown there -- `wf*wh*ww`/`dim` stay static), per the plan's
// note that this is "mechanical, not structural" (same op-count/order as the static path).
Tensor window_partition_dynamic_hw(const Tensor& x5d,
                                   int64_t f,
                                   const ov::Output<ov::Node>& h,
                                   const ov::Output<ov::Node>& w,
                                   int64_t dim,
                                   int64_t wf,
                                   int64_t wh,
                                   int64_t ww) {
    OPENVINO_ASSERT(f % wf == 0, "flashvsr dit: f must divide the window shape's wf");
    const int64_t nf = f / wf;
    auto* op_ctx = x5d.context();
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto nf_c = ops::const_vec(op_ctx, std::vector<int64_t>{nf});
    auto wf_c = ops::const_vec(op_ctx, std::vector<int64_t>{wf});
    auto wh_c = ops::const_vec(op_ctx, std::vector<int64_t>{wh});
    auto ww_c = ops::const_vec(op_ctx, std::vector<int64_t>{ww});
    auto dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{dim});
    auto nh = std::make_shared<ov::op::v1::Divide>(h, wh_c);
    auto nw = std::make_shared<ov::op::v1::Divide>(w, ww_c);

    auto reshaped = x5d.reshape(shape::make({one_c, nf_c, wf_c, nh, wh_c, nw, ww_c, dim_c}));
    auto permuted = reshaped.permute({0, 1, 3, 5, 2, 4, 6, 7});  // [1,nf,nh,nw,wf,wh,ww,D]
    const int64_t block_s = wf * wh * ww;
    return permuted.reshape({-1, block_s, dim});
}

// `WindowPartition3D.reverse`: inverse of the above. `windows`: `[nf*nh*nw, wf*wh*ww, D]` -> `[1,f,h,w,D]`.
Tensor window_reverse(
    const Tensor& windows, int64_t f, int64_t h, int64_t w, int64_t dim, int64_t wf, int64_t wh, int64_t ww) {
    const int64_t nf = f / wf;
    const int64_t nh = h / wh;
    const int64_t nw = w / ww;
    auto reshaped = windows.reshape({1, nf, nh, nw, wf, wh, ww, dim});
    auto permuted = reshaped.permute({0, 1, 4, 2, 5, 3, 6, 7});  // [1,nf,wf,nh,wh,nw,ww,D]
    return permuted.reshape({1, f, h, w, dim});
}

// Dynamic-`h`/`w` counterpart of `window_reverse`.
// `nh`/`nw` are re-derived from the SAME `h`,`w` `Output<Node>`s the caller already has (not
// re-read from `windows`' own flattened first axis, which mixes the static `nf` with the dynamic
// `nh*nw` product and cannot be split back into `nh`,`nw` individually without them) -- the first
// reshape's target therefore needs `shape::make` for the same "two simultaneous unknown axes"
// reason the final reshape does (unlike `window_partition_dynamic_hw`'s first reshape, which only
// has that same two-unknowns case once, here BOTH reshapes do).
Tensor window_reverse_dynamic_hw(const Tensor& windows,
                                 int64_t f,
                                 const ov::Output<ov::Node>& h,
                                 const ov::Output<ov::Node>& w,
                                 int64_t dim,
                                 int64_t wf,
                                 int64_t wh,
                                 int64_t ww) {
    OPENVINO_ASSERT(f % wf == 0, "flashvsr dit: f must divide the window shape's wf");
    const int64_t nf = f / wf;
    auto* op_ctx = windows.context();
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto nf_c = ops::const_vec(op_ctx, std::vector<int64_t>{nf});
    auto wf_c = ops::const_vec(op_ctx, std::vector<int64_t>{wf});
    auto wh_c = ops::const_vec(op_ctx, std::vector<int64_t>{wh});
    auto ww_c = ops::const_vec(op_ctx, std::vector<int64_t>{ww});
    auto dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{dim});
    auto f_c = ops::const_vec(op_ctx, std::vector<int64_t>{f});
    auto nh = std::make_shared<ov::op::v1::Divide>(h, wh_c);
    auto nw = std::make_shared<ov::op::v1::Divide>(w, ww_c);

    auto reshaped = windows.reshape(shape::make({one_c, nf_c, nh, nw, wf_c, wh_c, ww_c, dim_c}));
    auto permuted = reshaped.permute({0, 1, 4, 2, 5, 3, 6, 7});  // [1,nf,wf,nh,wh,nw,ww,D]
    return permuted.reshape(shape::make({one_c, f_c, h, w, dim_c}));
}

// Fully-dynamic (`f` too, not just `h`/`w`)
// counterpart of `window_partition_dynamic_hw`. `nf = f/wf` becomes a runtime `Divide`, mirroring
// `nh`/`nw`'s existing derivation -- mechanical, same op count/order as the h/w-only dynamic path.
Tensor window_partition_dynamic_fhw(const Tensor& x5d,
                                    const ov::Output<ov::Node>& f,
                                    const ov::Output<ov::Node>& h,
                                    const ov::Output<ov::Node>& w,
                                    int64_t dim,
                                    int64_t wf,
                                    int64_t wh,
                                    int64_t ww) {
    auto* op_ctx = x5d.context();
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto wf_c = ops::const_vec(op_ctx, std::vector<int64_t>{wf});
    auto wh_c = ops::const_vec(op_ctx, std::vector<int64_t>{wh});
    auto ww_c = ops::const_vec(op_ctx, std::vector<int64_t>{ww});
    auto dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{dim});
    auto nf = std::make_shared<ov::op::v1::Divide>(f, wf_c);
    auto nh = std::make_shared<ov::op::v1::Divide>(h, wh_c);
    auto nw = std::make_shared<ov::op::v1::Divide>(w, ww_c);

    auto reshaped = x5d.reshape(shape::make({one_c, nf, wf_c, nh, wh_c, nw, ww_c, dim_c}));
    auto permuted = reshaped.permute({0, 1, 3, 5, 2, 4, 6, 7});  // [1,nf,nh,nw,wf,wh,ww,D]
    const int64_t block_s = wf * wh * ww;
    return permuted.reshape({-1, block_s, dim});
}

// Fully-dynamic counterpart of
// `window_reverse_dynamic_hw` -- `nf`/`nh`/`nw` are all runtime `Divide`s now, so (unlike
// `window_reverse_dynamic_hw`, which could keep `nf_c`/`f_c` as build-time constants) every axis in
// both reshape targets below is a genuine `Output<Node>`.
Tensor window_reverse_dynamic_fhw(const Tensor& windows,
                                  const ov::Output<ov::Node>& f,
                                  const ov::Output<ov::Node>& h,
                                  const ov::Output<ov::Node>& w,
                                  int64_t dim,
                                  int64_t wf,
                                  int64_t wh,
                                  int64_t ww) {
    auto* op_ctx = windows.context();
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto wf_c = ops::const_vec(op_ctx, std::vector<int64_t>{wf});
    auto wh_c = ops::const_vec(op_ctx, std::vector<int64_t>{wh});
    auto ww_c = ops::const_vec(op_ctx, std::vector<int64_t>{ww});
    auto dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{dim});
    auto nf = std::make_shared<ov::op::v1::Divide>(f, wf_c);
    auto nh = std::make_shared<ov::op::v1::Divide>(h, wh_c);
    auto nw = std::make_shared<ov::op::v1::Divide>(w, ww_c);

    auto reshaped = windows.reshape(shape::make({one_c, nf, nh, nw, wf_c, wh_c, ww_c, dim_c}));
    auto permuted = reshaped.permute({0, 1, 4, 2, 5, 3, 6, 7});  // [1,nf,wf,nh,wh,nw,ww,D]
    return permuted.reshape(shape::make({one_c, f, h, w, dim_c}));
}

namespace {

// Repeats each element of the `axis`-th dim `factor` times contiguously (torch's
// `repeat_interleave`), used to expand the per-block boolean mask to a per-token mask (`attn.
// repeat_interleave(128, dim=2).repeat_interleave(128, dim=3)` in `_dit_instrumentation.py`'s dense
// oracle -- the real kernel does the equivalent internally; we must do it explicitly since
// `ops::llm::sdpa`'s `mask` is a per-token tensor, not a per-block one).
Tensor repeat_interleave_axis(const Tensor& x,
                              int64_t axis,
                              int64_t factor,
                              const std::vector<int64_t>& shape_no_factor) {
    auto expanded = x.unsqueeze(axis + 1);
    std::vector<int64_t> tile_shape(shape_no_factor.size() + 1, 1);
    tile_shape[axis + 1] = factor;
    auto tiled = ops::tensor::repeat(expanded, tile_shape);
    std::vector<int64_t> merged_shape = shape_no_factor;
    merged_shape[axis] *= factor;
    return tiled.reshape(merged_shape);
}

// `build_local_block_mask_shifted_vec_normal_slide(block_h, block_w, win_h, win_w,
// include_self=True)` (`$DATA/torch_ref/wan_video_dit.py`), evaluated entirely host-side (it is a
// pure function of static integers, no tensor dependency) and tiled directly to the full
// `[n_q_blocks, n_kv_blocks]` shape the additive term needs -- i.e. this folds the reference's
// separate `build_local_block_mask_shifted_vec_normal_slide` + `repeat`/`rearrange` tiling steps
// (`generate_draft_block_mask`) into one host-computed IR Constant, since every input to both
// steps is known at trace time for a fixed-shape graph. `additive_mask[A][B] = 0` if kept, `-1e9`
// if masked (matches `local_attn_mask.masked_fill(..., -inf)` before the softmax-domain `+`; here
// it feeds the same `+` ahead of `build_flashvsr_block_attention_mask`'s TopK, so the polarity and
// the (non-strict, `-1e9` not literal `-inf`) fill value are equivalent for a real fp32 TopK/Greater
// as long as `-1e9` is far below any real dot-product score, which holds for this model's scale).
//
// The actual host algorithm now lives in
// `modeling_flashvsr_dynamic_block_mask.{hpp,cpp}` (`compute_flashvsr_local_block_mask`), shared
// with the design-(b) dynamic-H/W path (`make_flashvsr_local_block_mask_tensor`, fed as a runtime
// `Parameter` value -- see that header's doc comment for the full design-decision rationale). This
// wrapper is kept only for the fixed-resolution (`n_q_blocks`/`n_kv_blocks` known at graph-build
// time) `ops::constant` path.
Tensor build_local_mask_constant(
    OpContext* op_ctx, int64_t base_h, int64_t base_w, int64_t local_range, int64_t n_q_blocks, int64_t n_kv_blocks) {
    return make_flashvsr_local_block_mask_constant(op_ctx, {base_h, base_w, local_range, n_q_blocks, n_kv_blocks});
}

}  // namespace

FlashvsrAttentionMode parse_flashvsr_attention_mode(const std::string& attention_mode) {
    if (attention_mode == "dense") {
        return FlashvsrAttentionMode::Dense;
    }
    if (attention_mode == "block_sparse") {
        return FlashvsrAttentionMode::BlockSparse;
    }
    OPENVINO_THROW("parse_flashvsr_attention_mode: must be 'dense' or 'block_sparse', got '", attention_mode, "'");
}

FlashvsrBlockMaskBackend parse_flashvsr_block_mask_backend(const std::string& block_mask_backend) {
    if (block_mask_backend == "cm_kernel") {
        return FlashvsrBlockMaskBackend::CmKernel;
    }
    if (block_mask_backend == "host_f32") {
        return FlashvsrBlockMaskBackend::HostF32;
    }
    OPENVINO_THROW(
        "parse_flashvsr_block_mask_backend: must be 'cm_kernel' or 'host_f32', got '", block_mask_backend, "'");
}

FlashvsrCachePrecision parse_flashvsr_cache_precision(const std::string& cache_precision) {
    if (cache_precision == "fp16") {
        return FlashvsrCachePrecision::Fp16;
    }
    if (cache_precision == "int8") {
        return FlashvsrCachePrecision::Int8;
    }
    OPENVINO_THROW("parse_flashvsr_cache_precision: must be 'fp16' or 'int8', got '", cache_precision, "'");
}

FlashvsrCacheQuantMode parse_flashvsr_cache_quant_mode(const std::string& cache_quant_mode) {
    if (cache_quant_mode == "by_token") {
        return FlashvsrCacheQuantMode::ByToken;
    }
    if (cache_quant_mode == "by_channel") {
        return FlashvsrCacheQuantMode::ByChannel;
    }
    OPENVINO_THROW("parse_flashvsr_cache_quant_mode: must be 'by_token' or 'by_channel', got '", cache_quant_mode, "'");
}

FlashvsrDitHParams resolve_flashvsr_dit_hparams(const FlashvsrConfig& cfg, int64_t video_height, int64_t video_width) {
    (void)video_height;
    (void)video_width;
    FlashvsrDitHParams hp;
    hp.local_range = cfg.window_attention.local_range;
    hp.attention_mode = parse_flashvsr_attention_mode(cfg.window_attention.attention_mode);
    hp.block_mask_backend = parse_flashvsr_block_mask_backend(cfg.window_attention.block_mask_backend);
    hp.cache_precision = parse_flashvsr_cache_precision(cfg.window_attention.cache_precision);
    hp.key_cache_quant_mode = parse_flashvsr_cache_quant_mode(cfg.window_attention.key_cache_quant_mode);
    hp.value_cache_quant_mode = parse_flashvsr_cache_quant_mode(cfg.window_attention.value_cache_quant_mode);
    // `kv_len = int(kv_ratio)` (`flashvsr_tiny.py::model_fn_wan_video`) -- a plain config constant,
    // with NO resolution dependence whatsoever. Confirmed across every chunk of a real 768x768
    // 9-chunk capture (`$DUMP/manifest.json`: `"kv_ratio": 3.0, "kv_len": 3` at `one_len=36`, the
    // same value the 128x128 `tiny` profile uses at `one_len=1`). The prior implementation's
    // `min(max(window_size*kv_ratio,1), ...)` fallback came from `WanModel.forward`'s randomized
    // TRAINING-time heuristic, which this family's streaming entry point never executes.
    hp.kv_len = static_cast<int64_t>(cfg.window_attention.kv_ratio);
    OPENVINO_ASSERT(hp.kv_len > 0, "resolve_flashvsr_dit_hparams: kv_ratio must resolve to a positive kv_len");
    // This is the single point where a config `kv_ratio` becomes a graph `kv_len`, so it is where
    // the ring-buffer lowering's one supported value is enforced -- every build path (both export
    // tools, every in-memory test build) funnels through here, so no caller has to remember to call
    // `validate_flashvsr_legal_shape` first. See `flashvsr_required_kv_len`'s doc comment for the
    // measured reference behavior and for what generalizing this would actually take.
    OPENVINO_ASSERT(hp.kv_len == flashvsr_required_kv_len(),
                    "resolve_flashvsr_dit_hparams: window_attention.kv_ratio=",
                    cfg.window_attention.kv_ratio,
                    " resolves to kv_len=",
                    hp.kv_len,
                    ", but this port's fixed-capacity ring-buffer KV cache only implements kv_len==",
                    flashvsr_required_kv_len(),
                    " (chunk 0's latent frames ",
                    kFlashvsrChunk0LatentFrames,
                    " / temporal window ",
                    kFlashvsrWinF,
                    "). The reference's dynamic concat+trim cache does support other values -- it "
                    "treats kv_len as a quality knob -- so supporting one here means generalizing "
                    "flashvsr_ring_buffer_write_slot/_valid_slots and the warm-up ramp, not editing "
                    "a config.json");
    return hp;
}

// ============================= FlashvsrRMSNorm =============================

FlashvsrRMSNorm::FlashvsrRMSNorm(BuilderContext& ctx, const std::string& name, int32_t dim, float eps, Module* parent)
    : Module(name, ctx, parent), eps_(eps) {
    (void)dim;
    weight_ = &register_parameter("weight");
}

Tensor FlashvsrRMSNorm::forward(const Tensor& x) const {
    return ops::nn::rms_norm(x, weight_->value(), eps_, /*axis=*/-1);
}

// ============================= FlashvsrSelfAttention =============================

FlashvsrSelfAttention::FlashvsrSelfAttention(BuilderContext& ctx,
                                             const std::string& name,
                                             const FlashvsrDitConfig& cfg,
                                             Module* parent)
    : Module(name, ctx, parent),
      num_heads_(cfg.num_heads),
      head_dim_(cfg.head_dim()),
      dim_(cfg.dim),
      scale_(1.0f / std::sqrt(static_cast<float>(cfg.head_dim()))),
      norm_q_(ctx, "norm_q", cfg.dim, cfg.eps, this),
      norm_k_(ctx, "norm_k", cfg.dim, cfg.eps, this) {
    register_module("norm_q", &norm_q_);
    register_module("norm_k", &norm_k_);
    q_weight_ = &register_parameter("q.weight");
    q_bias_ = &register_parameter("q.bias");
    k_weight_ = &register_parameter("k.weight");
    k_bias_ = &register_parameter("k.bias");
    v_weight_ = &register_parameter("v.weight");
    v_bias_ = &register_parameter("v.bias");
    o_weight_ = &register_parameter("o.weight");
    o_bias_ = &register_parameter("o.bias");
}

FlashvsrSelfAttention::Output FlashvsrSelfAttention::forward(const Tensor& x,
                                                             const Tensor& cos,
                                                             const Tensor& sin,
                                                             const Tensor* pre_cache_k,
                                                             const Tensor* pre_cache_v,
                                                             int64_t f,
                                                             int64_t h,
                                                             int64_t w,
                                                             int64_t topk,
                                                             int64_t kv_len,
                                                             int64_t local_range) const {
    // Short in-body aliases for the shared structural constants -- bound, not re-spelled, so the
    // three attention builders can never disagree about `win`.
    constexpr int64_t kWf = kFlashvsrWinF;
    constexpr int64_t kWh = kFlashvsrWinH;
    constexpr int64_t kWw = kFlashvsrWinW;
    constexpr int64_t block_s = kFlashvsrBlockS;

    auto q_lin = linear_bias(x, *q_weight_, *q_bias_);
    auto k_lin = linear_bias(x, *k_weight_, *k_bias_);
    auto v_lin = linear_bias(x, *v_weight_, *v_bias_);
    q_lin = norm_q_.forward(q_lin);
    k_lin = norm_k_.forward(k_lin);

    // rope_apply: reshape to heads, rotate (interleaved-complex convention), flatten back to D.
    auto* op_ctx = x.context();
    auto cos_b = cos.unsqueeze(0);  // [1, L, head_dim/2]
    auto sin_b = sin.unsqueeze(0);
    auto* policy = &ctx().op_policy();
    auto to_heads = [&](const Tensor& t) { return t.reshape({1, 0, num_heads_, head_dim_}).permute({0, 2, 1, 3}); };
    auto from_heads = [&](const Tensor& t) { return t.permute({0, 2, 1, 3}).reshape({1, 0, dim_}); };

    // `ops::llm::apply_rope_interleave` internally converts its interleaved input into the
    // concatenated-halves ("rotate-half") layout `apply_rope`'s kernel expects, applies the
    // rotation, and returns the result STILL in that concatenated-halves layout -- it does not
    // convert back. `WanModel`'s `rope_apply` (`$DATA/torch_ref/wan_video_dit.py`) is defined to
    // preserve the original interleaved element ordering (it never permutes positions, only
    // rotates pairs in place), and that ordering is load-bearing here: `cache_k`/`cache_v` are
    // exported byte-for-byte as this block's real output (compared against golden captures, and
    // consumed as the next chunk's `pre_cache_k`/`pre_cache_v`), so we must convert back to
    // interleaved ordering after rotating (see `rotate_half_to_interleaved`'s doc comment for the
    // exact inverse permutation).
    auto q_heads = to_heads(q_lin);
    auto k_heads = to_heads(k_lin);
    q_heads = rotate_half_to_interleaved(ops::llm::apply_rope_interleave(q_heads, cos_b, sin_b, head_dim_, policy),
                                         head_dim_);
    k_heads = rotate_half_to_interleaved(ops::llm::apply_rope_interleave(k_heads, cos_b, sin_b, head_dim_, policy),
                                         head_dim_);
    auto q = from_heads(q_heads);
    auto k = from_heads(k_heads);
    auto v = v_lin;

    auto q5d = q.reshape({1, f, h, w, dim_});
    auto k5d = k.reshape({1, f, h, w, dim_});
    auto v5d = v.reshape({1, f, h, w, dim_});

    auto q_w = window_partition(q5d, f, h, w, dim_, kWf, kWh, kWw);
    auto k_w = window_partition(k5d, f, h, w, dim_, kWf, kWh, kWw);
    auto v_w = window_partition(v5d, f, h, w, dim_, kWf, kWh, kWw);

    const FlashvsrBlockGrid grid = flashvsr_block_grid_from_patch_grid(h, w);
    const int64_t base_h = grid.base_h;
    const int64_t base_w = grid.base_w;
    const int64_t one_len = grid.one_len;
    const int64_t new_block_n = (f / kWf) * one_len;

    if (pre_cache_k != nullptr && pre_cache_v != nullptr) {
        k_w = ops::concat({*pre_cache_k, k_w}, 0);
        v_w = ops::concat({*pre_cache_v, v_w}, 0);
    }
    const int64_t block_n = new_block_n;
    // The windowed KV cache carried in from the previous chunk is `kv_len * one_len` BLOCKS, not
    // `kv_len` blocks (`kv_len` counts temporal cache groups; each group spans the whole
    // `one_len = base_h*base_w` spatial block grid). Verified against a real 768x768 capture:
    // `one_len=36`, `kv_len=3`, `pre_cache_k.shape == [108,128,1536]` and the resulting
    // `k_w.shape[0] == 144 == 36 + 108` (`$DUMP/manifest.json`). The two only coincide at
    // `one_len == 1` (the 128x128 `tiny` profile), which is why this went unnoticed.
    const int64_t block_n_kv = block_n + (pre_cache_k != nullptr ? kv_len * one_len : 0);

    auto reorder_q = q_w.reshape({1, block_n * block_s, dim_});
    auto reorder_k = k_w.reshape({1, block_n_kv * block_s, dim_});
    auto reorder_v = v_w.reshape({1, block_n_kv * block_s, dim_});

    // --- pooled-window scores + the runtime top-k block mask ---
    auto pooled_q = q_w.mean(1, /*keepdim=*/false);  // [block_n, dim]
    auto pooled_k = k_w.mean(1, /*keepdim=*/false);  // [block_n_kv, dim]
    auto pooled_q_heads = pooled_q.reshape({block_n, num_heads_, head_dim_}).permute({1, 0, 2});
    auto pooled_k_heads = pooled_k.reshape({block_n_kv, num_heads_, head_dim_}).permute({1, 0, 2});
    auto pooled_scores = (ops::matmul(pooled_q_heads, pooled_k_heads, /*ta=*/false, /*tb=*/true) * scale_).unsqueeze(0);

    auto local_mask = build_local_mask_constant(op_ctx, base_h, base_w, local_range, block_n, block_n_kv);
    auto base_blockmask = build_flashvsr_block_attention_mask(pooled_scores, local_mask, /*seqlen=*/f / kWf, topk);

    auto tok_mask = repeat_interleave_axis(base_blockmask, 2, block_s, {1, num_heads_, block_n, block_n_kv});
    tok_mask = repeat_interleave_axis(tok_mask, 3, block_s, {1, num_heads_, block_n * block_s, block_n_kv});

    auto q_sdpa = to_heads(reorder_q);
    auto k_sdpa = to_heads(reorder_k);
    auto v_sdpa = to_heads(reorder_v);
    auto attn =
        ops::llm::sdpa(q_sdpa, k_sdpa, v_sdpa, scale_, /*softmax_axis=*/-1, &tok_mask, /*causal=*/false, policy);
    auto x_attn = from_heads(attn);  // [1, block_n*block_s, dim]

    auto windowed = x_attn.reshape({block_n, block_s, dim_});
    auto reversed = window_reverse(windowed, f, h, w, dim_, kWf, kWh, kWw);
    auto out_x = reversed.reshape({1, f * h * w, dim_});

    Tensor cache_k;
    Tensor cache_v;
    const int64_t cache_num = block_n_kv / one_len;
    if (cache_num > kv_len) {
        cache_k = ops::slice(k_w, one_len, kSliceToEnd, 1, /*axis=*/0);
        cache_v = ops::slice(v_w, one_len, kSliceToEnd, 1, /*axis=*/0);
    } else {
        cache_k = k_w;
        cache_v = v_w;
    }

    return Output{linear_bias(out_x, *o_weight_, *o_bias_), cache_k, cache_v};
}

// Dynamic-`h`/`w` counterpart of
// `forward`, mirroring it op-for-op for the window-partition/cache-carry plumbing -- every
// literal-int reshape/slice target that depended on `h`/`w` is replaced by its `Output<Node>`
// counterpart (`window_partition_dynamic_hw`/`window_reverse_dynamic_hw`, `shape::make`-built
// reshape targets, the dynamic-start `ops::slice` overload).
//
// `compatibility_mode` (`wan_video_dit.py:204-209`'s reference fallback for when the CUDA-only
// `block_sparse_attn_func` kernel isn't available): unlike `forward` (kept as the legacy masked
// reference implementation below), this path runs plain DENSE attention over the query block plus
// its full windowed KV cache -- no local/top-k block mask, no per-query-block `ov::op::v5::Loop`.
// This is what actually removes the Loop sub-network (30 per compiled graph) and the pooled-score/
// top-k mask construction that were the bulk of `flashvsr.sh`'s reported memory pressure; it does
// NOT change what KV history is visible (the windowed cache carry below is untouched), only how
// attention is computed over it. Deliberately NOT validated against the reference's block-sparse
// numerics (no CUDA GPU available to run `block_sparse_attn_func` for an A/B diff) -- an accepted,
// explicit divergence, not a "the authors validated this" swap.
FlashvsrSelfAttention::Output FlashvsrSelfAttention::forward_dynamic_hw(const Tensor& x,
                                                                        const Tensor& cos,
                                                                        const Tensor& sin,
                                                                        const Tensor* pre_cache_k,
                                                                        const Tensor* pre_cache_v,
                                                                        int64_t f,
                                                                        const ov::Output<ov::Node>& h,
                                                                        const ov::Output<ov::Node>& w,
                                                                        int64_t kv_len,
                                                                        bool needs_cache_slice) const {
    // See `forward_*`'s alias note above -- bound to the shared constants, never re-spelled.
    constexpr int64_t kWf = kFlashvsrWinF;
    constexpr int64_t kWh = kFlashvsrWinH;
    constexpr int64_t kWw = kFlashvsrWinW;
    constexpr int64_t block_s = kFlashvsrBlockS;

    auto q_lin = linear_bias(x, *q_weight_, *q_bias_);
    auto k_lin = linear_bias(x, *k_weight_, *k_bias_);
    auto v_lin = linear_bias(x, *v_weight_, *v_bias_);
    q_lin = norm_q_.forward(q_lin);
    k_lin = norm_k_.forward(k_lin);

    auto* op_ctx = x.context();
    auto cos_b = cos.unsqueeze(0);
    auto sin_b = sin.unsqueeze(0);
    auto* policy = &ctx().op_policy();
    auto to_heads = [&](const Tensor& t) { return t.reshape({1, 0, num_heads_, head_dim_}).permute({0, 2, 1, 3}); };
    auto from_heads = [&](const Tensor& t) { return t.permute({0, 2, 1, 3}).reshape({1, 0, dim_}); };

    auto q_heads = to_heads(q_lin);
    auto k_heads = to_heads(k_lin);
    q_heads = rotate_half_to_interleaved(ops::llm::apply_rope_interleave(q_heads, cos_b, sin_b, head_dim_, policy),
                                         head_dim_);
    k_heads = rotate_half_to_interleaved(ops::llm::apply_rope_interleave(k_heads, cos_b, sin_b, head_dim_, policy),
                                         head_dim_);
    auto q = from_heads(q_heads);
    auto k = from_heads(k_heads);
    auto v = v_lin;

    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto f_c = ops::const_vec(op_ctx, std::vector<int64_t>{f});
    auto dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{dim_});
    auto q5d = q.reshape(shape::make({one_c, f_c, h, w, dim_c}));
    auto k5d = k.reshape(shape::make({one_c, f_c, h, w, dim_c}));
    auto v5d = v.reshape(shape::make({one_c, f_c, h, w, dim_c}));

    auto q_w = window_partition_dynamic_hw(q5d, f, h, w, dim_, kWf, kWh, kWw);
    auto k_w = window_partition_dynamic_hw(k5d, f, h, w, dim_, kWf, kWh, kWw);
    auto v_w = window_partition_dynamic_hw(v5d, f, h, w, dim_, kWf, kWh, kWw);

    auto wh_c = ops::const_vec(op_ctx, std::vector<int64_t>{kWh});
    auto ww_c = ops::const_vec(op_ctx, std::vector<int64_t>{kWw});
    ov::Output<ov::Node> base_h = std::make_shared<ov::op::v1::Divide>(h, wh_c);
    ov::Output<ov::Node> base_w = std::make_shared<ov::op::v1::Divide>(w, ww_c);
    ov::Output<ov::Node> one_len = std::make_shared<ov::op::v1::Multiply>(base_h, base_w);
    auto nf_c = ops::const_vec(op_ctx, std::vector<int64_t>{f / kWf});
    ov::Output<ov::Node> block_n = std::make_shared<ov::op::v1::Multiply>(nf_c, one_len);

    if (pre_cache_k != nullptr && pre_cache_v != nullptr) {
        k_w = ops::concat({*pre_cache_k, k_w}, 0);
        v_w = ops::concat({*pre_cache_v, v_w}, 0);
    }
    ov::Output<ov::Node> block_n_kv = block_n;
    if (pre_cache_k != nullptr) {
        // `kv_len * one_len` cache BLOCKS, not `kv_len` -- see the static `forward`'s comment on the
        // same line for the reference derivation and the 768x768 evidence.
        auto kv_len_c = ops::const_vec(op_ctx, std::vector<int64_t>{kv_len});
        ov::Output<ov::Node> cache_blocks = std::make_shared<ov::op::v1::Multiply>(kv_len_c, one_len);
        block_n_kv = std::make_shared<ov::op::v1::Add>(block_n, cache_blocks);
    }

    auto block_s_c = ops::const_vec(op_ctx, std::vector<int64_t>{block_s});
    ov::Output<ov::Node> q_tok = std::make_shared<ov::op::v1::Multiply>(block_n, block_s_c);
    ov::Output<ov::Node> kv_tok = std::make_shared<ov::op::v1::Multiply>(block_n_kv, block_s_c);

    auto reorder_q = q_w.reshape(shape::make({one_c, q_tok, dim_c}));
    auto reorder_k = k_w.reshape(shape::make({one_c, kv_tok, dim_c}));
    auto reorder_v = v_w.reshape(shape::make({one_c, kv_tok, dim_c}));

    // `compatibility_mode`: dense SDPA over the whole query range against the whole (current-chunk +
    // windowed-cache) kv range, no mask -- see this function's doc comment. Mirrors
    // `FlashvsrCrossAttention::forward`'s own dense-SDPA call (no mask argument).
    auto q_sdpa = to_heads(reorder_q);
    auto k_sdpa = to_heads(reorder_k);
    auto v_sdpa = to_heads(reorder_v);
    auto attn =
        ops::llm::sdpa(q_sdpa, k_sdpa, v_sdpa, scale_, /*softmax_axis=*/-1, /*mask=*/nullptr, /*causal=*/false, policy);
    auto x_attn = from_heads(attn);  // [1, block_n*block_s, dim]

    // `block_n*block_s == f*h*w` exactly (both count the same total token set, just via a
    // differently-derived-but-equal `Output<Node>` expression) -- reused as `out_x`'s middle-axis
    // target below rather than re-deriving `f*h*w` a second, redundant way.
    auto windowed = x_attn.reshape(shape::make({block_n, block_s_c, dim_c}));
    auto reversed = window_reverse_dynamic_hw(windowed, f, h, w, dim_, kWf, kWh, kWw);
    auto out_x = reversed.reshape(shape::make({one_c, q_tok, dim_c}));

    Tensor cache_k;
    Tensor cache_v;
    if (needs_cache_slice) {
        auto stop_c = ops::const_vec(op_ctx, std::vector<int64_t>{kSliceToEnd});
        cache_k = ops::slice(k_w, one_len, stop_c, 1, /*axis=*/0);
        cache_v = ops::slice(v_w, one_len, stop_c, 1, /*axis=*/0);
    } else {
        cache_k = k_w;
        cache_v = v_w;
    }

    return Output{linear_bias(out_x, *o_weight_, *o_bias_), cache_k, cache_v};
}

// Dual-source (ring + cur) ring-buffer counterpart,
// wired into `create_flashvsr_dit_model` in place of the prior single-source scheme.
// `pre_cache_k`/`pre_cache_v` carry ONLY ring history (written by a PRIOR chunk) -- never this
// chunk's own new K/V. `BlockSparseAttention`/`DraftBlockMask` read ring and `k_new_groups_f16`/
// `v_new_groups_f16` (THIS chunk's own new K/V, already computed, never written to cache before being
// read) as two independent sources, merged only inside the online-softmax accumulator (see
// `ov::op::internal::BlockSparseAttention`'s dual-source constructor doc comment) -- never physically
// concatenated (except in the `Dense`/`HostF32` legacy branches below, which stay single-source at the
// op level by design -- see those branches' own comments). The ring write-back for the NEXT chunk is
// fused directly into `BlockSparseAttention`'s own execution (`write_to_cache=true`, targeting
// `pre_cache_k`/`pre_cache_v` themselves), dispatched as an internal kernel stage strictly AFTER this
// chunk's own attention compute -- there is no separate write node and no `.carry_out` `Result` any
// more (see that call site's doc comment for the full rationale, and the now-removed `RingCacheWrite`
// op this design replaces).
//
// `pre_cache_k`/`pre_cache_v`: ring-only history, a plain `ov::op::v0::Parameter` output,
// `[1, Lk_cache, num_heads_, head_dim_]` -- `BlockSparseAttention`'s own native `[B,L,H,D]`
// layout, chosen specifically so this Parameter connects DIRECTLY to `BlockSparseAttention`'s
// `key_cache`/`value_cache` (merged with the write-back target -- see that op's class doc comment)
// with NO reshape node in between: the write-back's correctness depends on the physical memory
// `key_cache`/`value_cache` bind to being EXACTLY the `RemoteTensor` `FlashvsrRingCacheManager` bound
// to this Parameter, and a reshape node's "is it zero-copy" is an intel_gpu implementation detail,
// not a guarantee -- removing the reshape removes the question entirely, not just the risk.
// `Lk_cache = num_slots*one_len*block_s` is the Parameter's one dynamic axis (`num_slots = kv_len`,
// NOT `kv_len+1` -- a dual-source read never needs a spare slot for this chunk's own
// write-then-read-back, since this chunk never reads back its own write); never null, always full
// shape (zero-init is a one-shot host-side step owned by `FlashvsrRingCacheManager`, run once per
// fresh `InferRequest`).
//
// `cache_precision == Fp16` (default): the Parameter is plain f16, and `DraftBlockMask`'s windowed
// `k_ring_windows` input is a plain reshape of this SAME Parameter (`flat_cache_k`/`flat_cache_v`
// below) -- safe to reshape there because `DraftBlockMask` is a read-only consumer (no write-back
// correctness depends on it). `cache_precision == Int8`: the Parameter is u8, BY_TOKEN affine,
// `head_dim_` widened by a packed f16 scale + f16 zero-point per (token, kv_head) entry (see
// `ve1::BlockSparseAttention::get_packed_cache_last_dim()`, the single source of
// truth for the widened width), appended by the GPU kernel's own write-back -- the newly-computed
// "cur" K/V stay plain f16 in both modes, see the `BlockSparseAttention` construction site below.
// In this mode the reshape-is-safe argument above no longer holds: once scale/zp live inside the
// tensor's own tail, a generic Reshape can't safely sit between the Parameter and EITHER op any
// more, so `DraftBlockMask` must ALSO connect to this Parameter directly (zero intervening nodes,
// the same PA-style contract `BlockSparseAttention` already satisfies unconditionally) -- see the
// `DraftBlockMask` construction site below for how `k_ring_windows` picks between the two forms.
//
// `write_slot`/`valid_slots`: per-chunk runtime scalars, re-derived for this ordering (see
// `flashvsr_ring_buffer_write_slot`/`_valid_slots` in the header for the formulas and their
// hand-traced derivation). `valid_slots` means "how many ring SLOTS hold real history BEFORE this
// chunk's write" (0 at chunk 0, `kv_len` every chunk after) -- PagedAttention-style `past_lens`,
// mirrored here: `pre_cache_k`/`pre_cache_v` are NEVER narrowed to "this chunk's valid length" (doing
// so crashes intel_gpu's kernel-argument binding at chunk 0/warmup, since the narrowed tensor is
// genuinely 0-element there -- see the Step 2a-fix plan section for the full diagnosis); instead
// `valid_slots` is passed straight through as a new `ov::op::internal::DraftBlockMask` input (that op
// is the one that actually needs to know "how much of ring_windows is real" -- `BlockSparseAttention`
// itself needs no such input, since it just respects `block_mask`'s per-block skip decisions, which
// `DraftBlockMask` already computed using `valid_slots`). `write_slot`/`slot_ids` still feed
// `BlockSparseAttention`'s `write_indices` input exactly as before, just with `num_slots = kv_len`.
FlashvsrSelfAttention::Output FlashvsrSelfAttention::forward_dynamic_fhw(const Tensor& x,
                                                                         const Tensor& cos,
                                                                         const Tensor& sin,
                                                                         const Tensor& pre_cache_k,
                                                                         const Tensor& pre_cache_v,
                                                                         const ov::Output<ov::Node>& f,
                                                                         const ov::Output<ov::Node>& h,
                                                                         const ov::Output<ov::Node>& w,
                                                                         int64_t kv_len,
                                                                         const ov::Output<ov::Node>& write_slot,
                                                                         const ov::Output<ov::Node>& valid_slots,
                                                                         FlashvsrAttentionMode mode,
                                                                         FlashvsrBlockMaskBackend mask_backend,
                                                                         FlashvsrCachePrecision cache_precision,
                                                                         const Tensor* local_mask,
                                                                         const Tensor* topk,
                                                                         bool key_cache_by_channel) const {
    // See `forward_*`'s alias note above -- bound to the shared constants, never re-spelled.
    constexpr int64_t kWf = kFlashvsrWinF;
    constexpr int64_t kWh = kFlashvsrWinH;
    constexpr int64_t kWw = kFlashvsrWinW;
    constexpr int64_t block_s = kFlashvsrBlockS;
    const int64_t num_slots = kv_len;

    // Defense-in-depth only: the authoritative rejection is `FlashvsrWindowAttentionConfig::
    // validate()` (int8 cache_precision requires BlockSparse mode + CmKernel mask_backend, since
    // the Dense/HostF32 branches below have no understanding of a packed-u8 cache). This backstop
    // only matters for a caller that constructs `FlashvsrSelfAttention`/`FlashvsrDiTBlock` directly
    // rather than through `create_flashvsr_dit_model` + `resolve_flashvsr_dit_hparams`.
    OPENVINO_ASSERT(
        cache_precision == FlashvsrCachePrecision::Fp16 ||
            (mode == FlashvsrAttentionMode::BlockSparse && mask_backend == FlashvsrBlockMaskBackend::CmKernel),
        "forward_dynamic_fhw: Int8 cache_precision requires BlockSparse mode + CmKernel mask_backend");

    auto q_lin = linear_bias(x, *q_weight_, *q_bias_);
    auto k_lin = linear_bias(x, *k_weight_, *k_bias_);
    auto v_lin = linear_bias(x, *v_weight_, *v_bias_);
    q_lin = norm_q_.forward(q_lin);
    k_lin = norm_k_.forward(k_lin);

    auto* op_ctx = x.context();
    auto cos_b = cos.unsqueeze(0);
    auto sin_b = sin.unsqueeze(0);
    auto* policy = &ctx().op_policy();
    auto to_heads = [&](const Tensor& t) { return t.reshape({1, 0, num_heads_, head_dim_}).permute({0, 2, 1, 3}); };
    auto from_heads = [&](const Tensor& t) { return t.permute({0, 2, 1, 3}).reshape({1, 0, dim_}); };

    auto q_heads = to_heads(q_lin);
    auto k_heads = to_heads(k_lin);
    q_heads = rotate_half_to_interleaved(ops::llm::apply_rope_interleave(q_heads, cos_b, sin_b, head_dim_, policy),
                                         head_dim_);
    k_heads = rotate_half_to_interleaved(ops::llm::apply_rope_interleave(k_heads, cos_b, sin_b, head_dim_, policy),
                                         head_dim_);
    auto q = from_heads(q_heads);
    auto k = from_heads(k_heads);
    auto v = v_lin;

    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{dim_});
    auto q5d = q.reshape(shape::make({one_c, f, h, w, dim_c}));
    auto k5d = k.reshape(shape::make({one_c, f, h, w, dim_c}));
    auto v5d = v.reshape(shape::make({one_c, f, h, w, dim_c}));

    auto q_w = window_partition_dynamic_fhw(q5d, f, h, w, dim_, kWf, kWh, kWw);
    // `k_w`/`v_w`: THIS chunk's own new windows (`n_new*one_len` blocks) -- the "cur" source; never
    // written to the ring cache before being read by this chunk's own attention.
    auto k_w = window_partition_dynamic_fhw(k5d, f, h, w, dim_, kWf, kWh, kWw);
    auto v_w = window_partition_dynamic_fhw(v5d, f, h, w, dim_, kWf, kWh, kWw);

    auto wh_c = ops::const_vec(op_ctx, std::vector<int64_t>{kWh});
    auto ww_c = ops::const_vec(op_ctx, std::vector<int64_t>{kWw});
    ov::Output<ov::Node> base_h = std::make_shared<ov::op::v1::Divide>(h, wh_c);
    ov::Output<ov::Node> base_w = std::make_shared<ov::op::v1::Divide>(w, ww_c);
    ov::Output<ov::Node> one_len = std::make_shared<ov::op::v1::Multiply>(base_h, base_w);
    ov::Output<ov::Node> block_n = shape::dim(q_w, 0);
    auto block_s_c = ops::const_vec(op_ctx, std::vector<int64_t>{block_s});

    // `n_new` (temporal groups this chunk contributes as "cur") is `f/kWf`, not a new input: `kv_len`
    // groups at chunk 0, 1 group every steady-state chunk -- same derivation as the single-source
    // scheme this supersedes.
    auto kwf_c = ops::const_vec(op_ctx, std::vector<int64_t>{kWf});
    ov::Output<ov::Node> n_new = std::make_shared<ov::op::v1::Divide>(f, kwf_c);
    Tensor n_new_scalar = Tensor(n_new, op_ctx).squeeze(0);  // `ov::op::v4::Range` needs a 0-D stop.
    auto num_slots_c = ops::const_vec(op_ctx, std::vector<int64_t>{num_slots});

    auto slot_offsets = ops::range(n_new_scalar, /*start=*/0, /*step=*/1, ov::element::i64);  // [n_new]
    ov::Output<ov::Node> raw_slots = std::make_shared<ov::op::v1::Add>(write_slot, slot_offsets.output());
    ov::Output<ov::Node> slot_ids =
        std::make_shared<ov::op::v1::Mod>(raw_slots, num_slots_c, ov::op::AutoBroadcastType::NUMPY);

    auto k_new_groups = k_w.reshape(shape::make({n_new, one_len, block_s_c, dim_c}));
    auto v_new_groups = v_w.reshape(shape::make({n_new, one_len, block_s_c, dim_c}));

    // `pre_cache_k`/`pre_cache_v` are f16 Parameters (see this function's doc comment for why), and
    // `BlockSparseAttention`'s write-back requires its "cur" inputs (the data actually scattered into
    // the cache) to share the cache's own element type, so this chunk's f32-computed new groups are
    // cast to f16 here -- this same f16 tensor is ALSO the "cur" source dual-source attention reads
    // below, so the cast is shared between the write-back and the read, not duplicated.
    auto k_new_groups_f16 = ops::convert(k_new_groups, ov::element::f16);
    auto v_new_groups_f16 = ops::convert(v_new_groups, ov::element::f16);

    // Ring read, production path (`BlockSparse` mode, both mask backends): `pre_cache_k`/
    // `pre_cache_v` themselves (NOT a post-write result -- this chunk's own write happens later,
    // after attention, and feeds only the NEXT chunk), flattened back to block form -- the FULL ring,
    // NEVER narrowed to "this chunk's valid prefix" (see this function's doc comment above for why:
    // narrowing to a possibly-zero-length tensor crashes intel_gpu's kernel-argument binding at
    // chunk 0/warmup). `flat_cache_k`/`flat_cache_v` feed `DraftBlockMask`'s `k_ring_windows` input
    // directly below (fp16 cache only -- see the packed-metadata-width note below); `pre_cache_k`/
    // `pre_cache_v` themselves (no reshape at all) feed `BlockSparseAttention`'s `key_cache`/
    // `value_cache` in both cache-precision modes.
    //
    // `flat_cache_k`/`flat_cache_v` and everything derived from them below (`sdpa_k_ring`/
    // `sdpa_v_ring`, `reorder_k_ring`/`reorder_v_ring`) are built ONLY when `cache_precision ==
    // Fp16`: once `pre_cache_k`/`pre_cache_v` are `Int8`-mode u8 Parameters, their physical last dim
    // is `head_dim` plus `BlockSparseAttention::get_packed_cache_last_dim()`'s packed-metadata
    // width, not `dim_` (`num_heads_*head_dim_`), so this reshape's element count would not even
    // match -- it would throw at graph-construction
    // time, not just become a harmless unused node. This is safe to skip unconditionally in `Int8`
    // mode because these are legacy-branch-only values (`Dense`/`HostF32`, read below), and the
    // top-of-function assert already guarantees `Int8` never reaches either branch.
    Tensor flat_cache_k, flat_cache_v, sdpa_k_ring, sdpa_v_ring, reorder_k_ring, reorder_v_ring;
    ov::Output<ov::Node> block_n_kv_ring, kv_tok_ring;
    if (cache_precision == FlashvsrCachePrecision::Fp16) {
        flat_cache_k = pre_cache_k.reshape({-1, block_s, dim_});
        flat_cache_v = pre_cache_v.reshape({-1, block_s, dim_});

        // Legacy-only (`Dense`/`HostF32` branches below): a host-side `Slice` to the valid prefix,
        // kept exactly as before -- these two non-production branches rely on slicing to 0 rows at
        // chunk0 to naturally degenerate into "cur only" (see the `Dense` branch's own comment
        // below), and have no `valid_slots`-aware masking mechanism of their own, so they must keep
        // narrowing the tensor itself rather than switching to the PagedAttention-style design the
        // production path now uses.
        ov::Output<ov::Node> ring_valid_len = std::make_shared<ov::op::v1::Multiply>(valid_slots, one_len);
        auto zero_c = ops::const_vec(op_ctx, std::vector<int64_t>{0});
        sdpa_k_ring = ops::slice(flat_cache_k, zero_c, ring_valid_len, /*step=*/1, /*axis=*/0);
        sdpa_v_ring = ops::slice(flat_cache_v, zero_c, ring_valid_len, /*step=*/1, /*axis=*/0);
        block_n_kv_ring = shape::dim(sdpa_k_ring, 0);
        kv_tok_ring = std::make_shared<ov::op::v1::Multiply>(block_n_kv_ring, block_s_c);
        reorder_k_ring = sdpa_k_ring.reshape(shape::make({one_c, kv_tok_ring, dim_c}));
        reorder_v_ring = sdpa_v_ring.reshape(shape::make({one_c, kv_tok_ring, dim_c}));
    }

    // Cur source: this chunk's own new K/V, block form -- never touches the ring cache before being
    // read.
    auto sdpa_k_cur = k_new_groups_f16.reshape({-1, block_s, dim_});
    auto sdpa_v_cur = v_new_groups_f16.reshape({-1, block_s, dim_});
    ov::Output<ov::Node> block_n_kv_cur = shape::dim(sdpa_k_cur, 0);

    ov::Output<ov::Node> q_tok = std::make_shared<ov::op::v1::Multiply>(block_n, block_s_c);
    ov::Output<ov::Node> kv_tok_cur = std::make_shared<ov::op::v1::Multiply>(block_n_kv_cur, block_s_c);

    auto reorder_q = q_w.reshape(shape::make({one_c, q_tok, dim_c}));
    auto reorder_k_cur = sdpa_k_cur.reshape(shape::make({one_c, kv_tok_cur, dim_c}));
    auto reorder_v_cur = sdpa_v_cur.reshape(shape::make({one_c, kv_tok_cur, dim_c}));

    Tensor x_attn;
    if (mode == FlashvsrAttentionMode::Dense) {
        // `compatibility_mode`: not dual-source at the op level (no CM kernel involved) -- per the
        // confirmed scope decision, this legacy/unused-in-production branch stays correct via a plain
        // host-side `ops::concat(ring, cur)` rather than growing its own dual-source variant. `q` is
        // f32; `reorder_k_ring`/`reorder_k_cur` (and the `v` counterparts) are both already f16 (the
        // ring cache's and `k_new_groups_f16`'s own native type) -- converted back to f32 after
        // concatenation so SDPA sees matching operand types.
        // NOTE: this branch has NO ring write-back mechanism (the fused write-back lives entirely
        // inside `BlockSparseAttention`, used only by the `else` branch below) -- it does not persist
        // `k_new_groups_f16`/`v_new_groups_f16` into `pre_cache_k`/`pre_cache_v` for the next chunk at
        // all. Acceptable only because this branch is not used by any production bundle (see its doc
        // comment above); it is NOT correct for genuine multi-chunk streaming.
        auto k_cat = ops::concat({reorder_k_ring, reorder_k_cur}, 1);
        auto v_cat = ops::concat({reorder_v_ring, reorder_v_cur}, 1);
        auto k_f32 = ops::convert(k_cat, ov::element::f32);
        auto v_f32 = ops::convert(v_cat, ov::element::f32);
        auto q_sdpa = to_heads(reorder_q);
        auto k_sdpa = to_heads(k_f32);
        auto v_sdpa = to_heads(v_f32);
        auto attn = ops::llm::sdpa(
            q_sdpa, k_sdpa, v_sdpa, scale_, /*softmax_axis=*/-1, /*mask=*/nullptr, /*causal=*/false, policy);
        x_attn = from_heads(attn);  // [1, block_n*block_s, dim]
    } else {
        OPENVINO_ASSERT(local_mask != nullptr && topk != nullptr,
                        "flashvsr self-attention: BlockSparse mode requires non-null local_mask/topk");
        // `block_sparse`: dual-source `ov::op::internal::BlockSparseAttention` (`thirdparty/openvino`'s
        // intel_gpu CM kernel, GPU-only, fp16-only, `block_size_q==block_size_kv` fixed at
        // `block_s==128`) -- ring (history) and cur (this chunk's own new K/V) are read as two
        // independent sources and merged only inside the kernel's online-softmax accumulator, never
        // physically concatenated (see that op's dual-source constructor doc comment). `block_mask` is
        // built by ONE of two `mask_backend`-selected sequences (see `FlashvsrBlockMaskBackend`'s doc
        // comment) -- everything from here on is common to both.
        Tensor base_blockmask;
        if (mask_backend == FlashvsrBlockMaskBackend::CmKernel) {
            // Dual-source `ov::op::internal::DraftBlockMask` -- pools ring and cur windows
            // independently and only combines their (small, per-window-mean) pooled outputs before
            // scoring/top-k (see that op's dual-source constructor doc comment); `local_mask` is
            // `FlashvsrDitIO::kLocalMask`'s `[HW,HW]` u8 boolean Parameter, `n_new`/`topk` are the SAME
            // runtime seqlen/topk values the `HostF32` branch below consumes. `valid_slots`/
            // `num_slots` (PagedAttention-style `past_lens`) tell this op how many of the ring
            // cache's leading windows are real history (0 at chunk0/warmup) -- see this function's
            // doc comment above for why the FULL, never-narrowed ring is passed here instead of a
            // host-side-sliced tensor.
            // GPU workaround (carried over from the single-source scheme this supersedes): feeding a
            // ring/cur tensor to `DraftBlockMask` without a non-no-op merge-then-split reshape has been
            // observed to fail intel_gpu kernel-cache compilation when the edge comes from a fused
            // scatter/carry primitive. `flat_cache_k` (a genuine merge-then-split reshape of the
            // Parameter) already satisfies this for the fp16 ring side; applied defensively to cur
            // here too -- it no longer passes through a `ScatterUpdateCarryFusion`-fused edge either,
            // so it may no longer need this, but that has not been verified on real hardware, so it
            // is kept rather than assumed away.
            //
            // `k_ring_windows` (this op's 2nd input): `cache_precision == Fp16` feeds `flat_cache_k`
            // (the windowed `[Nk_ring, block_s, D]` reshape above); `Int8` feeds `pre_cache_k`
            // directly in its raw, unwindowed, rank-4 `[1, Lk_cache, Hkv, E+4]` form -- once scale/zp
            // live inside the tensor's own tail, a generic Reshape can no longer safely sit between
            // FlashVSR's RemoteTensor-bound cache Parameter and this op (the SAME PA-style
            // zero-intervening-nodes contract `BlockSparseAttention`'s `key_cache`/`value_cache`
            // already imposes unconditionally, just below), so the CM kernel does its own
            // window-index arithmetic instead for the compressed case (see `draft_block_mask_pool.cm`).
            auto k_ring_windows =
                cache_precision == FlashvsrCachePrecision::Fp16 ? flat_cache_k.output() : pre_cache_k.output();
            auto k_cur_static = reorder_k_cur.reshape({-1, block_s, dim_});
            auto q_w_f16 = ops::convert(q_w, ov::element::f16);
            base_blockmask = Tensor(create_ve1_draft_block_mask(q_w_f16.output(),
                                                                k_ring_windows,
                                                                k_cur_static.output(),
                                                                local_mask->output(),
                                                                topk->output(),
                                                                valid_slots,
                                                                num_heads_,
                                                                num_slots,
                                                                cache_precision == FlashvsrCachePrecision::Int8,
                                                                key_cache_by_channel),
                                    op_ctx);
        } else {
            // `HostF32`: per the confirmed scope decision, this legacy/unused-in-production branch
            // stays correct via a plain host-side `ops::concat(ring, cur)` of the block-form K before
            // the existing pooled-score construction, rather than growing its own dual-source variant.
            // The concat's ring-then-cur column order matches `BlockSparseAttention`'s dual-source
            // `block_mask` convention exactly, so the mask this produces is usable unchanged below.
            auto sdpa_k_concat = ops::concat({sdpa_k_ring, sdpa_k_cur}, 0);
            auto sdpa_k_f32 = ops::convert(sdpa_k_concat, ov::element::f32);
            ov::Output<ov::Node> block_n_kv = std::make_shared<ov::op::v1::Add>(block_n_kv_ring, block_n_kv_cur);
            auto num_heads_c = ops::const_vec(op_ctx, std::vector<int64_t>{num_heads_});
            auto head_dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{head_dim_});
            auto pooled_q = q_w.mean(1, /*keepdim=*/false);         // [block_n, dim]
            auto pooled_k = sdpa_k_f32.mean(1, /*keepdim=*/false);  // [block_n_kv, dim] -- FULL kv range.
            auto pooled_q_heads = pooled_q.reshape(shape::make({block_n, num_heads_c, head_dim_c})).permute({1, 0, 2});
            auto pooled_k_heads =
                pooled_k.reshape(shape::make({block_n_kv, num_heads_c, head_dim_c})).permute({1, 0, 2});
            auto pooled_scores =
                (ops::matmul(pooled_q_heads, pooled_k_heads, /*ta=*/false, /*tb=*/true) * scale_).unsqueeze(0);
            base_blockmask = build_flashvsr_block_attention_mask_dynamic_kv(
                pooled_scores, *local_mask, num_heads_, n_new, topk->output());
        }

        // `[B,L,H,D]` layout `BlockSparseAttention` expects (unlike SDPA's `[B,H,L,D]`) -- plain
        // reshapes of the already-`[1,tok,dim]` cur merged form, no permute needed. `q_bsa`/`k_bsa_cur`/
        // `v_bsa_cur` only -- `key_cache`/`value_cache` below are `pre_cache_k`/`pre_cache_v`
        // THEMSELVES, with no reshape at all (see this function's doc comment above for why: that op's
        // write-back target IS `key_cache`/`value_cache`, merged with the former separate `cache_k`/
        // `cache_v` inputs -- see the core op's class doc comment -- and the write-back's correctness
        // depends on this Parameter's physical memory being reached directly, not through a reshape
        // node whose zero-copy-ness is an intel_gpu implementation detail rather than a guarantee).
        auto q_bsa = reorder_q.reshape({1, 0, num_heads_, head_dim_});
        auto k_bsa_cur = reorder_k_cur.reshape({1, 0, num_heads_, head_dim_});
        auto v_bsa_cur = reorder_v_cur.reshape({1, 0, num_heads_, head_dim_});
        auto q_f16 = ops::convert(q_bsa, ov::element::f16);
        // `k_bsa_cur`/`v_bsa_cur` are already f16 (`k_new_groups_f16`'s own native type) -- no extra
        // cast needed, and this holds in `Int8` cache-precision mode too, NOT just because they
        // happen to already be f16: the CM kernel's own write-back never quantizes "cur" (`updates`),
        // only the persistent cache itself, regardless of `cache_precision` (see
        // `block_sparse_attention_cache_write.cm`'s header comment) -- so `k_bsa_cur`/`v_bsa_cur`
        // stay plain f16 unconditionally, while `pre_cache_k`/`pre_cache_v` are f16 in `Fp16` mode
        // and u8 (packed scale/zp tail) in `Int8` mode.

        // `pre_cache_k`/`pre_cache_v` double as both `key_cache`/`value_cache` (the attention read
        // source) AND the fused write-back's target buffer: `BlockSparseAttention` scatters
        // `k_bsa_cur`/`v_bsa_cur` into them at `slot_ids`, as a GPU-side in-place side effect of its
        // OWN execution, strictly after this call's attention compute (see that op's class doc
        // comment). This replaces the old separate `RingCacheWrite` node entirely -- there is no
        // `.carry_out` `Result` to export any more, since the write is no longer a standalone graph
        // node that could be dead-code-eliminated; it is internal plumbing of this one
        // `BlockSparseAttention` op, which already has a genuine, non-orphaned output (this chunk's
        // attention result).
        Tensor attn_f16(create_ve1_block_sparse_attention(q_f16.output(),
                                                          pre_cache_k.output(),
                                                          pre_cache_v.output(),
                                                          k_bsa_cur.output(),
                                                          v_bsa_cur.output(),
                                                          base_blockmask.output(),
                                                          scale_,
                                                          slot_ids,
                                                          block_s,
                                                          block_s,
                                                          /*causal=*/false,
                                                          key_cache_by_channel),
                        op_ctx);
        auto attn_out = ops::convert(attn_f16, ov::element::f32);  // [1, tok, num_heads, head_dim]
        x_attn = attn_out.reshape({1, 0, dim_});                   // merge trailing two axes -> [1, tok, dim]
    }

    auto windowed = x_attn.reshape(shape::make({block_n, block_s_c, dim_c}));
    auto reversed = window_reverse_dynamic_fhw(windowed, f, h, w, dim_, kWf, kWh, kWw);
    auto out_x = reversed.reshape(shape::make({one_c, q_tok, dim_c}));

    // Ring-buffer persistence for the NEXT chunk is now a pure GPU-side side effect of the
    // `BlockSparseAttention` call above (`write_to_cache=true`) in the `BlockSparse` mode branch --
    // there is no separate write node here any more (see that call site's doc comment), so `Output`'s
    // `cache_k`/`cache_v` fields (shared with `forward`/`forward_dynamic_hw`'s own Variable-based
    // scheme) are vestigial for this function and returned empty; `create_flashvsr_dit_model` no
    // longer reads them. NOTE: the `Dense` (compatibility_mode) branch above has NO write-back
    // mechanism at all -- it is documented as not used by any production bundle, and does not persist
    // ring history across chunks (see that branch's own comment).
    return Output{linear_bias(out_x, *o_weight_, *o_bias_), Tensor(), Tensor()};
}

// ============================= FlashvsrCrossAttention =============================

FlashvsrCrossAttention::FlashvsrCrossAttention(
    BuilderContext& ctx, const std::string& name, const FlashvsrDitConfig& cfg, int32_t block_index, Module* parent)
    : Module(name, ctx, parent),
      num_heads_(cfg.num_heads),
      head_dim_(cfg.head_dim()),
      scale_(1.0f / std::sqrt(static_cast<float>(cfg.head_dim()))),
      norm_q_(ctx, "norm_q", cfg.dim, cfg.eps, this) {
    register_module("norm_q", &norm_q_);
    q_weight_ = &register_parameter("q.weight");
    q_bias_ = &register_parameter("q.bias");
    o_weight_ = &register_parameter("o.weight");
    o_bias_ = &register_parameter("o.bias");
    // Precomputed constants (see class doc): not `k.weight`/`v.weight` -- this family never runs
    // `cross_attn.k`/`cross_attn.v` at graph-build/run time. Live in `cross_attn_kv.f32.safetensors`
    // under `block<NN>.cache_k`/`cache_v`, not this module's auto-derived qualified path.
    cache_k_ = &register_parameter("cache_k");
    cache_v_ = &register_parameter("cache_v");
    bind_flat_block_key(cache_k_, block_index, "cache_k");
    bind_flat_block_key(cache_v_, block_index, "cache_v");
}

Tensor FlashvsrCrossAttention::forward(const Tensor& x) const {
    auto q_lin = norm_q_.forward(linear_bias(x, *q_weight_, *q_bias_));
    const Tensor& k = cache_k_->value();
    const Tensor& v = cache_v_->value();

    auto to_heads = [&](const Tensor& t, int64_t seq_placeholder) {
        (void)seq_placeholder;
        return t.reshape({1, 0, num_heads_, head_dim_}).permute({0, 2, 1, 3});
    };
    auto q_heads = to_heads(q_lin, 0);
    auto k_heads = to_heads(k, 0);
    auto v_heads = to_heads(v, 0);

    auto* policy = &ctx().op_policy();
    auto attn = ops::llm::sdpa(q_heads, k_heads, v_heads, scale_, -1, nullptr, false, policy);
    auto merged = attn.permute({0, 2, 1, 3}).reshape({1, 0, num_heads_ * head_dim_});
    return linear_bias(merged, *o_weight_, *o_bias_);
}

// ============================= FlashvsrDiTBlock =============================

FlashvsrDiTBlock::FlashvsrDiTBlock(
    BuilderContext& ctx, const std::string& name, const FlashvsrDitConfig& cfg, int32_t block_index, Module* parent)
    : Module(name, ctx, parent),
      eps_(cfg.eps),
      dim_(cfg.dim),
      ffn_token_splits_(cfg.ffn_token_splits),
      self_attn_(ctx, "self_attn", cfg, this),
      cross_attn_(ctx, "cross_attn", cfg, block_index, this) {
    register_module("self_attn", &self_attn_);
    register_module("cross_attn", &cross_attn_);

    norm3_weight_ = &register_parameter("norm3.weight");
    norm3_bias_ = &register_parameter("norm3.bias");

    ffn0_weight_ = &register_parameter("ffn.0.weight");
    ffn0_bias_ = &register_parameter("ffn.0.bias");
    ffn2_weight_ = &register_parameter("ffn.2.weight");
    ffn2_bias_ = &register_parameter("ffn.2.bias");

    // Precomputed per-block AdaLN constants (see class doc), from `time_embed.f32.safetensors`'s
    // `block<NN>.*`, not this module's auto-derived qualified path.
    shift_msa_ = &register_parameter("shift_msa");
    scale_msa_ = &register_parameter("scale_msa");
    gate_msa_ = &register_parameter("gate_msa");
    shift_mlp_ = &register_parameter("shift_mlp");
    scale_mlp_ = &register_parameter("scale_mlp");
    gate_mlp_ = &register_parameter("gate_mlp");
    bind_flat_block_key(shift_msa_, block_index, "shift_msa");
    bind_flat_block_key(scale_msa_, block_index, "scale_msa");
    bind_flat_block_key(gate_msa_, block_index, "gate_msa");
    bind_flat_block_key(shift_mlp_, block_index, "shift_mlp");
    bind_flat_block_key(scale_mlp_, block_index, "scale_mlp");
    bind_flat_block_key(gate_mlp_, block_index, "gate_mlp");
}

FlashvsrDiTBlock::Output FlashvsrDiTBlock::forward(const Tensor& x,
                                                   const Tensor& cos,
                                                   const Tensor& sin,
                                                   const Tensor* pre_cache_k,
                                                   const Tensor* pre_cache_v,
                                                   int64_t f,
                                                   int64_t h,
                                                   int64_t w,
                                                   int64_t topk,
                                                   int64_t kv_len,
                                                   int64_t local_range) const {
    auto normed1 = modulate(ops::nn::layer_norm_mvn(x, eps_), shift_msa_->value(), scale_msa_->value());
    auto self_out = self_attn_.forward(normed1, cos, sin, pre_cache_k, pre_cache_v, f, h, w, topk, kv_len, local_range);

    auto h1 = x + gate_msa_->value() * self_out.hidden;
    auto normed3 = ops::nn::layer_norm_mvn(h1, norm3_weight_->value(), &norm3_bias_->value(), eps_);
    h1 = h1 + cross_attn_.forward(normed3);

    auto normed2 = modulate(ops::nn::layer_norm_mvn(h1, eps_), shift_mlp_->value(), scale_mlp_->value());
    auto ffn_h = linear_bias(normed2, *ffn0_weight_, *ffn0_bias_);
    ffn_h = ops::nn::gelu(ffn_h, /*approximate=*/true);
    ffn_h = linear_bias(ffn_h, *ffn2_weight_, *ffn2_bias_);
    h1 = h1 + gate_mlp_->value() * ffn_h;

    return Output{h1, self_out.cache_k, self_out.cache_v};
}

// Dynamic-`h`/`w` counterpart of `forward` -- identical apart
// from routing through `FlashvsrSelfAttention::forward_dynamic_hw` (see that function's doc comment
// for `needs_cache_slice` and the `compatibility_mode` design decision); `norm1`/`norm3`/cross-attn/
// `ffn` are unchanged (last-axis only, already dynamic-shape-safe via their `reshape({1,0,...})`
// calls' `0`-special-value).
FlashvsrDiTBlock::Output FlashvsrDiTBlock::forward_dynamic_hw(const Tensor& x,
                                                              const Tensor& cos,
                                                              const Tensor& sin,
                                                              const Tensor* pre_cache_k,
                                                              const Tensor* pre_cache_v,
                                                              int64_t f,
                                                              const ov::Output<ov::Node>& h,
                                                              const ov::Output<ov::Node>& w,
                                                              int64_t kv_len,
                                                              bool needs_cache_slice) const {
    auto normed1 = modulate(ops::nn::layer_norm_mvn(x, eps_), shift_msa_->value(), scale_msa_->value());
    auto self_out =
        self_attn_.forward_dynamic_hw(normed1, cos, sin, pre_cache_k, pre_cache_v, f, h, w, kv_len, needs_cache_slice);

    auto h1 = x + gate_msa_->value() * self_out.hidden;
    auto normed3 = ops::nn::layer_norm_mvn(h1, norm3_weight_->value(), &norm3_bias_->value(), eps_);
    h1 = h1 + cross_attn_.forward(normed3);

    auto normed2 = modulate(ops::nn::layer_norm_mvn(h1, eps_), shift_mlp_->value(), scale_mlp_->value());
    auto ffn_h = linear_bias(normed2, *ffn0_weight_, *ffn0_bias_);
    ffn_h = ops::nn::gelu(ffn_h, /*approximate=*/true);
    ffn_h = linear_bias(ffn_h, *ffn2_weight_, *ffn2_bias_);
    h1 = h1 + gate_mlp_->value() * ffn_h;

    return Output{h1, self_out.cache_k, self_out.cache_v};
}

// Fully-dynamic counterpart of `forward`,
// wired into `create_flashvsr_dit_model` in place of `forward_dynamic_hw` -- identical apart from
// routing through `FlashvsrSelfAttention::forward_dynamic_fhw` (see that function's doc comment for
// the fixed-capacity ring-buffer contract); `norm1`/`norm3`/cross-attn are unchanged (last-axis only,
// already dynamic-shape-safe). The FFN is unchanged mathematically but is built on `ffn_token_splits_` token
// slices when `FlashvsrDitConfig::ffn_token_splits > 1`.
FlashvsrDiTBlock::Output FlashvsrDiTBlock::forward_dynamic_fhw(const Tensor& x,
                                                               const Tensor& cos,
                                                               const Tensor& sin,
                                                               const Tensor& pre_cache_k,
                                                               const Tensor& pre_cache_v,
                                                               const ov::Output<ov::Node>& f,
                                                               const ov::Output<ov::Node>& h,
                                                               const ov::Output<ov::Node>& w,
                                                               int64_t kv_len,
                                                               const ov::Output<ov::Node>& write_slot,
                                                               const ov::Output<ov::Node>& valid_slots,
                                                               FlashvsrAttentionMode mode,
                                                               FlashvsrBlockMaskBackend mask_backend,
                                                               FlashvsrCachePrecision cache_precision,
                                                               const Tensor* local_mask,
                                                               const Tensor* topk,
                                                               bool key_cache_by_channel) const {
    auto normed1 = modulate(ops::nn::layer_norm_mvn(x, eps_), shift_msa_->value(), scale_msa_->value());
    auto self_out = self_attn_.forward_dynamic_fhw(normed1,
                                                   cos,
                                                   sin,
                                                   pre_cache_k,
                                                   pre_cache_v,
                                                   f,
                                                   h,
                                                   w,
                                                   kv_len,
                                                   write_slot,
                                                   valid_slots,
                                                   mode,
                                                   mask_backend,
                                                   cache_precision,
                                                   local_mask,
                                                   topk,
                                                   key_cache_by_channel);

    auto h1 = x + gate_msa_->value() * self_out.hidden;
    auto normed3 = ops::nn::layer_norm_mvn(h1, norm3_weight_->value(), &norm3_bias_->value(), eps_);
    h1 = h1 + cross_attn_.forward(normed3);

    auto ffn_h = ffn_token_splits_ > 1 ? ffn_branch_token_split(h1) : ffn_branch(h1);
    h1 = h1 + gate_mlp_->value() * ffn_h;

    return Output{h1, self_out.cache_k, self_out.cache_v};
}

Tensor FlashvsrDiTBlock::ffn_branch(const Tensor& t) const {
    auto normed2 = modulate(ops::nn::layer_norm_mvn(t, eps_), shift_mlp_->value(), scale_mlp_->value());
    auto ffn_h = linear_bias(normed2, *ffn0_weight_, *ffn0_bias_);
    ffn_h = ops::nn::gelu(ffn_h, /*approximate=*/true);
    return linear_bias(ffn_h, *ffn2_weight_, *ffn2_bias_);
}

Tensor FlashvsrDiTBlock::ffn_branch_token_split(const Tensor& h1) const {
    // Every op in `ffn_branch` acts on one token row independently (a last-axis norm, two linears and an
    // element-wise GELU), so slicing the token axis (axis 1 of `[1, N, dim]`) is exact. For every legal shape
    // `N` is a multiple of `block_s` (128), and the exporter only allows splits {1, 2, 4, 8}, all of which divide
    // 128: `N / S` is therefore exact, the slices are equal-sized and never empty. The last slice still ends at
    // `N`, so an arbitrary programmatic `S` that does not divide `N` stays correct (the last slice takes the
    // remainder).
    auto* op_ctx = h1.context();
    ov::Output<ov::Node> n_tok = shape::dim(h1, 1);
    auto splits_c = ops::const_vec(op_ctx, std::vector<int64_t>{ffn_token_splits_});
    ov::Output<ov::Node> slice_tokens = std::make_shared<ov::op::v1::Divide>(n_tok, splits_c);

    // Token offset of the start of slice `i >= 1` (`i * slice_tokens`), without a redundant Multiply for i = 1.
    const auto slice_boundary = [&](int32_t i) -> ov::Output<ov::Node> {
        if (i == 1) {
            return slice_tokens;
        }
        auto idx_c = ops::const_vec(op_ctx, std::vector<int64_t>{i});
        return std::make_shared<ov::op::v1::Multiply>(slice_tokens, idx_c);
    };

    std::vector<Tensor> slices;
    slices.reserve(static_cast<size_t>(ffn_token_splits_));
    // Each slice ends where the next one starts, so every internal boundary is built exactly once.
    ov::Output<ov::Node> start = ops::const_vec(op_ctx, std::vector<int64_t>{0});
    for (int32_t i = 0; i < ffn_token_splits_; ++i) {
        const ov::Output<ov::Node> stop = (i + 1 < ffn_token_splits_) ? slice_boundary(i + 1) : n_tok;
        slices.push_back(ffn_branch(ops::slice(h1, start, stop, /*step=*/1, /*axis=*/1)));
        start = stop;
    }
    return ops::concat(slices, /*axis=*/1);
}

// ============================= FlashvsrHead =============================

FlashvsrHead::FlashvsrHead(BuilderContext& ctx, const std::string& name, const FlashvsrDitConfig& cfg, Module* parent)
    : Module(name, ctx, parent), eps_(cfg.eps) {
    head_weight_ = &register_parameter("head.weight");
    head_bias_ = &register_parameter("head.bias");
    shift_ = &register_parameter("shift");
    scale_ = &register_parameter("scale");
}

Tensor FlashvsrHead::forward(const Tensor& x) const {
    auto normed = modulate(ops::nn::layer_norm_mvn(x, eps_), shift_->value(), scale_->value());
    return linear_bias(normed, *head_weight_, *head_bias_);
}

// ============================= Denoiser + factory =============================

namespace {

class FlashvsrDenoiserModule : public Module {
public:
    FlashvsrDenoiserModule(BuilderContext& ctx, const FlashvsrDitConfig& cfg)
        : Module("", ctx), cfg_(cfg), head_(ctx, "head", cfg, this) {
        patch_embedding_weight_ = &register_parameter("patch_embedding.weight");
        patch_embedding_bias_ = &register_parameter("patch_embedding.bias");
        register_module("head", &head_);

        blocks_.reserve(static_cast<size_t>(cfg.num_layers));
        for (int32_t i = 0; i < cfg.num_layers; ++i) {
            blocks_.emplace_back(ctx, "blocks." + std::to_string(i), cfg, i, this);

            // The per-block constants (cache_k/cache_v, AdaLN modulation) live in different source
            // files under a flat `block<NN>.<name>` key, not this module tree's auto-derived
            // qualified path (`blocks.<i>.cross_attn.cache_k`, `blocks.<i>.shift_msa`, ...) --
            // `load_model` only invokes a parameter's custom `set_weight_loader` once it has found
            // the parameter by qualified name via `packed_mapping`, so a rename rule per constant is
            // required here even though the constants' own `set_weight_loader` (installed in
            // `FlashvsrCrossAttention`/`FlashvsrDiTBlock`'s constructors) ignores the matched
            // `weight_name` and re-derives the real flat key itself.
            const std::string prefix = "blocks." + std::to_string(i) + ".";
            const std::string flat = block_key_prefix(i);
            packed_mapping().rules.push_back({flat + "cache_k", prefix + "cross_attn.cache_k", 0});
            packed_mapping().rules.push_back({flat + "cache_v", prefix + "cross_attn.cache_v", 0});
            packed_mapping().rules.push_back({flat + "shift_msa", prefix + "shift_msa", 0});
            packed_mapping().rules.push_back({flat + "scale_msa", prefix + "scale_msa", 0});
            packed_mapping().rules.push_back({flat + "gate_msa", prefix + "gate_msa", 0});
            packed_mapping().rules.push_back({flat + "shift_mlp", prefix + "shift_mlp", 0});
            packed_mapping().rules.push_back({flat + "scale_mlp", prefix + "scale_mlp", 0});
            packed_mapping().rules.push_back({flat + "gate_mlp", prefix + "gate_mlp", 0});
        }
    }

    const FlashvsrDitConfig& cfg() const { return cfg_; }
    const WeightParameter& patch_embedding_weight() const { return *patch_embedding_weight_; }
    const WeightParameter& patch_embedding_bias() const { return *patch_embedding_bias_; }
    std::vector<FlashvsrDiTBlock>& blocks() { return blocks_; }
    const FlashvsrHead& head() const { return head_; }

private:
    FlashvsrDitConfig cfg_;
    WeightParameter* patch_embedding_weight_ = nullptr;
    WeightParameter* patch_embedding_bias_ = nullptr;
    std::vector<FlashvsrDiTBlock> blocks_;
    FlashvsrHead head_;
};

}  // namespace

std::shared_ptr<ov::Model> create_flashvsr_dit_model(const FlashvsrConfig& cfg_in,
                                                     ov::pipeline::modeling::weights::WeightSource& source,
                                                     ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
                                                     const FlashvsrDitHParams& hparams,
                                                     int64_t video_height,
                                                     int64_t video_width) {
    auto cfg = cfg_in;
    cfg.dit.validate();
    OPENVINO_ASSERT(video_height % 16 == 0 && video_width % 16 == 0,
                    "create_flashvsr_dit_model: video_height/video_width must be multiples of 16");
    // Step-4: the compiled graph no longer bakes in ANY resolution- or chunk-index-dependent value.
    // `video_height`/`video_width` are kept only for the legal-shape validation above and for
    // `resolve_flashvsr_dit_hparams` (which now returns the resolution-FREE `kv_len`/`local_range`
    // only); the RoPE `temporal_offset` is a runtime `Parameter` (`FlashvsrDitIO::kRopeTemporalOffset`).
    // `f` is ALSO now runtime (`x`'s
    // temporal axis is `Dimension::dynamic()` below), so this ONE compiled graph serves every legal
    // resolution, every `cur_process_idx`, AND both the first-chunk/steady-state frame counts of an
    // N-chunk run. `topk`/local-attention-mask Parameters are gone entirely now that
    // `FlashvsrSelfAttention::forward_dynamic_fhw` uses dense (`compatibility_mode`) attention -- see
    // that function's doc comment.
    (void)video_height;
    (void)video_width;

    // Branch-identification log (export time -- this function is the single choke point for both
    // the offline IR export tool and every in-memory graph build, so one log line here covers both):
    // which cache precision/quant-mode combination this compiled graph is being built with, so a
    // stale/mismatched exported IR can be told apart from a correctly-rebuilt one just by reading the
    // export log, without having to introspect the resulting Parameter shapes by hand.
    PIPELINE_INFO("create_flashvsr_dit_model: cache_precision=%s key_cache_quant_mode=%s value_cache_quant_mode=%s",
                  hparams.cache_precision == FlashvsrCachePrecision::Int8 ? "int8" : "fp16",
                  hparams.cache_precision != FlashvsrCachePrecision::Int8             ? "n/a(fp16)"
                  : hparams.key_cache_quant_mode == FlashvsrCacheQuantMode::ByChannel ? "by_channel"
                                                                                      : "by_token",
                  hparams.cache_precision != FlashvsrCachePrecision::Int8               ? "n/a(fp16)"
                  : hparams.value_cache_quant_mode == FlashvsrCacheQuantMode::ByChannel ? "by_channel"
                                                                                        : "by_token");

    BuilderContext ctx;
    FlashvsrDenoiserModule root(ctx, cfg.dit);

    // This root is anonymous (`Module("", ctx)`, mirroring `MiniCPMTTSDiTModule`), so most children's
    // full paths (`blocks.0.self_attn.q.weight`, `patch_embedding.weight`, `head.head.weight`, ...)
    // already match `dit.f32.safetensors`'s real key names verbatim -- no rule needed for those. The
    // per-block constants (cache_k/cache_v, AdaLN modulation) DO need a rule, already pushed onto
    // `root`'s `packed_mapping()` by `FlashvsrDenoiserModule`'s constructor (see its doc comment).
    ov::pipeline::modeling::weights::LoadOptions options;
    options.allow_unmatched = true;
    options.allow_missing = false;
    options.report_unmatched = false;
    ov::pipeline::modeling::weights::load_model(root, source, finalizer, options);

    const int64_t dim = cfg.dit.dim;
    const int64_t patch_h = cfg.dit.patch_size[1];
    const int64_t patch_w = cfg.dit.patch_size[2];
    const int64_t out_dim = cfg.dit.out_dim;

    // `x`'s F axis joins its already-dynamic
    // (D3) H/W axes as genuine `Dimension::dynamic()` -- so ONE compiled `dit` graph can serve both
    // the first-chunk (`f=6`) and steady-state (`f=2`) frame counts, in addition to any video
    // resolution whose token grid (`H/16`,`W/16`) divides evenly by this family's window shape (D1's
    // legal-shape contract).
    auto x_raw = ctx.parameter(
        FlashvsrDitIO::kX,
        ov::element::f32,
        ov::PartialShape{
            1, cfg.dit.in_dim, ov::Dimension::dynamic(), ov::Dimension::dynamic(), ov::Dimension::dynamic()});

    // patchify: Conv3d(stride=patch_size) -> rearrange 'b c f h w -> b (f h w) c'.
    auto patched = ops::nn::conv3d(x_raw,
                                   root.patch_embedding_weight().value(),
                                   root.patch_embedding_bias().value(),
                                   /*strides=*/{cfg.dit.patch_size[0], patch_h, patch_w},
                                   /*pads_begin=*/{0, 0, 0},
                                   /*pads_end=*/{0, 0, 0});
    // Runtime token-grid `f`,`h`,`w` (`Output<Node>`), read directly off `patched`'s own shape
    // (`[B(0),C(1),F(2),H(3),W(4)]`, pre-permute) rather than re-deriving them from `x_raw`'s pixel
    // dims divided by `patch_h`/`patch_w` -- one fewer `Divide` op, and exactly what
    // `forward_dynamic_fhw`'s callers need.
    auto f_dyn = shape::dim(patched, 2);
    auto h_dyn = shape::dim(patched, 3);
    auto w_dyn = shape::dim(patched, 4);
    auto x = patched.permute({0, 2, 3, 4, 1}).reshape({1, -1, dim});  // single unknown axis: f*h*w.

    // 3-axis RoPE table: `build_flashvsr_rope_cos_sin_dynamic_fhw` (`f` ALSO runtime now, not just
    // `h`/`w`). `temporal_offset` is the D0-corrected general N-chunk formula
    // (`rope_temporal_offset`, `modeling_flashvsr_rope.hpp`): 0 for the first chunk, `4 +
    // cur_process_idx*2` for every steady-state chunk -- fed as a runtime `Parameter`
    // (`kRopeTemporalOffset`) by the caller per chunk, same as before.
    // Per-axis band widths, mirroring `precompute_freqs_cis_3d(head_dim)` (`$DATA/torch_ref/
    // wan_video_dit.py`): `dim3 = head_dim/3`; f gets the remainder (`head_dim - 2*dim3`), h/w get
    // `dim3` each; each axis's *complex* count (== this table's cos/sin column count) is that
    // piece halved. Must be static (not `-1`) so `build_flashvsr_rope_cos_sin`'s
    // `get_partial_shape()[1].get_length()` can read it at graph-build time.
    const int64_t head_dim = cfg.dit.head_dim();
    const int64_t dim3 = head_dim / 3;
    const int64_t f_band = (head_dim - 2 * dim3) / 2;
    const int64_t h_band = dim3 / 2;
    const int64_t w_band = dim3 / 2;
    auto f_cos = ctx.parameter("rope_f_cos", ov::element::f32, ov::PartialShape{-1, f_band});
    auto f_sin = ctx.parameter("rope_f_sin", ov::element::f32, ov::PartialShape{-1, f_band});
    auto h_cos = ctx.parameter("rope_h_cos", ov::element::f32, ov::PartialShape{-1, h_band});
    auto h_sin = ctx.parameter("rope_h_sin", ov::element::f32, ov::PartialShape{-1, h_band});
    auto w_cos = ctx.parameter("rope_w_cos", ov::element::f32, ov::PartialShape{-1, w_band});
    auto w_sin = ctx.parameter("rope_w_sin", ov::element::f32, ov::PartialShape{-1, w_band});
    // Step-4: the f-axis RoPE slice offset is a runtime `[1]` i64 input, so ONE `dit` graph serves
    // every streaming chunk (`rope_temporal_offset(cur_process_idx)` = 0, 6, 8, 10, ...).
    auto rope_offset = ctx.parameter(FlashvsrDitIO::kRopeTemporalOffset, ov::element::i64, ov::PartialShape{1});
    auto [cos, sin] = build_flashvsr_rope_cos_sin_dynamic_fhw(
        f_cos, f_sin, h_cos, h_sin, w_cos, w_sin, f_dyn, h_dyn, w_dyn, rope_offset.output());

    // `LQ_latents`: only block 0 gets an additive input (`lq_proj_in.layer_num == 1`, see
    // `modeling_flashvsr_lq_proj_in.hpp`'s doc comment -- NOT every block, despite 30 blocks
    // existing). Shape `[1, f*h*w, dim]`, matching `x` exactly (`WanModel.forward`'s `x +=
    // LQ_latents[block_id]` is a plain elementwise add, no broadcast) -- NOT `lq_proj_in`'s own
    // per-call `linear_out_0` shape (`[1, h*w, dim]`, one temporal frame at a time, confirmed via
    // `$DATA/golden/tiny/01_lq_proj_in/step000/call01..call06`): assembling `f` per-frame calls into
    // this one `[1, f*h*w, dim]` tensor is the pipeline-assembly caller's responsibility.
    // The token axis is `Dimension::dynamic()`, matching `x`'s own now-dynamic token count.
    auto lq_latent0 =
        ctx.parameter(FlashvsrDitIO::kLqLatent0, ov::element::f32, ov::PartialShape{1, ov::Dimension::dynamic(), dim});

    // Block-sparse-attention support (see `FlashvsrAttentionMode`'s doc comment): these two
    // Parameters exist ONLY when `hparams.attention_mode == BlockSparse` -- a `Dense`-mode compiled
    // graph has neither (see `FlashvsrDitIO::kLocalMask`/`kTopk`'s doc comment).
    std::optional<Tensor> local_mask;
    std::optional<Tensor> topk;
    if (hparams.attention_mode == FlashvsrAttentionMode::BlockSparse) {
        // `kLocalMask`'s contract depends on `hparams.block_mask_backend` (see
        // `FlashvsrBlockMaskBackend`'s doc comment): `CmKernel` (default) takes the untiled `[HW,HW]`
        // u8 boolean mask `ov::op::internal::DraftBlockMask` tiles internally; `HostF32` takes the
        // legacy tiled `[1,1,n_q_blocks,n_kv_blocks]` f32 additive-bias mask
        // `build_flashvsr_block_attention_mask_dynamic_kv` expects.
        if (hparams.block_mask_backend == FlashvsrBlockMaskBackend::CmKernel) {
            local_mask = ctx.parameter(FlashvsrDitIO::kLocalMask,
                                       ov::element::u8,
                                       ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic()});
        } else {
            local_mask = ctx.parameter(FlashvsrDitIO::kLocalMask,
                                       ov::element::f32,
                                       ov::PartialShape{1, 1, ov::Dimension::dynamic(), ov::Dimension::dynamic()});
        }
        topk = ctx.parameter(FlashvsrDitIO::kTopk, ov::element::i64, ov::PartialShape{1});
    }

    // The per-layer windowed KV cache is a
    // FIXED-CAPACITY ring buffer -- `num_slots = kv_len` ring slots (dual-source read means no spare
    // slot is needed for this chunk's own write-then-read-back -- see `FlashvsrSelfAttention::
    // forward_dynamic_fhw`'s doc comment), each holding `one_len` windows of `block_s` tokens -- but
    // declared here as a plain `ov::op::v0::Parameter` per layer in `BlockSparseAttention`'s OWN
    // native `[B=1, Lk_cache, Hkv, E]` layout (`Lk_cache = num_slots*one_len*block_s`, `Hkv=num_heads`,
    // `E=head_dim`), NOT `[num_slots, one_len, block_s, dim]` (an earlier revision of this design) --
    // see `FlashvsrSelfAttention::forward_dynamic_fhw`'s doc comment on `pre_cache_k`/`pre_cache_v`
    // for why: this Parameter must connect to `BlockSparseAttention`'s `key_cache`/`value_cache` with NO
    // reshape node in between, so it is declared directly in the shape that op wants, not in a shape
    // some other consumer (`DraftBlockMask`'s windowed read) happens to prefer -- `DraftBlockMask` is
    // read-only, so it reshapes FROM this Parameter instead (see `flat_cache_k`/`flat_cache_v` in
    // `forward_dynamic_fhw`). (id == `FlashvsrDitIO::kCacheKPrefix/kCacheVPrefix + i`), declared f16
    // directly (see that function's doc comment on `pre_cache_k`/`pre_cache_v` for why f16 and not
    // f32), NOT `ov::op::v6::ReadValue`/`Assign` Variable state. Host-side zero-init (what used to be
    // this function's own `zero_buffer` broadcast-to-zero subgraph) moves to
    // `FlashvsrRingCacheManager` (flashvsr_ring_cache_manager.{hpp,cpp}): one small one-shot model, run
    // once per fresh `InferRequest`, that fills every layer's RemoteTensor with zeros before the first
    // real chunk -- "chunk 0" is simply "this InferRequest's cache RemoteTensors were just zero-inited,"
    // the same semantic the old ReadValue's empty-Variable fallback gave for free.
    //
    // Cross-chunk persistence is a GPU-side side effect fused directly into each layer's
    // `BlockSparseAttention` op (`write_to_cache=true`, see `FlashvsrSelfAttention::
    // forward_dynamic_fhw`): that op scatters this chunk's new K/V into `pre_k`/`pre_v`'s own physical
    // buffer as one more internal kernel stage of its own execution, dispatched strictly after the
    // attention-compute stage, exactly as `ov::op::internal::PagedAttention` mutates its own
    // `key_cache`/`value_cache` inputs. No separate write node exists any more (the earlier
    // `RingCacheWrite` op this replaces needed one, and an explicit `.carry_out` `Result` per layer to
    // keep intel_gpu's DCE from deleting it) -- `pre_k`/`pre_v` are simply real inputs to a real,
    // already-non-orphaned op (this layer's own attention), so `FlashvsrRingCacheManager` only needs
    // to bind ONE port per cache tensor (the Parameter input itself), the same as before Step 2a. This
    // shape is the SAME on every chunk including chunk 0 -- it never grows. `Lk_cache` (the second
    // axis) stays `Dimension::dynamic()`: it's a runtime value derived from `h_dyn`/`w_dyn` (via
    // `one_len`), fixed for the whole streaming run but not known at graph-build time (the host
    // computes its concrete value via `flashvsr_block_grid()` when sizing the RemoteTensors).
    const int64_t block_s = kFlashvsrBlockS;

    // Per-chunk ring-buffer bookkeeping (see `flashvsr_ring_buffer_write_slot`/
    // `flashvsr_ring_buffer_valid_slots` in the header): fed by the caller exactly like
    // `rope_offset` above, shared by every layer's fused write-back/read-narrowing.
    auto write_slot = ctx.parameter(FlashvsrDitIO::kCacheWriteSlot, ov::element::i64, ov::PartialShape{1});
    auto valid_slots = ctx.parameter(FlashvsrDitIO::kCacheValidSlots, ov::element::i64, ov::PartialShape{1});

    ov::OutputVector outputs;
    for (int32_t i = 0; i < cfg.dit.num_layers; ++i) {
        if (i == 0) {
            x = x + lq_latent0;
        }

        const std::string ck_name = FlashvsrDitIO::kCacheKPrefix + std::to_string(i);
        const std::string cv_name = FlashvsrDitIO::kCacheVPrefix + std::to_string(i);
        // `cache_precision == Int8`: `head_dim` widened and declared `u8` instead of `f16` -- see
        // `FlashvsrSelfAttention::forward_dynamic_fhw`'s doc comment on `pre_cache_k`/`pre_cache_v`
        // for the full rationale. The value cache is always BY_TOKEN; the key cache follows
        // `hparams.key_cache_quant_mode`. The packed-metadata width itself (how many elements
        // BY_TOKEN/BY_CHANNEL append, and to which axis) is a GPU-kernel packing detail this
        // modeling code deliberately does NOT know -- `get_packed_cache_last_dim()` is the single
        // source of truth for it (shared with `BlockSparseAttention::validate_and_infer_types()`'s
        // own inverse computation), so K and V can have DIFFERENT physical last dims when the key
        // cache is BY_CHANNEL without this code needing to reason about why.
        const bool int8_cache = hparams.cache_precision == FlashvsrCachePrecision::Int8;
        const bool key_by_channel = int8_cache && hparams.key_cache_quant_mode == FlashvsrCacheQuantMode::ByChannel;
        OPENVINO_ASSERT(!key_by_channel || head_dim % 4 == 0,
                        "flashvsr: BY_CHANNEL int8 key cache requires head_dim to be a multiple of 4, got ",
                        head_dim);
        const int64_t cache_head_dim_k =
            ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(head_dim,
                                                                                                  int8_cache,
                                                                                                  key_by_channel);
        const int64_t cache_head_dim_v =
            ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite::get_packed_cache_last_dim(head_dim,
                                                                                                  int8_cache,
                                                                                                  false);
        const ov::element::Type cache_elem_type = int8_cache ? ov::element::u8 : ov::element::f16;
        Tensor pre_k =
            ctx.parameter(ck_name, cache_elem_type, ov::PartialShape{1, -1, cfg.dit.num_heads, cache_head_dim_k});
        Tensor pre_v =
            ctx.parameter(cv_name, cache_elem_type, ov::PartialShape{1, -1, cfg.dit.num_heads, cache_head_dim_v});

        auto out = root.blocks()[static_cast<size_t>(i)].forward_dynamic_fhw(x,
                                                                             cos,
                                                                             sin,
                                                                             pre_k,
                                                                             pre_v,
                                                                             f_dyn,
                                                                             h_dyn,
                                                                             w_dyn,
                                                                             hparams.kv_len,
                                                                             write_slot.output(),
                                                                             valid_slots.output(),
                                                                             hparams.attention_mode,
                                                                             hparams.block_mask_backend,
                                                                             hparams.cache_precision,
                                                                             local_mask ? &*local_mask : nullptr,
                                                                             topk ? &*topk : nullptr,
                                                                             hparams.key_cache_quant_mode ==
                                                                                 FlashvsrCacheQuantMode::ByChannel);
        // `out.cache_k`/`out.cache_v` are vestigial (see `FlashvsrSelfAttention::forward_dynamic_fhw`'s
        // doc comment) -- the ring-buffer write-back is now a GPU-side side effect fused into each
        // layer's `BlockSparseAttention` op itself (`write_to_cache=true`, targeting `pre_k`/`pre_v`
        // directly), not a separate graph node, so no `.carry_out` `Result` is needed here any more:
        // `pre_k`/`pre_v` are already real inputs to a real, non-orphaned op (this layer's attention),
        // which is all intel_gpu's DCE requires to keep them (and the write-back) alive.
        x = out.hidden;
    }

    auto head_out = root.head().forward(x);  // [1, f*h*w, out_dim*patch_h*patch_w]

    // unpatchify: 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)', x=patch_size[0]=1, y=patch_h, z=patch_w.
    // Both reshapes below have TWO-OR-THREE simultaneously-unknown target axes (`f_dyn`,`h_dyn`,
    // `w_dyn` in the first; the derived `f`,`h*patch_h`,`w*patch_w` dims in the second), so both need
    // `shape::make` rather than a single `-1` special value (mechanical, not structural -- same op
    // count/order as the h/w-only-dynamic path, `f` now ALSO an `Output<Node>` rather than a
    // `const_vec` literal).
    auto* op_ctx = head_out.context();
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto patch_h_c = ops::const_vec(op_ctx, std::vector<int64_t>{patch_h});
    auto patch_w_c = ops::const_vec(op_ctx, std::vector<int64_t>{patch_w});
    auto out_dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{out_dim});
    auto reshaped = head_out.reshape(shape::make({one_c, f_dyn, h_dyn, w_dyn, one_c, patch_h_c, patch_w_c, out_dim_c}));
    auto permuted = reshaped.permute({0, 7, 1, 4, 2, 5, 3, 6});  // [1,out_dim,f,1,h,patch_h,w,patch_w]
    ov::Output<ov::Node> pixel_h = std::make_shared<ov::op::v1::Multiply>(h_dyn, patch_h_c);
    ov::Output<ov::Node> pixel_w = std::make_shared<ov::op::v1::Multiply>(w_dyn, patch_w_c);
    auto noise_pred = permuted.reshape(shape::make({one_c, out_dim_c, f_dyn, pixel_h, pixel_w}));

    auto out_result = std::make_shared<ov::op::v0::Result>(noise_pred.output());
    set_name(out_result, FlashvsrDitIO::kOut);
    outputs.insert(outputs.begin(), out_result->output(0));

    // No `Sink`s any more (`register_sink()` is never called in this function), and -- unlike the
    // Step 2a revision of this design -- no `.carry_out` `Result`s either: `outputs` holds only the
    // model's real output (`noise_pred`). Per-layer cache persistence is carried entirely by each
    // layer's `BlockSparseAttention` op's own fused write-back side effect (see the per-layer loop's
    // doc comment above and `FlashvsrSelfAttention::forward_dynamic_fhw`'s own doc comment) -- there is
    // no separate write node that could be dead-code-eliminated any more.
    return ctx.build_model(outputs);
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
