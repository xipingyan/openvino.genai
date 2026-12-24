// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>
#include <openvino/openvino.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// The flashvsr `dit` role's critical-path novel component:
// reproduces `generate_draft_block_mask`'s runtime top-k + static local-window
// mask composition used by FlashVSR's block-sparse attention, as an ordinary OpenVINO subgraph feeding
// `ops::llm::sdpa`'s `mask` argument (after block->token expansion, done by the caller -- this function
// only builds the per-block boolean mask).
//
// Inputs:
//   - `pooled_scores` [B, nheads, n_q_blocks, n_kv_blocks] (f32): mean-pooled-per-window q/k dot-product
//     scores (post `(2,8,8)` window mean-pool, pre any masking).
//   - `local_mask`    [1 or B, 1 or nheads, n_q_blocks, n_kv_blocks] (f32): the static
//     `build_local_block_mask_shifted_vec_normal_slide` output, precomputed as an IR Constant at
//     conversion time (identical for both `tiny`/`prod` profiles' fixed grid, per architecture-report §3) --
//     0 where the block is within `local_range`, a large negative value (effectively -inf) elsewhere.
//   - `topk`: the reference's raw `topk` argument, BEFORE its `min(n-1, ...)` clamp -- i.e.
//     `int(window_size^2 * topk_ratio) - 1` with `window_size = base_h*base_w` and
//     `topk_ratio = sparse_ratio*768*1280/(H*W)` (`flashvsr_tiny.py::model_fn_wan_video`). This is
//     resolution-dependent (119 at 128x128, 4319 at 768x768), so the dynamic variant below takes it
//     as a runtime input rather than a build-time constant.
//   - `seqlen`: `f / win[0]` == `f / 2` (3 for the `f=6` first-chunk graph, 1 for `f=2` steady
//     state). Needed because the reference's top-k is taken over the JOINTLY flattened
//     `(n_q_blocks/seqlen, n_kv_blocks)` axis pair, not per-q-block-row.
//
// Op sequence (bit-exact contract):
//   scores     = pooled_scores + local_mask
//   attn       = softmax(scores, axis=-1)                     // softmax FIRST, then top-k
//   flat       = reshape(attn, [nheads*seqlen, (n_q/seqlen)*n_kv])
//   apply_topk = min(flat.shape[-1] - 1, topk)
//   threshold  = TopK(flat, k=apply_topk+1, MAX, SORT_VALUES).values[..., apply_topk:apply_topk+1]
//   mask       = flat > threshold                             // strict `>`, matching Python's `>`
//
// Returns `base_blockmask` [1, nheads, n_q_blocks, n_kv_blocks] (boolean).
OV_PIPELINE_MODELING_API Tensor build_flashvsr_block_attention_mask(const Tensor& pooled_scores,
                                                                    const Tensor& local_mask,
                                                                    int64_t seqlen,
                                                                    int64_t topk);

// Dynamic-block-count counterpart of `build_flashvsr_block_attention_mask`, needed once
// `n_q_blocks`/`n_kv_blocks` become runtime values under dynamic H/W instead of graph-build-time
// constants (the static function hard-asserts they are static, since its `apply_topk = min(n-1,
// topk)` clamp and un-flatten shape are resolved host-side at trace time). This variant computes
// the SAME clamp with a runtime `ShapeOf`/`Minimum` pair and feeds `TopK`'s `k` input that runtime
// scalar (`ov::op::v11::TopK` accepts a non-`Constant` `k`); `topk` is likewise a runtime `[1]` i64
// `Output<Node>` because it is resolution-dependent. `nheads` is passed explicitly rather than read
// off `pooled_scores`' shape: under dynamic H/W that axis can itself be dynamic (the caller builds
// `pooled_scores` through `shape::make`-driven reshapes), while the value is always a static config
// constant the caller already holds.
//
// `seqlen` is ALSO a runtime `Output<Node>` (not `int64_t`): under `forward_dynamic_fhw`'s fully
// dynamic `f` (one compiled `dit` graph serving both the `f=6` first-chunk and `f=2` steady-state
// shapes), `seqlen = f / win[0]` is only known at inference time, not at graph-build time. The one
// line that depends on it (`rows = nheads * seqlen`, i.e. the row-count of the jointly-flattened
// top-k axis -- see `build_flashvsr_block_attention_mask`'s doc comment for why the top-k must run
// per `(head, temporal-block)` row) becomes a runtime `Multiply`, mechanically identical to how
// `n_q_blocks`/`n_kv_blocks` are already handled dynamically below.
OV_PIPELINE_MODELING_API Tensor build_flashvsr_block_attention_mask_dynamic_kv(const Tensor& pooled_scores,
                                                                               const Tensor& local_mask,
                                                                               int64_t nheads,
                                                                               const ov::Output<ov::Node>& seqlen,
                                                                               const ov::Output<ov::Node>& topk);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
