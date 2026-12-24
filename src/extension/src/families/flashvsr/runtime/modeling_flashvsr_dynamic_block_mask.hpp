// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>
#include <openvino/openvino.hpp>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// The flashvsr `dit` role's local-attention block mask
// (`build_local_block_mask_shifted_vec_normal_slide` + its `[n_q_blocks, n_kv_blocks]` tiling,
// `$DATA/torch_ref/wan_video_dit.py`), factored out of `modeling_flashvsr_dit.cpp` so the SAME
// host algorithm can be called both at graph-build time (to size/fill an `ops::constant` when the
// caller wants a fixed-resolution regression graph) and at INFERENCE time (to fill the values of a
// dynamic-shape `Parameter` -- see the design-decision note below).
//
// DESIGN DECISION (D3, §3b -- "pick one and justify"): design (b), a host-computed `Parameter`,
// not (a) in-graph derivation. Rationale: `dit`'s `Parameter` shapes (`x`, `lq_latents.0`,
// `cache_k.*`/`cache_v.*`) are becoming genuinely `Dimension::dynamic()` on the H/W-derived axes so
// ONE compiled `dit_stream`/`dit_first` graph can serve more than one video resolution without a
// recompile per resolution (mirroring D2's `lq_proj_in`/`tc_decoder` motivation -- `flashvsr_
// pipeline.cpp` builds each of these graphs exactly ONCE per pipeline instance and reuses it across
// every streaming chunk of that resolution). Once H/W are dynamic, `n_q_blocks`/`n_kv_blocks`
// (this mask's shape) are RUNTIME values -- an `ops::constant` cannot have a dynamic shape, so
// in-graph-only derivation (design (a)) would require reimplementing the double `meshgrid`+
// range-compare algorithm with dynamic `Range`/`Gather`/broadcast-compare ops purely to reproduce a
// small, cheap, purely-integer host computation -- correctness risk (a second, harder-to-verify
// reimplementation of the same algorithm) for no runtime-cost benefit (the mask is O(n_q*n_kv)
// floats, negligible next to `dit`'s matmuls). Design (b) reuses this EXACT SAME function for both
// paths, so there is only ever one implementation of the algorithm to keep bit-exact.
struct FlashvsrLocalBlockMaskShape {
    int64_t base_h;       // `h/8` -- the local-window grid height (`win_h=win_w=8` fixed by config).
    int64_t base_w;       // `w/8`.
    int64_t local_range;  // odd window extent (config `window_attention.local_range`, e.g. 11).
    int64_t n_q_blocks;   // this chunk's query block count (`(f/wf)*base_h*base_w`).
    int64_t n_kv_blocks;  // `n_q_blocks` (first chunk) or `n_q_blocks + kv_len` (steady state).
};

// Pure host computation of `build_local_block_mask_shifted_vec_normal_slide(base_h, base_w,
// local_range, local_range, include_self=True)`, tiled to `[n_q_blocks, n_kv_blocks]` exactly as
// `generate_draft_block_mask`'s `repeat`/`rearrange` does (both `n_q_blocks`/`n_kv_blocks` must be
// exact multiples of `base_h*base_w`; every `local_range`-window position is computed once for the
// `base_h*base_w`-sized grid and then broadcast across the temporal/cache-depth tiling). Returns a
// flat row-major `[n_q_blocks * n_kv_blocks]` buffer: `0.0f` where kept, `-1.0e9f` where masked
// (matches `local_attn_mask.masked_fill(..., -inf)`'s polarity feeding the same `+` ahead of the
// TopK threshold -- see `modeling_flashvsr_dit.cpp`'s `build_local_mask_constant`'s prior doc
// comment for why `-1e9` vs literal `-inf` is equivalent here).
OV_PIPELINE_MODELING_API std::vector<float> compute_flashvsr_local_block_mask(const FlashvsrLocalBlockMaskShape& shape);

// Shared core of `compute_flashvsr_local_block_mask` above: the untiled `[HW,HW]` (`HW =
// base_h*base_w`) boolean local-window admissibility (`1` kept, `0` masked), before it gets tiled
// across the temporal/cache-depth axes and cast to the `0.0f`/`-1e9f` additive-bias polarity that
// function returns. Exposed separately for `ov::op::internal::DraftBlockMask` (see `thirdparty/
// openvino`'s `src/core/dev_api/openvino/op/draft_block_mask.hpp`), whose `local_mask` input is
// this exact untiled `[HW,HW]` boolean tensor -- the op itself does the `qi % HW`/`kj % HW` tiling
// internally, so no `n_q_blocks`/`n_kv_blocks`-sized tensor is needed at all for that op.
OV_PIPELINE_MODELING_API std::vector<uint8_t> compute_flashvsr_local_block_mask_base(int64_t base_h,
                                                                                     int64_t base_w,
                                                                                     int64_t local_range);

// Graph-build-time helper: wraps `compute_flashvsr_local_block_mask`'s output as an IR `ops::
// constant` of shape `[1,1,n_q_blocks,n_kv_blocks]`. Only valid when `n_q_blocks`/`n_kv_blocks` are
// already known at graph-build time (i.e. NOT used when `dit`'s H/W Parameters are
// `Dimension::dynamic()` -- see `make_flashvsr_local_block_mask_tensor` for that case).
OV_PIPELINE_MODELING_API Tensor make_flashvsr_local_block_mask_constant(OpContext* op_ctx,
                                                                        const FlashvsrLocalBlockMaskShape& shape);

// Inference-time helper: fills a real `ov::Tensor` of shape `[1,1,n_q_blocks,n_kv_blocks]` with
// `compute_flashvsr_local_block_mask`'s values, for a caller (streaming runtime / sample / test) to
// feed into `dit`'s `FlashvsrDitIO::kLocalMask` Parameter via `set_input_tensor` once H/W (hence
// `n_q_blocks`/`n_kv_blocks`) are only known at actual inference time, not at graph-build time.
OV_PIPELINE_MODELING_API ov::Tensor make_flashvsr_local_block_mask_tensor(const FlashvsrLocalBlockMaskShape& shape);

// `DraftBlockMask`-flavored counterpart of `make_flashvsr_local_block_mask_tensor` above: fills a
// real `ov::Tensor` of shape `[HW,HW]` (`HW = base_h*base_w`), `element::u8` (`1`/`0`, matching the
// GPU CM kernel's accepted `local_mask` dtypes -- see `DraftBlockMaskImplementationManager::
// validate_impl`), from `compute_flashvsr_local_block_mask_base`. Unlike
// `make_flashvsr_local_block_mask_tensor`, this tensor's shape depends only on `base_h`/`base_w`
// (hence video resolution), NOT on the current chunk's `f`/`kv_len` -- it is identical across every
// chunk of a streaming run at a fixed resolution.
OV_PIPELINE_MODELING_API ov::Tensor make_flashvsr_local_block_mask_base_tensor(int64_t base_h,
                                                                               int64_t base_w,
                                                                               int64_t local_range);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
