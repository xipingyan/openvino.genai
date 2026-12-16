// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "families/flashvsr/runtime/modeling_flashvsr_rope.hpp"
#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>
#include <utility>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// The `dit` role's 3-axis RoPE table builder:
// builds the real cos/sin table WanModel's `precompute_freqs_cis_3d` + per-block `rope_apply`
// produce (there ported from float64-complex arithmetic to real cos/sin),
// as ordinary constant-slicing + broadcast + concat ops feeding `ops::llm::apply_rope`.
//
// `f_cos_table`/`f_sin_table`/`h_cos_table`/`h_sin_table`/`w_cos_table`/`w_sin_table` are the per-axis
// band tables loaded verbatim (as IR Constants, via the ordinary WeightSource plumbing) from
// `weights/rope_freqs.f32.safetensors`'s `f_cos`/`f_sin`/`h_cos`/`h_sin`/`w_cos`/`w_sin` tensors, each
// shape `[max_positions, band_dim]` (band dims sum to `head_dim/2`, e.g. 22+21+21=64 for this model).
//
// `temporal_offset` is the per-streaming-chunk temporal shift into `f_cos_table`/`f_sin_table`.
//
// Returns (cos, sin), each shape `[f*h*w, band_dim_f + band_dim_h + band_dim_w]` -- feed directly as the
// `cos`/`sin` arguments to `ops::llm::apply_rope`.
OV_PIPELINE_MODELING_API std::pair<Tensor, Tensor> build_flashvsr_rope_cos_sin(const Tensor& f_cos_table,
                                                                               const Tensor& f_sin_table,
                                                                               const Tensor& h_cos_table,
                                                                               const Tensor& h_sin_table,
                                                                               const Tensor& w_cos_table,
                                                                               const Tensor& w_sin_table,
                                                                               int64_t f,
                                                                               int64_t h,
                                                                               int64_t w,
                                                                               int64_t temporal_offset);

// Dynamic-`h`/`w` overload of the above, for the
// `dit` role's H/W-dynamic Parameters (`Dimension::dynamic()`). `f` (and hence `temporal_offset`'s
// `f`-axis slice `count`) stays a compile-time `int64_t`, keeping `f` as
// two static graph variants (6/2) -- only the h/w-axis band slice `count`s (and hence the
// broadcast/reshape target shapes) become runtime `Output<Node>` values, derived by the caller via
// `shape::dim`-style expressions on `dit`'s actual `h`/`w` Parameters (e.g. `ShapeOf(x_raw)`-derived,
// NOT re-read from the band tables themselves). The h/w-axis slice `offset` is always literal `0`
// (only the `f`-axis ever has a nonzero `temporal_offset`), so this is a dynamic-STOP slice
// (`start=0` const, `stop=count`), never a dynamic-start slice.
OV_PIPELINE_MODELING_API std::pair<Tensor, Tensor> build_flashvsr_rope_cos_sin_dynamic_hw(const Tensor& f_cos_table,
                                                                                          const Tensor& f_sin_table,
                                                                                          const Tensor& h_cos_table,
                                                                                          const Tensor& h_sin_table,
                                                                                          const Tensor& w_cos_table,
                                                                                          const Tensor& w_sin_table,
                                                                                          int64_t f,
                                                                                          const ov::Output<ov::Node>& h,
                                                                                          const ov::Output<ov::Node>& w,
                                                                                          int64_t temporal_offset);

// Step-4 (N-chunk single-graph): runtime-`temporal_offset` overload of the above. The f-axis band
// slice's START index becomes a runtime `[1]` i64 `Output<Node>` -- a graph `Parameter` the caller
// fills per streaming chunk with `rope_temporal_offset(cur_process_idx)` -- instead of a
// graph-BUILD-time constant. This is what lets ONE compiled `dit_stream` graph serve every
// `cur_process_idx` of an N-chunk run; before this, each chunk index needed its own multi-GB graph
// because the offset was baked in (see `flashvsr_streaming_runtime.hpp`'s retired
// `dit_stream_for_idx` hook).
OV_PIPELINE_MODELING_API std::pair<Tensor, Tensor> build_flashvsr_rope_cos_sin_dynamic_hw(
    const Tensor& f_cos_table,
    const Tensor& f_sin_table,
    const Tensor& h_cos_table,
    const Tensor& h_sin_table,
    const Tensor& w_cos_table,
    const Tensor& w_sin_table,
    int64_t f,
    const ov::Output<ov::Node>& h,
    const ov::Output<ov::Node>& w,
    const ov::Output<ov::Node>& temporal_offset);

// Fully-dynamic (`f` too, not just `h`/`w`)
// counterpart of the runtime-`temporal_offset` overload above -- the f-axis band slice's COUNT (`f`)
// becomes a runtime `Output<Node>` alongside its already-dynamic START (`temporal_offset`), so ONE
// compiled `dit` graph can serve both the first-chunk (`f=6`) and steady-state (`f=2`) shapes. This is
// a mechanical change: `assemble_axis_dynamic_hw`'s internal `f_dim = ops::const_vec(ctx, {f})` is the
// only place `f` was still a compile-time literal -- every downstream `Add`/`shape::make`/`Multiply`
// already consumes `Output<Node>`, unchanged here.
OV_PIPELINE_MODELING_API std::pair<Tensor, Tensor> build_flashvsr_rope_cos_sin_dynamic_fhw(
    const Tensor& f_cos_table,
    const Tensor& f_sin_table,
    const Tensor& h_cos_table,
    const Tensor& h_sin_table,
    const Tensor& w_cos_table,
    const Tensor& w_sin_table,
    const ov::Output<ov::Node>& f,
    const ov::Output<ov::Node>& h,
    const ov::Output<ov::Node>& w,
    const ov::Output<ov::Node>& temporal_offset);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
