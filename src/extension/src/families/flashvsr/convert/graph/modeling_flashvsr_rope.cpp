// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/graph/modeling_flashvsr_rope.hpp"

#include "modeling/ops/ops.hpp"
#include "modeling/ops/shape.hpp"

#include <openvino/core/except.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/multiply.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

// Slices `band_table[offset:offset+count]` -> reshapes to `[1,...,count,...,1,band_dim]` (count placed at
// `axis_index` within a 3-entry f/h/w axis list, the other two entries = 1) -> broadcasts to `[f,h,w,band_dim]`.
Tensor slice_reshape_broadcast_band(
    const Tensor& band_table, int64_t offset, int64_t count, int64_t f, int64_t h, int64_t w, int axis_index) {
    OPENVINO_ASSERT(axis_index >= 0 && axis_index <= 2, "axis_index must be 0 (f), 1 (h) or 2 (w)");

    Tensor sliced = ops::slice(band_table, offset, offset + count, /*step=*/1, /*axis=*/0);
    const int64_t band_dim = band_table.output().get_partial_shape()[1].get_length();

    std::vector<int64_t> reshape_dims = {1, 1, 1, band_dim};
    reshape_dims[axis_index] = count;
    Tensor reshaped = sliced.reshape(reshape_dims);

    auto* op_ctx = band_table.context();
    auto target_shape = ops::const_vec(op_ctx, std::vector<int64_t>{f, h, w, band_dim});
    return shape::broadcast_to(reshaped, target_shape);
}

Tensor assemble_axis(const Tensor& f_table,
                     const Tensor& h_table,
                     const Tensor& w_table,
                     int64_t f,
                     int64_t h,
                     int64_t w,
                     int64_t temporal_offset) {
    Tensor f_band = slice_reshape_broadcast_band(f_table, temporal_offset, f, f, h, w, /*axis_index=*/0);
    Tensor h_band = slice_reshape_broadcast_band(h_table, 0, h, f, h, w, /*axis_index=*/1);
    Tensor w_band = slice_reshape_broadcast_band(w_table, 0, w, f, h, w, /*axis_index=*/2);

    Tensor concatenated = ops::concat({f_band, h_band, w_band}, /*axis=*/-1);
    return concatenated.reshape({f * h * w, -1});
}

// Dynamic-`h`/`w` counterpart of `slice_reshape_broadcast_band`: `count` (the h- or w-axis band
// slice length) is a runtime `Output<Node>` instead of a literal int, so the slice becomes a
// dynamic-STOP `ops::slice` (`start=0` const -- this helper is only ever called with `offset=0`,
// since only the h/w axes become dynamic; the f-axis's `temporal_offset` slice stays the static
// `slice_reshape_broadcast_band` above) and the reshape/broadcast target shapes are built via
// `shape::make` instead of a literal `std::vector<int64_t>` (mirroring D2's `lq_proj_in`/
// `tc_decoder` `shape::dim`/`shape::make` convention). `axis_index` stays a compile-time constant
// (selects which of the 3 output axes this band occupies, always a literal 0/1/2).
Tensor slice_reshape_broadcast_band_dynamic(const Tensor& band_table,
                                            const ov::Output<ov::Node>& count,
                                            const ov::Output<ov::Node>& f_dim,
                                            const ov::Output<ov::Node>& h_dim,
                                            const ov::Output<ov::Node>& w_dim,
                                            int axis_index) {
    OPENVINO_ASSERT(axis_index >= 0 && axis_index <= 2, "axis_index must be 0 (f), 1 (h) or 2 (w)");

    auto* op_ctx = band_table.context();
    auto zero_c = ops::const_vec(op_ctx, std::vector<int64_t>{0});
    Tensor sliced = ops::slice(band_table, zero_c, count, /*step=*/1, /*axis=*/0);
    const int64_t band_dim = band_table.output().get_partial_shape()[1].get_length();
    auto band_dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{band_dim});
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});

    std::vector<ov::Output<ov::Node>> reshape_dims = {one_c, one_c, one_c, band_dim_c};
    reshape_dims[static_cast<size_t>(axis_index)] = count;
    Tensor reshaped = sliced.reshape(shape::make(reshape_dims));

    auto target_shape = shape::make({f_dim, h_dim, w_dim, band_dim_c});
    return shape::broadcast_to(reshaped, target_shape);
}

Tensor assemble_axis_dynamic_hw(const Tensor& f_table,
                                const Tensor& h_table,
                                const Tensor& w_table,
                                int64_t f,
                                const ov::Output<ov::Node>& h,
                                const ov::Output<ov::Node>& w,
                                const ov::Output<ov::Node>& temporal_offset) {
    auto* op_ctx = f_table.context();
    auto f_dim = ops::const_vec(op_ctx, std::vector<int64_t>{f});

    // f-axis: `count` stays static (f is one of two static graph variants), but `offset` is now a
    // runtime `[1]` i64 value -- the streaming chunk index's `rope_temporal_offset`, fed as a graph
    // `Parameter` -- so ONE compiled `dit_stream` graph serves EVERY `cur_process_idx` instead of
    // needing a separate multi-GB graph per chunk (`$DUMP/manifest.json`'s per-chunk
    // `rope_temporal_offset` goes 0, 6, 8, 10, ... 20 for a 9-chunk run).
    ov::Output<ov::Node> f_stop = std::make_shared<ov::op::v1::Add>(temporal_offset, f_dim);
    Tensor f_sliced = ops::slice(f_table, temporal_offset, f_stop, /*step=*/1, /*axis=*/0);
    const int64_t f_band_dim = f_table.output().get_partial_shape()[1].get_length();
    auto f_band_dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{f_band_dim});
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    Tensor f_reshaped = f_sliced.reshape(shape::make({f_dim, one_c, one_c, f_band_dim_c}));
    Tensor f_band = shape::broadcast_to(f_reshaped, shape::make({f_dim, h, w, f_band_dim_c}));

    Tensor h_band = slice_reshape_broadcast_band_dynamic(h_table, h, f_dim, h, w, /*axis_index=*/1);
    Tensor w_band = slice_reshape_broadcast_band_dynamic(w_table, w, f_dim, h, w, /*axis_index=*/2);

    Tensor concatenated = ops::concat({f_band, h_band, w_band}, /*axis=*/-1);
    auto fh = std::make_shared<ov::op::v1::Multiply>(f_dim, h);
    auto fhw = std::make_shared<ov::op::v1::Multiply>(fh, w);
    auto minus_one = ops::const_vec(op_ctx, std::vector<int64_t>{-1});
    return concatenated.reshape(shape::make({fhw, minus_one}));
}

// Fully-dynamic counterpart of
// `assemble_axis_dynamic_hw` -- `f` is now the caller-supplied `Output<Node>` directly (no
// `ops::const_vec(ctx, {f})` needed), so both the f-axis slice's `count` (via `f_stop = Add(offset,
// f)`) and every downstream broadcast/reshape target become genuinely runtime.
Tensor assemble_axis_dynamic_fhw(const Tensor& f_table,
                                 const Tensor& h_table,
                                 const Tensor& w_table,
                                 const ov::Output<ov::Node>& f,
                                 const ov::Output<ov::Node>& h,
                                 const ov::Output<ov::Node>& w,
                                 const ov::Output<ov::Node>& temporal_offset) {
    auto* op_ctx = f_table.context();

    ov::Output<ov::Node> f_stop = std::make_shared<ov::op::v1::Add>(temporal_offset, f);
    Tensor f_sliced = ops::slice(f_table, temporal_offset, f_stop, /*step=*/1, /*axis=*/0);
    const int64_t f_band_dim = f_table.output().get_partial_shape()[1].get_length();
    auto f_band_dim_c = ops::const_vec(op_ctx, std::vector<int64_t>{f_band_dim});
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    Tensor f_reshaped = f_sliced.reshape(shape::make({f, one_c, one_c, f_band_dim_c}));
    Tensor f_band = shape::broadcast_to(f_reshaped, shape::make({f, h, w, f_band_dim_c}));

    Tensor h_band = slice_reshape_broadcast_band_dynamic(h_table, h, f, h, w, /*axis_index=*/1);
    Tensor w_band = slice_reshape_broadcast_band_dynamic(w_table, w, f, h, w, /*axis_index=*/2);

    Tensor concatenated = ops::concat({f_band, h_band, w_band}, /*axis=*/-1);
    auto fh = std::make_shared<ov::op::v1::Multiply>(f, h);
    auto fhw = std::make_shared<ov::op::v1::Multiply>(fh, w);
    auto minus_one = ops::const_vec(op_ctx, std::vector<int64_t>{-1});
    return concatenated.reshape(shape::make({fhw, minus_one}));
}

}  // namespace

std::pair<Tensor, Tensor> build_flashvsr_rope_cos_sin(const Tensor& f_cos_table,
                                                      const Tensor& f_sin_table,
                                                      const Tensor& h_cos_table,
                                                      const Tensor& h_sin_table,
                                                      const Tensor& w_cos_table,
                                                      const Tensor& w_sin_table,
                                                      int64_t f,
                                                      int64_t h,
                                                      int64_t w,
                                                      int64_t temporal_offset) {
    OPENVINO_ASSERT(f > 0 && h > 0 && w > 0, "flashvsr rope: f/h/w must all be > 0");
    OPENVINO_ASSERT(temporal_offset >= 0, "flashvsr rope: temporal_offset must be >= 0");

    Tensor cos = assemble_axis(f_cos_table, h_cos_table, w_cos_table, f, h, w, temporal_offset);
    Tensor sin = assemble_axis(f_sin_table, h_sin_table, w_sin_table, f, h, w, temporal_offset);
    return {cos, sin};
}

std::pair<Tensor, Tensor> build_flashvsr_rope_cos_sin_dynamic_hw(const Tensor& f_cos_table,
                                                                 const Tensor& f_sin_table,
                                                                 const Tensor& h_cos_table,
                                                                 const Tensor& h_sin_table,
                                                                 const Tensor& w_cos_table,
                                                                 const Tensor& w_sin_table,
                                                                 int64_t f,
                                                                 const ov::Output<ov::Node>& h,
                                                                 const ov::Output<ov::Node>& w,
                                                                 int64_t temporal_offset) {
    OPENVINO_ASSERT(temporal_offset >= 0, "flashvsr rope: temporal_offset must be >= 0");
    auto offset_c = ops::const_vec(f_cos_table.context(), std::vector<int64_t>{temporal_offset});
    return build_flashvsr_rope_cos_sin_dynamic_hw(
        f_cos_table, f_sin_table, h_cos_table, h_sin_table, w_cos_table, w_sin_table, f, h, w, offset_c);
}

std::pair<Tensor, Tensor> build_flashvsr_rope_cos_sin_dynamic_hw(const Tensor& f_cos_table,
                                                                 const Tensor& f_sin_table,
                                                                 const Tensor& h_cos_table,
                                                                 const Tensor& h_sin_table,
                                                                 const Tensor& w_cos_table,
                                                                 const Tensor& w_sin_table,
                                                                 int64_t f,
                                                                 const ov::Output<ov::Node>& h,
                                                                 const ov::Output<ov::Node>& w,
                                                                 const ov::Output<ov::Node>& temporal_offset) {
    OPENVINO_ASSERT(f > 0, "flashvsr rope: f must be > 0");

    Tensor cos = assemble_axis_dynamic_hw(f_cos_table, h_cos_table, w_cos_table, f, h, w, temporal_offset);
    Tensor sin = assemble_axis_dynamic_hw(f_sin_table, h_sin_table, w_sin_table, f, h, w, temporal_offset);
    return {cos, sin};
}

std::pair<Tensor, Tensor> build_flashvsr_rope_cos_sin_dynamic_fhw(const Tensor& f_cos_table,
                                                                  const Tensor& f_sin_table,
                                                                  const Tensor& h_cos_table,
                                                                  const Tensor& h_sin_table,
                                                                  const Tensor& w_cos_table,
                                                                  const Tensor& w_sin_table,
                                                                  const ov::Output<ov::Node>& f,
                                                                  const ov::Output<ov::Node>& h,
                                                                  const ov::Output<ov::Node>& w,
                                                                  const ov::Output<ov::Node>& temporal_offset) {
    Tensor cos = assemble_axis_dynamic_fhw(f_cos_table, h_cos_table, w_cos_table, f, h, w, temporal_offset);
    Tensor sin = assemble_axis_dynamic_fhw(f_sin_table, h_sin_table, w_sin_table, f, h, w, temporal_offset);
    return {cos, sin};
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
