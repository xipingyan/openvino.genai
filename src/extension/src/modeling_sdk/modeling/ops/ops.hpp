// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <memory>
#include <vector>

// MoE composition ops (fused_router, moe3gemm_fused_compressed) are declared in
// ops_moe.hpp; they require OpenVINO developer-only headers and are used only by
// in-SDK Omni-MoE/TTS modeling, so they must not pollute this common header.

namespace ov {
namespace pipeline {
namespace modeling {
namespace ops {

OV_PIPELINE_MODELING_API ov::Output<ov::Node> const_scalar(OpContext* ctx, float value);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> const_scalar(OpContext* ctx, int64_t value);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> const_scalar(OpContext* ctx, int32_t value);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> const_scalar(OpContext* ctx, bool value);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> const_vec(OpContext* ctx, const std::vector<float>& values);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> const_vec(OpContext* ctx, const std::vector<int64_t>& values);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> const_vec(OpContext* ctx, const std::vector<int32_t>& values);
OV_PIPELINE_MODELING_API Tensor constant(const ov::Tensor& tensor, OpContext* ctx = nullptr);

OV_PIPELINE_MODELING_API Tensor matmul(const Tensor& a, const Tensor& b, bool ta = false, bool tb = false);
OV_PIPELINE_MODELING_API Tensor linear(const Tensor& x, const Tensor& weight);
OV_PIPELINE_MODELING_API Tensor silu(const Tensor& x);
Tensor reduce_mean(const Tensor& x, int64_t axis, bool keepdim = true);
OV_PIPELINE_MODELING_API Tensor gather(const Tensor& data, const Tensor& indices, int64_t axis);
OV_PIPELINE_MODELING_API Tensor slice(const Tensor& data, int64_t start, int64_t stop, int64_t step, int64_t axis);
// Dynamic-bound overload: `start`/`stop` are runtime scalar `Output<Node>`s (e.g. `shape::dim`-derived)
// instead of literal ints, for slicing an axis whose extent is only known at inference time (a
// `Dimension::dynamic()` axis). `step`/`axis` stay compile-time constants (the same convention D2's
// `shape::dim`/`shape::make` helpers already use for dynamic reshape targets).
OV_PIPELINE_MODELING_API Tensor slice(const Tensor& data,
                                      const ov::Output<ov::Node>& start,
                                      const ov::Output<ov::Node>& stop,
                                      int64_t step,
                                      int64_t axis);
OV_PIPELINE_MODELING_API Tensor range(const Tensor& stop, int64_t start, int64_t step, const ov::element::Type& type);
OV_PIPELINE_MODELING_API Tensor range(const Tensor& start,
                                      const Tensor& stop,
                                      int64_t step,
                                      const ov::element::Type& type);
Tensor greater_equal(const Tensor& a, const Tensor& b);
OV_PIPELINE_MODELING_API Tensor less_equal(const Tensor& a, const Tensor& b);
OV_PIPELINE_MODELING_API Tensor where(const Tensor& cond, const Tensor& then_value, const Tensor& else_value);
OV_PIPELINE_MODELING_API Tensor concat(const std::vector<Tensor>& xs, int64_t axis);
Tensor rms(const Tensor& x, const Tensor& weight, float eps);
std::pair<Tensor, Tensor> split(const Tensor& data, int64_t num_splits, int32_t axis);
Tensor convert(const Tensor& x, const ov::element::Type& dst_type);

// Trigonometric operations (for SnakeBeta activation)
Tensor sin(const Tensor& x);
Tensor cos(const Tensor& x);

// Reduction operations
OV_PIPELINE_MODELING_API Tensor reduce_sum(const Tensor& x, int64_t axis, bool keepdim = true);
Tensor reduce_sum(const Tensor& x, const std::vector<int64_t>& axes, bool keepdim = true);

}  // namespace ops
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
