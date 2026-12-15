// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <memory>
#include <vector>

// Runtime subset of the SDK op helpers: only what the FlashVSR runtime graph builders call.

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

OV_PIPELINE_MODELING_API Tensor gather(const Tensor& data, const Tensor& indices, int64_t axis);
OV_PIPELINE_MODELING_API Tensor slice(const Tensor& data, int64_t start, int64_t stop, int64_t step, int64_t axis);
// Dynamic-bound overload: `start`/`stop` are runtime scalar `Output<Node>`s.
OV_PIPELINE_MODELING_API Tensor slice(const Tensor& data,
                                      const ov::Output<ov::Node>& start,
                                      const ov::Output<ov::Node>& stop,
                                      int64_t step,
                                      int64_t axis);

}  // namespace ops
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
