// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>
#include <initializer_list>
#include <openvino/openvino.hpp>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace shape {

ov::Output<ov::Node> axis_i64(int64_t axis);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> of(const Tensor& x);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> dim(const Tensor& x, int64_t axis);
ov::Output<ov::Node> make(const std::vector<ov::Output<ov::Node>>& dims);
OV_PIPELINE_MODELING_API ov::Output<ov::Node> make(std::initializer_list<ov::Output<ov::Node>> dims);
OV_PIPELINE_MODELING_API Tensor broadcast_to(const Tensor& x, const ov::Output<ov::Node>& shape);

}  // namespace shape
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
