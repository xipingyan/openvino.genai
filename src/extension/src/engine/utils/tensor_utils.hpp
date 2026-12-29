// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/tensor.hpp"

#include <sstream>
#include <string>
#include <vector>

namespace ov::pipeline::tensor_utils {

using InferRequest = ov::InferRequest;

InferRequest init_slice_request(const std::string& device, std::shared_ptr<ov::Core> core);

ov::Tensor squeeze(const ov::Tensor& tensor, size_t dim);

ov::Tensor unsqueeze(const ov::Tensor& tensor, size_t dim);

std::vector<ov::Tensor> split(const ov::Tensor& tensor);

ov::Tensor stack(const std::vector<ov::Tensor>& tensors, size_t axis = 0);

ov::Tensor slice_tensor_with_model(const ov::Tensor& tensor,
                                   ov::Coordinate begin,
                                   ov::Coordinate end,
                                   InferRequest infer_request);

ov::Tensor slice_tensor(const ov::Tensor& tensor, ov::Coordinate begin, ov::Coordinate end);

ov::Tensor concat_tensors(const std::vector<ov::Tensor>& tensors, size_t axis = 0);

const std::string shape_to_string(const ov::Shape& shape);

float calculate_l2_norm(const ov::Tensor& tensor, size_t start_idx, size_t end_idx);
}  // namespace ov::pipeline::tensor_utils
