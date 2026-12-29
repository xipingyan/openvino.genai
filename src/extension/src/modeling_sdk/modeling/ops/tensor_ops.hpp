// Copyright (C) 2026 Intel Corporation

#pragma once

#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>
#include <openvino/op/util/attr_types.hpp>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace ops {
namespace tensor {

Tensor repeat(const Tensor& x, const std::vector<int64_t>& repeats);
Tensor repeat(const Tensor& x, std::initializer_list<int64_t> repeats);
Tensor tile(const Tensor& x, const std::vector<int64_t>& repeats);
Tensor tile(const Tensor& x, std::initializer_list<int64_t> repeats);
OV_PIPELINE_MODELING_API Tensor stack(const std::vector<Tensor>& xs, int64_t axis);
OV_PIPELINE_MODELING_API Tensor masked_scatter(const Tensor& input, const Tensor& mask, const Tensor& updates);
OV_PIPELINE_MODELING_API Tensor masked_add(const Tensor& input, const Tensor& mask, const Tensor& updates);
Tensor masked_fill(const Tensor& input, const Tensor& mask, float value);
Tensor pad(const Tensor& input,
           const std::vector<int64_t>& pads_begin,
           const std::vector<int64_t>& pads_end,
           float value = 0.0f);

// Non-constant padding (e.g. EDGE/"replicate" -- used by causal streaming convs that replicate the
// border frame/pixel instead of zero-filling; REFLECT/SYMMETRIC are also exposed since the underlying
// v1::Pad op supports them uniformly). No fill value is needed for these modes.
Tensor pad(const Tensor& input,
           const std::vector<int64_t>& pads_begin,
           const std::vector<int64_t>& pads_end,
           ov::op::PadMode mode);

OV_PIPELINE_MODELING_API std::vector<Tensor> split(const Tensor& input, int64_t num_splits, int64_t axis);
OV_PIPELINE_MODELING_API std::vector<Tensor> split(const Tensor& input,
                                                   const std::vector<int64_t>& split_sizes,
                                                   int64_t axis);

Tensor flip(const Tensor& input, int64_t axis);

}  // namespace tensor
}  // namespace ops
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
