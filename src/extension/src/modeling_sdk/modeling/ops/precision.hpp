// Copyright (C) 2026 Intel Corporation

#pragma once

#include "modeling/ops/op_policy.hpp"
#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <memory>
#include <utility>

namespace ov {
class Node;
}  // namespace ov

namespace ov {
namespace pipeline {
namespace modeling {
namespace ops {
namespace precision {

void disable_fp16_compression(const std::shared_ptr<ov::Node>& node);
void disable_fp16_compression(const Tensor& tensor);
OV_PIPELINE_MODELING_API void disable_fp16_compression_subgraph(const Tensor& output);
std::pair<Tensor, Tensor> build_rope_cos_sin(const Tensor& freqs, const OpPolicy* policy);

bool preserve_rope_cos_sin(const OpPolicy* policy);
bool preserve_rope_op(const OpPolicy* policy);

}  // namespace precision
}  // namespace ops
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
