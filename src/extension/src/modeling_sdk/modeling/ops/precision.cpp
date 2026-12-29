// Copyright (C) 2026 Intel Corporation

#include "modeling/ops/precision.hpp"

#include <openvino/op/parameter.hpp>
#include <transformations/rt_info/disable_precision_conversion.hpp>
#include <unordered_set>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace ops {
namespace precision {

void disable_fp16_compression(const std::shared_ptr<ov::Node>& node) {
    if (!node) {
        return;
    }
    node->get_rt_info()[ov::DisableFP16Compression::get_type_info_static()] = ov::DisableFP16Compression{};
}

void disable_fp16_compression(const Tensor& tensor) {
    ov::pipeline::modeling::ops::precision::disable_fp16_compression(tensor.output().get_node_shared_ptr());
}

void disable_fp16_compression_subgraph(const Tensor& output) {
    std::vector<std::shared_ptr<ov::Node>> stack{output.output().get_node_shared_ptr()};
    std::unordered_set<const ov::Node*> visited;

    while (!stack.empty()) {
        auto node = stack.back();
        stack.pop_back();
        if (!node || !visited.insert(node.get()).second) {
            continue;
        }

        if (!ov::as_type_ptr<ov::op::v0::Parameter>(node)) {
            ov::pipeline::modeling::ops::precision::disable_fp16_compression(node);
        }

        for (const auto& input : node->input_values()) {
            stack.push_back(input.get_node_shared_ptr());
        }
    }
}

std::pair<Tensor, Tensor> build_rope_cos_sin(const Tensor& freqs, const OpPolicy* policy) {
    auto cos = freqs.cos();
    auto sin = freqs.sin();
    if (preserve_rope_cos_sin(policy)) {
        disable_fp16_compression_subgraph(cos);
        disable_fp16_compression_subgraph(sin);
    }
    return {cos, sin};
}

bool preserve_rope_cos_sin(const OpPolicy* policy) {
    return policy && (policy->rope_precision == RopePrecisionPolicy::PreserveCosSin ||
                      policy->rope_precision == RopePrecisionPolicy::PreserveCosSinAndOp);
}

bool preserve_rope_op(const OpPolicy* policy) {
    return policy && policy->rope_precision == RopePrecisionPolicy::PreserveCosSinAndOp;
}

}  // namespace precision
}  // namespace ops
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
