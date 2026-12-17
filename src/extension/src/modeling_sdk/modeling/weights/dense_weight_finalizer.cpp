// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "modeling/weights/dense_weight_finalizer.hpp"

#include <openvino/core/except.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace weights {

FinalizedWeight DenseWeightFinalizer::finalize(const std::string& name, WeightSource& source, OpContext& ctx) {
    const auto cached = cache_.find(name);
    if (cached != cache_.end()) {
        return FinalizedWeight(Tensor(cached->second, &ctx), {});
    }
    OPENVINO_ASSERT(source.has(name), "Missing weight tensor: ", name);

    const ov::Tensor& tensor = source.get_tensor(name);
    auto constant = std::make_shared<ov::op::v0::Constant>(tensor);
    constant->set_friendly_name(name);
    constant->output(0).set_names({name});

    ov::Output<ov::Node> output = constant->output(0);
    const auto type = tensor.get_element_type();
    if (type == ov::element::bf16 || type == ov::element::f16) {
        output = std::make_shared<ov::op::v0::Convert>(constant, ov::element::f32)->output(0);
    }
    cache_.emplace(name, output);
    return FinalizedWeight(Tensor(output, &ctx), {});
}

}  // namespace weights
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
