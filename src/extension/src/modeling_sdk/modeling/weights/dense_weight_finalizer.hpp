// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <openvino/openvino.hpp>
#include <string>
#include <unordered_map>

#include "modeling/visibility.hpp"
#include "modeling/weights/weight_finalizer.hpp"

namespace ov {
namespace pipeline {
namespace modeling {
namespace weights {

/// Finalizer of uncompressed weights: every weight becomes a Constant, converted to f32 when the source stores it as
/// f16/bf16. The same weight (by name) is shared by all its users. Weight compression is not done here: the converter
/// stores fp16 constants through the IR save and an int8/int4 compression is applied afterwards (NNCF).
class OV_PIPELINE_MODELING_API DenseWeightFinalizer : public WeightFinalizer {
public:
    FinalizedWeight finalize(const std::string& name, WeightSource& source, OpContext& ctx) override;

private:
    std::unordered_map<std::string, ov::Output<ov::Node>> cache_;
};

}  // namespace weights
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
