// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/demo_scale_add/modules/scale_add_module.hpp"

#include "openvino/core/except.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov {
namespace pipeline {
namespace demo {

const ModuleSpec& ScaleAddModule::get_spec() {
    static const ModuleSpec spec = [] {
        ModuleSpec s("ScaleAddModule", "scale_add");
        s.add_input("x", {DataType::OVTensor}, false, "f32 input tensor");
        s.add_output("y", {DataType::OVTensor}, false, "x * scale + bias");
        s.add_param("scale", "2.0", true, "[Optional] default 1.0");
        s.add_param("bias", "1.0", true, "[Optional] default 0.0");
        return s;
    }();
    return spec;
}

ScaleAddModule::ScaleAddModule(const IBaseModuleDesc::CONST_PTR& desc,
                               const PipelineDesc::CONST_PTR& pipeline_desc,
                               PipelineRuntimeContext::PTR runtime_ctx,
                               std::shared_ptr<ov::Core> core)
    : IBaseModule(desc, pipeline_desc, runtime_ctx, std::move(core)) {
    check_module_spec(*module_desc, get_spec(), /*allow_undeclared_ports=*/false);
}

ScaleAddModule::~ScaleAddModule() = default;

bool ScaleAddModule::initialize() {
    const std::string scale = get_optional_param("scale");
    const std::string bias = get_optional_param("bias");
    m_scale = scale.empty() ? 1.0f : std::stof(scale);
    m_bias = bias.empty() ? 0.0f : std::stof(bias);
    return true;
}

void ScaleAddModule::run() {
    const auto& x = get_input("x").as<ov::Tensor>();
    OPENVINO_ASSERT(x.get_element_type() == ov::element::f32, "ScaleAddModule expects an f32 tensor");
    ov::Tensor y(ov::element::f32, x.get_shape());
    const float* src = x.data<const float>();
    float* dst = y.data<float>();
    for (size_t i = 0; i < x.get_size(); ++i) {
        dst[i] = src[i] * m_scale + m_bias;
    }
    outputs["y"].data = y;
}

}  // namespace demo
}  // namespace pipeline
}  // namespace ov
