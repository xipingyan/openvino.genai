// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// I/O modules: ParameterModule and ResultModule — implementation.
// Ported from openvino.genai/module_genai/modules/md_io.cpp

#include "modules/common/io/md_io.hpp"

namespace ov {
namespace pipeline {

// ============================================================================
// ParameterModule
// ============================================================================
ParameterModule::ParameterModule(const IBaseModuleDesc::CONST_PTR& desc,
                                 const PipelineDesc::CONST_PTR& pipeline_desc,
                                 PipelineRuntimeContext::PTR runtime_ctx,
                                 std::shared_ptr<ov::Core> core)
    : IBaseModule(desc, pipeline_desc, runtime_ctx, std::move(core)) {
    is_input_module = true;
}

ParameterModule::~ParameterModule() = default;

ModuleBoundaryRole ParameterModule::boundary_role() const {
    return ModuleBoundaryRole::INPUT_BOUNDARY;
}

void ParameterModule::run() {
    OPENVINO_ASSERT(false, "ParameterModule::run() must be called via run_with_context()");
}

void ParameterModule::run_with_context(ModuleExecutionContext& context) {
    for (auto& output : this->outputs) {
        OPENVINO_ASSERT(context.has_request_input(output.first), "Can't find input data: " + output.first);
        const ov::Any& req = context.get_request_input(output.first);
        // assign_any() correctly clears this output when `req` is empty: IMPORTANT because
        // ov::Any::operator=(const Any&) only overwrites when the source is non-empty (its impl
        // guards `if (other._impl) _impl = other._impl->copy();`), so assigning an EMPTY request
        // input would NOT clear a port that still holds a previous request's value. On a
        // long-lived/reused pipeline instance that leaks media across requests: e.g. an `audios`
        // request followed by a no-audio request keeps the old audio tensors, and the Qwen3-Omni
        // planner then scatters stale audio embeds -> "scatter_audio_embeds: flat_embeds length does
        // not match pos_mask". (model_server #19)
        assign_any(output.second.data, req);
    }
}

// ============================================================================
// ResultModule
// ============================================================================
ResultModule::ResultModule(const IBaseModuleDesc::CONST_PTR& desc,
                           const PipelineDesc::CONST_PTR& pipeline_desc,
                           PipelineRuntimeContext::PTR runtime_ctx,
                           std::shared_ptr<ov::Core> core)
    : IBaseModule(desc, pipeline_desc, runtime_ctx, std::move(core)) {
    is_output_module = true;
}

ResultModule::~ResultModule() = default;

ModuleBoundaryRole ResultModule::boundary_role() const {
    return ModuleBoundaryRole::OUTPUT_BOUNDARY;
}

void ResultModule::run() {
    OPENVINO_ASSERT(false, "ResultModule::run() must be called via run_with_context()");
}

void ResultModule::run_with_context(ModuleExecutionContext& context) {
    prepare_inputs();
    for (auto& port : module_desc->inputs) {
        const auto& raw_data = this->inputs[port.name].data;
        context.set_pipeline_output(port.name, raw_data);
    }
}

}  // namespace pipeline
}  // namespace ov
