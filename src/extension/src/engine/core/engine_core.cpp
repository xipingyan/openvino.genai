// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Engine core implementations: singletons, IBaseModuleDesc, IBaseModule.

#include "pipeline/engine/core/exceptions.hpp"

#include "engine/core/module_base.hpp"
#include "engine/core/pipeline_runtime_context.hpp"
#include "pipeline/engine/registry/module_factory.hpp"
#include "engine/schema/module_desc.hpp"
#include "engine/utils/profiler.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <string>
#include <unordered_map>

namespace ov {
namespace pipeline {

// ============================================================================
// IBaseModule
// ============================================================================
IBaseModule::IBaseModule(const IBaseModuleDesc::CONST_PTR& desc,
                         const PipelineDesc::CONST_PTR& pipeline_desc,
                         PipelineRuntimeContext::PTR runtime_ctx,
                         std::shared_ptr<ov::Core> core)
    : module_desc(desc),
      pipeline_desc(pipeline_desc),
      m_context(desc.get(), pipeline_desc.get()),
      m_runtime_ctx(std::move(runtime_ctx)),
      m_core(std::move(core)) {
    OPENVINO_ASSERT(module_desc != nullptr, "IBaseModule requires a non-null module descriptor");
    OPENVINO_ASSERT(this->pipeline_desc != nullptr, "IBaseModule requires a non-null pipeline descriptor");
    OPENVINO_ASSERT(m_runtime_ctx != nullptr, "IBaseModule requires a non-null runtime context");
    for (auto& input : desc->inputs) {
        this->inputs[input.name] = InputModule();
        this->inputs[input.name].parent_port_name = input.source_module_out_name;
        this->inputs[input.name].dt_type = input.dt_type;
    }
    for (auto& output : desc->outputs) {
        this->outputs[output.name] = OutputModule();
        this->outputs[output.name].dt_type = output.dt_type;
    }
    init_ov_model();
}

void IBaseModule::prepare_inputs() {
    for (auto& input : this->inputs) {
        auto parent = input.second.module_ptr.lock();
        if (parent) {
            const ov::Any& src = parent->outputs[input.second.parent_port_name].data;
            // assign_any() correctly clears this input when `src` is empty -- see its own doc
            // comment (ov::Any::operator=(const Any&) is a no-op for an empty source, so a plain
            // copy-assign would leak the previous request's value across a reused pipeline
            // instance; root cause of model_server #19).
            assign_any(input.second.data, src);
        }
    }
}

ModuleBoundaryRole IBaseModule::boundary_role() const {
    if (is_input_module) {
        return ModuleBoundaryRole::INPUT_BOUNDARY;
    }
    if (is_output_module) {
        return ModuleBoundaryRole::OUTPUT_BOUNDARY;
    }
    return ModuleBoundaryRole::NORMAL;
}

const char* IBaseModule::dynamic_weights_unsupported_reason() const {
    return "module does not implement the dynamic-weight (per-run acquire/release) contract";
}

void IBaseModule::ensure_weights_acquired() {
    if (m_weights_loaded) {
        return;
    }
    PROFILE(pm, "IBaseModule::ensure_weights_acquired, acquire_weights");
    if (!acquire_weights()) {
        throw PipelineException(module_desc->get_module_name_and_type() + "acquire_weights() failed");
    }
    m_weights_loaded = true;
}

void IBaseModule::release_weights_if_loaded() {
    if (!m_weights_loaded) {
        return;
    }
    // Clear the flag first so a throwing release_weights() (contract violation) cannot leave
    // the module permanently stuck in "loaded" state and skip every future acquire.
    m_weights_loaded = false;
    release_weights();
}

void IBaseModule::run_with_context(ModuleExecutionContext& context) {
    prepare_inputs();
    for (auto& [port_name, port] : inputs) {
        if (!port.module_ptr.lock() && port.data.empty() && context.has_request_input(port_name)) {
            port.data = context.get_request_input(port_name);
        }
    }
    {
        PROFILE(pm, "IBaseModule::run");
        run();
    }
}

const std::string& IBaseModule::get_module_name() const {
    return module_desc->name;
}

bool IBaseModule::exists_input(const std::string& input_name) {
    return inputs.find(input_name) != inputs.end();
}

ov::Any& IBaseModule::get_input(const std::string& input_name) {
    OPENVINO_ASSERT(exists_input(input_name),
                    "Module[" + module_desc->name + "]: input '" + input_name + "' is required but not found");
    return inputs[input_name].data;
}

std::string IBaseModule::get_param(const std::string& param_item) {
    const auto& params = module_desc->params;
    auto it = params.find(param_item);
    OPENVINO_ASSERT(it != params.end(), "Module[" + module_desc->name + "]: '" + param_item + "' not found in params");
    return it->second;
}

std::string IBaseModule::get_optional_param(const std::string& param_item) {
    const auto& params = module_desc->params;
    auto it = params.find(param_item);
    if (it == params.end()) {
        return std::string();
    }
    return it->second;
}

void IBaseModule::init_ov_model() {
    if (m_ov_model == nullptr) {
        // Try backend first (if set), then fall back to the runtime model resource store.
        if (m_backend) {
            m_ov_model = m_backend->build_model();
        }
        if (m_ov_model == nullptr) {
            m_ov_model = get_ov_model_from_cfg_models_map("ov_model", false);
        }
    }
}

void IBaseModule::set_backend(std::shared_ptr<IModelBackend> backend) {
    m_backend = std::move(backend);
    // Reload model from the new backend
    if (m_backend) {
        m_ov_model = m_backend->build_model();
    }
}

std::shared_ptr<ov::Model> IBaseModule::get_ov_model_from_cfg_models_map(const std::string& param_name, bool required) {
    const auto& model_resource_store = m_runtime_ctx->model_resource_store();
    auto it = model_resource_store.find(module_desc->name);
    if (it == model_resource_store.end()) {
        OPENVINO_ASSERT(!required, "Module[" + module_desc->name + "] is not found in model_resource_store");
        return nullptr;
    }
    auto param_it = it->second.find(param_name);
    if (param_it == it->second.end()) {
        OPENVINO_ASSERT(!required, "Module[" + module_desc->name + "]: ov::Model '" + param_name + "' not found");
        return nullptr;
    }
    return param_it->second;
}

void check_module_spec(const IBaseModuleDesc& module_desc, const ModuleSpec& spec, bool allow_undeclared_ports) {
    if (!module_desc.type_name.empty() && module_desc.type_name != spec.module_type_string()) {
        OPENVINO_THROW(module_desc.get_module_name_and_type(),
                       "module_type mismatch: desc=",
                       module_desc.type_name,
                       " spec=",
                       spec.module_type_string());
    }

    std::unordered_map<std::string, InputPort> desc_inputs;
    for (const auto& input : module_desc.inputs) {
        desc_inputs.emplace(input.name, input);
    }
    std::unordered_map<std::string, OutputPort> desc_outputs;
    for (const auto& output : module_desc.outputs) {
        desc_outputs.emplace(output.name, output);
    }

    auto type_supported = [](DataType dt, const std::vector<DataType>& supported) {
        return std::find(supported.begin(), supported.end(), dt) != supported.end();
    };

    for (const auto& spec_input : spec.inputs()) {
        auto it = desc_inputs.find(spec_input.name);
        if (it == desc_inputs.end()) {
            if (!spec_input.optional) {
                OPENVINO_THROW(module_desc.get_module_name_and_type(), "missing required input: ", spec_input.name);
            }
            continue;
        }
        if (!spec_input.supported_types.empty() && !type_supported(it->second.dt_type, spec_input.supported_types)) {
            OPENVINO_THROW(module_desc.get_module_name_and_type(),
                           "input type mismatch for ",
                           spec_input.name,
                           ": expected ",
                           DataTypeConverter::toString(spec_input.supported_types.front()),
                           " got ",
                           DataTypeConverter::toString(it->second.dt_type));
        }
    }

    for (const auto& spec_output : spec.outputs()) {
        auto it = desc_outputs.find(spec_output.name);
        if (it == desc_outputs.end()) {
            if (!spec_output.optional) {
                OPENVINO_THROW(module_desc.get_module_name_and_type(), "missing required output: ", spec_output.name);
            }
            continue;
        }
        if (!spec_output.supported_types.empty() && !type_supported(it->second.dt_type, spec_output.supported_types)) {
            OPENVINO_THROW(module_desc.get_module_name_and_type(),
                           "output type mismatch for ",
                           spec_output.name,
                           ": expected ",
                           DataTypeConverter::toString(spec_output.supported_types.front()),
                           " got ",
                           DataTypeConverter::toString(it->second.dt_type));
        }
    }

    for (const auto& spec_param : spec.params()) {
        if (!spec_param.optional && module_desc.params.find(spec_param.name) == module_desc.params.end()) {
            OPENVINO_THROW(module_desc.get_module_name_and_type(), "missing required param: ", spec_param.name);
        }
    }

    for (const auto& param : module_desc.params) {
        // Engine-level reserved param recognized for every module type — module ModuleSpecs
        // are not required (and should not have) to declare it.
        if (param.first == kEnableDynamicWeightsParam) {
            continue;
        }
        auto it =
            std::find_if(spec.params().begin(), spec.params().end(), [&param](const ModuleSpec::ParamSpec& spec_param) {
                return spec_param.name == param.first;
            });
        if (it == spec.params().end()) {
            OPENVINO_THROW(module_desc.get_module_name_and_type(), "unknown param: ", param.first);
        }
    }

    if (allow_undeclared_ports) {
        return;
    }

    for (const auto& input : module_desc.inputs) {
        auto it =
            std::find_if(spec.inputs().begin(), spec.inputs().end(), [&input](const ModuleSpec::PortSpec& spec_input) {
                return spec_input.name == input.name;
            });
        if (it == spec.inputs().end()) {
            OPENVINO_THROW(module_desc.get_module_name_and_type(), "unknown input: ", input.name);
        }
    }

    for (const auto& output : module_desc.outputs) {
        auto it = std::find_if(
            spec.outputs().begin(), spec.outputs().end(), [&output](const ModuleSpec::PortSpec& spec_output) {
                return spec_output.name == output.name;
            });
        if (it == spec.outputs().end()) {
            OPENVINO_THROW(module_desc.get_module_name_and_type(), "unknown output: ", output.name);
        }
    }
}

void check_params_with_spec(const IBaseModuleDesc& module_desc, const ModuleSpec& spec) {
    check_module_spec(module_desc, spec, /*allow_undeclared_ports=*/false);
}

}  // namespace pipeline
}  // namespace ov
