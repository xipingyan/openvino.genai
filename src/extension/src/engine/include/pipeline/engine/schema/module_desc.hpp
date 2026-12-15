// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "pipeline/engine/schema/execution_mode.hpp"
#include "pipeline/engine/schema/module_data_type.hpp"

#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {

// Canonical type_name of the built-in pipeline-input module (see modules/io/md_io.hpp,
// PIPELINE_REGISTER_MODULE_SAME(ParameterModule)). Shared here so engine/facade code that
// must recognize this structurally significant module by IBaseModuleDesc::type_name (before
// any module is constructed, so IBaseModule::boundary_role() isn't available yet) does not
// duplicate the string literal.
inline constexpr const char* kParameterModuleTypeName = "ParameterModule";

struct OutputPort {
    std::string name;
    DataType dt_type;
};

struct InputPort {
    std::string name;
    DataType dt_type;
    std::string source_module_name;
    std::string source_module_out_name;
};

class IBaseModuleDesc {
public:
    virtual ~IBaseModuleDesc() = default;

    std::string name = "Unknown";
    // Sole module-type identifier (see ModuleFactory). Empty means "not yet declared";
    // check_params_with_spec() treats an empty type_name as "skip the type check", so
    // callers that construct a desc without a real YAML `type` must leave this empty
    // rather than default to a value that would spuriously mismatch a spec.
    std::string type_name;
    std::vector<InputPort> inputs;
    std::vector<OutputPort> outputs;
    std::string device = "CPU";
    std::string description;
    ExecutionMode execution_mode = ExecutionMode::INHERIT;
    size_t parse_index = 0;
    std::unordered_map<std::string, std::string> params;
    std::string model_type;

    using PTR = std::shared_ptr<IBaseModuleDesc>;
    using CONST_PTR = std::shared_ptr<const IBaseModuleDesc>;
    static PTR create() { return std::make_shared<IBaseModuleDesc>(); }

    // Directory of the YAML config this descriptor was parsed from. Used by the
    // shared model-path resolver (src/cpp/src/utils/model_path_resolver.hpp) to
    // resolve config-relative path params.
    std::filesystem::path config_root_path = ".";

    // Helper to get name and type string. Mainly for logging and error messages.
    std::string get_module_name_and_type() const {
        return std::string("Module [") + name + ", type " + type_name + "] ";
    }

    // Helper to check if an input port exists by name
    bool has_input(const std::string& input_name) const {
        for (const auto& input : inputs) {
            if (input.name == input_name) {
                return true;
            }
        }
        return false;
    }
    // Helper to check if an output port exists by name
    bool has_output(const std::string& output_name) const {
        for (const auto& output : outputs) {
            if (output.name == output_name) {
                return true;
            }
        }
        return false;
    }

    // Helper to check whether model_type matches exactly.
    bool is_model_type(const std::string& type) const { return model_type == type; }

    // Helper to check whether model_type contains a substring.
    bool model_type_contains(const std::string& key) const {
        return !key.empty() && model_type.find(key) != std::string::npos;
    }
};

using PipelineModulesDesc = std::unordered_map<std::string, IBaseModuleDesc::CONST_PTR>;

class PipelineDesc {
public:
    PipelineDesc() = default;
    ~PipelineDesc() = default;

    PipelineDesc(const PipelineDesc&) = delete;
    PipelineDesc& operator=(const PipelineDesc&) = delete;

    std::string model_type;
    ExecutionMode execution_mode = ExecutionMode::SERIAL;
    PipelineModulesDesc main_pipeline_desc;
    std::vector<std::pair<std::string, PipelineModulesDesc>> sub_pipeline_descs;
    /// global_context.model_provider_paths — resolved against the YAML file's
    /// directory (root_path) into absolute, de-duplicated, non-empty strings;
    /// missing/empty yields {}.
    std::vector<std::string> model_provider_paths;

    using PTR = std::shared_ptr<PipelineDesc>;
    using CONST_PTR = std::shared_ptr<const PipelineDesc>;
    static PTR create() { return std::make_shared<PipelineDesc>(); }
};

}  // namespace pipeline
}  // namespace ov
