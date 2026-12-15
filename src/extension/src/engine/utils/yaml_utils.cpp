// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// YAML pipeline configuration utilities — implementation.
// Simplified port from openvino.genai/module_genai/utils/yaml_utils.cpp
// Removed dependencies on logger.hpp, com_utils.hpp, module-specific headers.

#include "engine/utils/yaml_utils.hpp"

#include "engine/core/exceptions.hpp"
#include "engine/schema/execution_mode.hpp"
#include "engine/schema/module_data_type.hpp"
#include "engine/schema/module_desc.hpp"
#include "engine/utils/yaml_cfg_auto_padding.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ov {
namespace pipeline {
namespace utils {

std::pair<std::string, std::string> parse_source(const std::string& source) {
    size_t dot_pos = source.find('.');
    if (dot_pos == std::string::npos) {
        throw YamlParseException("Input 'source' value '" + source +
                                 "' is not in the required '<module_name>.<port_name>' format.");
    }

    const std::string module_name = source.substr(0, dot_pos);
    const std::string port_name = source.substr(dot_pos + 1);
    if (module_name.empty()) {
        throw YamlParseException("Input 'source' value '" + source + "' is missing '<module_name>' before '.'.");
    }
    if (port_name.empty()) {
        throw YamlParseException("Input 'source' value '" + source + "' is missing '<port_name>' after '.'.");
    }

    return {module_name, port_name};
}

namespace {

void reject_library_keys(const YAML::Node& node, const std::string& where);

struct SourceReferenceInfo {
    std::string input_name;
    DataType input_type = DataType::Unknown;
    std::string source_string;
    std::string source_module_name;
    std::string source_output_name;
};

struct ModuleSchemaInfo {
    std::string module_name;
    std::string type_name;
    std::unordered_map<std::string, DataType> input_ports;
    std::unordered_map<std::string, DataType> output_ports;
    std::vector<SourceReferenceInfo> source_references;
};

std::string module_context(const std::string& scope_context, const std::string& module_name) {
    if (scope_context.empty()) {
        return "Module '" + module_name + "'";
    }
    return scope_context + ", module '" + module_name + "'";
}

std::string require_non_empty_field(const YAML::Node& node, const char* field_name, const std::string& context) {
    const YAML::Node value_node = node[field_name];
    if (!value_node) {
        throw YamlParseException(context + " is missing required field '" + field_name + "'.");
    }

    std::string value;
    try {
        value = value_node.as<std::string>();
    } catch (const YAML::Exception& ex) {
        throw YamlParseException(context + " field '" + field_name + "' must be a scalar string: " + ex.what());
    }

    if (value.empty()) {
        throw YamlParseException(context + " field '" + field_name + "' must be non-empty.");
    }
    return value;
}

DataType parse_port_data_type(const YAML::Node& node, const std::string& context) {
    const std::string type_name = require_non_empty_field(node, "type", context);
    try {
        const DataType type = DataTypeConverter::fromString(type_name);
        if (type == DataType::Unknown) {
            throw YamlParseException(context + " has invalid field 'type' value 'Unknown'.");
        }
        return type;
    } catch (const YamlParseException&) {
        throw;
    } catch (const std::exception& ex) {
        throw YamlParseException(context + " has invalid field 'type' value '" + type_name + "': " + ex.what());
    }
}

void validate_port_sequence_shape(const YAML::Node& port_sequence,
                                  const std::string& module_ctx,
                                  const char* field_name) {
    if (!port_sequence.IsSequence()) {
        throw YamlParseException(module_ctx + " field '" + field_name + "' must be a YAML sequence.");
    }
}

void validate_module_map(const YAML::Node& modules_node,
                         const std::string& scope_context,
                         const std::string& container_name,
                         const std::unordered_set<std::string>& reserved_keys = {}) {
    if (!modules_node || modules_node.IsNull()) {
        return;
    }
    if (!modules_node.IsMap()) {
        throw YamlParseException("'" + container_name + "' must be a YAML map.");
    }

    std::unordered_map<std::string, ModuleSchemaInfo> modules;
    std::vector<std::string> module_order;

    for (auto it = modules_node.begin(); it != modules_node.end(); ++it) {
        const std::string module_name = it->first.as<std::string>();
        if (reserved_keys.find(module_name) != reserved_keys.end()) {
            continue;
        }
        if (module_name.empty()) {
            throw YamlParseException("'" + container_name + "' contains a module with an empty name.");
        }

        auto [module_it, inserted] = modules.emplace(module_name, ModuleSchemaInfo{});
        if (!inserted) {
            throw YamlParseException("'" + container_name + "' has duplicate module name '" + module_name + "'.");
        }
        module_order.push_back(module_name);

        ModuleSchemaInfo& module_info = module_it->second;
        module_info.module_name = module_name;

        const YAML::Node module_node = it->second;
        const std::string mod_ctx = module_context(scope_context, module_name);
        if (!module_node || !module_node.IsMap()) {
            throw YamlParseException(mod_ctx + " definition must be a YAML map.");
        }

        module_info.type_name = require_non_empty_field(module_node, "type", mod_ctx);
        reject_library_keys(module_node, mod_ctx);

        if (module_node["inputs"]) {
            const YAML::Node& inputs = module_node["inputs"];
            validate_port_sequence_shape(inputs, mod_ctx, "inputs");
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const YAML::Node& input_node = inputs[i];
                const std::string input_ctx = mod_ctx + ", input[" + std::to_string(i) + "]";
                if (!input_node.IsMap()) {
                    throw YamlParseException(input_ctx + " must be a YAML map.");
                }

                const std::string input_name = require_non_empty_field(input_node, "name", input_ctx);
                const DataType input_type = parse_port_data_type(input_node, input_ctx);
                if (!module_info.input_ports.emplace(input_name, input_type).second) {
                    throw YamlParseException(mod_ctx + " has duplicate input port name '" + input_name + "'.");
                }

                if (input_node["source"]) {
                    const std::string source_str = input_node["source"].as<std::string>();
                    const auto source_parts = parse_source(source_str);
                    module_info.source_references.push_back(
                        {input_name, input_type, source_str, source_parts.first, source_parts.second});
                }
            }
        }

        if (module_node["outputs"]) {
            const YAML::Node& outputs = module_node["outputs"];
            validate_port_sequence_shape(outputs, mod_ctx, "outputs");
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                const YAML::Node& output_node = outputs[i];
                const std::string output_ctx = mod_ctx + ", output[" + std::to_string(i) + "]";
                if (!output_node.IsMap()) {
                    throw YamlParseException(output_ctx + " must be a YAML map.");
                }

                const std::string output_name = require_non_empty_field(output_node, "name", output_ctx);
                const DataType output_type = parse_port_data_type(output_node, output_ctx);
                if (!module_info.output_ports.emplace(output_name, output_type).second) {
                    throw YamlParseException(mod_ctx + " has duplicate output port name '" + output_name + "'.");
                }
            }
        }
    }

    for (const auto& module_name : module_order) {
        const auto module_it = modules.find(module_name);
        OPENVINO_ASSERT(
            module_it != modules.end(), "Module schema validation state is inconsistent for '", module_name, "'.");

        const ModuleSchemaInfo& module_info = module_it->second;
        const std::string mod_ctx = module_context(scope_context, module_name);
        for (const auto& source_ref : module_info.source_references) {
            auto source_module_it = modules.find(source_ref.source_module_name);
            if (source_module_it == modules.end()) {
                throw YamlParseException(mod_ctx + ", input port '" + source_ref.input_name +
                                         "' references unknown source module '" + source_ref.source_module_name +
                                         "' (source='" + source_ref.source_string + "').");
            }

            const auto& source_outputs = source_module_it->second.output_ports;
            auto source_output_it = source_outputs.find(source_ref.source_output_name);
            if (source_output_it == source_outputs.end()) {
                throw YamlParseException(mod_ctx + ", input port '" + source_ref.input_name +
                                         "' references unknown source output port '" + source_ref.source_output_name +
                                         "' on module '" + source_ref.source_module_name + "' (source='" +
                                         source_ref.source_string + "').");
            }

            if (source_output_it->second != source_ref.input_type) {
                throw YamlParseException(mod_ctx + ", input port '" + source_ref.input_name + "' type '" +
                                         DataTypeConverter::toString(source_ref.input_type) +
                                         "' does not match source '" + source_ref.source_string + "' type '" +
                                         DataTypeConverter::toString(source_output_it->second) + "'.");
            }
        }
    }
}

void validate_sub_modules_schema(const YAML::Node& sub_modules) {
    if (!sub_modules || sub_modules.IsNull()) {
        return;
    }
    if (!sub_modules.IsSequence()) {
        throw YamlParseException("'sub_modules' must be a YAML sequence.");
    }

    std::unordered_set<std::string> sub_pipeline_names;
    for (std::size_t i = 0; i < sub_modules.size(); ++i) {
        const YAML::Node& sub_entry = sub_modules[i];
        const std::string sub_ctx = "sub_modules[" + std::to_string(i) + "]";
        if (!sub_entry.IsMap()) {
            throw YamlParseException(sub_ctx + " must be a YAML map.");
        }

        const std::string sub_name = require_non_empty_field(sub_entry, "name", sub_ctx);
        if (!sub_pipeline_names.insert(sub_name).second) {
            throw YamlParseException("Duplicate sub-pipeline name '" + sub_name + "'.");
        }

        validate_module_map(sub_entry, "Sub-pipeline '" + sub_name + "'", sub_ctx, {"name"});
    }
}

InputPort parse_input_port(const YAML::Node& node, const std::string& context) {
    InputPort port{};
    if (node["name"]) {
        port.name = node["name"].as<std::string>();
    }
    if (node["type"]) {
        port.dt_type = parse_port_data_type(node, context);
    }
    if (node["source"]) {
        auto src = parse_source(node["source"].as<std::string>());
        port.source_module_name = src.first;
        port.source_module_out_name = src.second;
    }
    return port;
}

OutputPort parse_output_port(const YAML::Node& node, const std::string& context) {
    OutputPort port{};
    if (node["name"]) {
        port.name = node["name"].as<std::string>();
    }
    if (node["type"]) {
        port.dt_type = parse_port_data_type(node, context);
    }
    return port;
}

IBaseModuleDesc::PTR parse_module(const YAML::Node& node, size_t parse_index, const std::string& module_name) {
    auto desc = IBaseModuleDesc::create();
    desc->parse_index = parse_index;
    desc->name = module_name;

    if (node["type"]) {
        desc->type_name = node["type"].as<std::string>();
    }

    if (node["device"])
        desc->device = node["device"].as<std::string>();
    if (node["description"])
        desc->description = node["description"].as<std::string>();

    if (node["inputs"] && node["inputs"].IsSequence()) {
        std::size_t input_index = 0;
        for (const auto& input_node : node["inputs"]) {
            desc->inputs.push_back(parse_input_port(
                input_node, "Module '" + module_name + "', input[" + std::to_string(input_index++) + "]"));
        }
    }

    if (node["outputs"] && node["outputs"].IsSequence()) {
        std::size_t output_index = 0;
        for (const auto& output_node : node["outputs"]) {
            desc->outputs.push_back(parse_output_port(
                output_node, "Module '" + module_name + "', output[" + std::to_string(output_index++) + "]"));
        }
    }

    bool has_exec_mode_param = false;
    ExecutionMode param_exec_mode = ExecutionMode::INHERIT;

    if (node["params"] && node["params"].IsMap()) {
        for (auto it = node["params"].begin(); it != node["params"].end(); ++it) {
            std::string key = it->first.as<std::string>();
            if (key == "execution_mode") {
                has_exec_mode_param = true;
                try {
                    param_exec_mode =
                        ExecutionModeConverter::fromString(it->second.IsScalar() ? it->second.as<std::string>() : "");
                } catch (const std::exception& ex) {
                    throw YamlParseException("Module '" + module_name + "' params.execution_mode: " + ex.what());
                }
            } else {
                desc->params[key] = it->second.IsScalar() ? it->second.as<std::string>() : "[Complex Value]";
            }
        }
    }

    if (has_exec_mode_param) {
        desc->execution_mode = param_exec_mode;
    }

    return desc;
}

// Rule G14: a pipeline.yaml must never name dynamic libraries; extensions are loaded only by the host
// through ov::genai::add_extension().
void reject_library_keys(const YAML::Node& node, const std::string& where) {
    if (!node || !node.IsMap()) {
        return;
    }
    for (const char* key : {"model_provider_paths", "plugin"}) {
        if (node[key]) {
            throw YamlParseException("Key '" + std::string(key) + "' is not allowed in " + where +
                                     " (rule G14: pipeline.yaml must not reference dynamic libraries; load "
                                     "extensions with ov::genai::add_extension()).");
        }
    }
}

void parse_global_context(const YAML::Node& global_context, PipelineDesc::PTR& pipeline_desc) {
    if (!global_context) {
        throw YamlParseException("'global_context' key not found.");
    }
    if (!global_context["model_type"]) {
        throw YamlParseException("'model_type' key not found in 'global_context'.");
    }
    pipeline_desc->model_type = global_context["model_type"].as<std::string>();
    if (pipeline_desc->model_type.empty()) {
        throw YamlParseException("'global_context.model_type' must be non-empty.");
    }
    if (global_context["execution_mode"]) {
        try {
            pipeline_desc->execution_mode =
                ExecutionModeConverter::fromString(global_context["execution_mode"].as<std::string>());
        } catch (const std::exception& ex) {
            throw YamlParseException(std::string("global_context.execution_mode: ") + ex.what());
        }
        if (pipeline_desc->execution_mode == ExecutionMode::INHERIT) {
            throw YamlParseException(
                "'global_context.execution_mode' does not allow 'inherit'. Use 'serial' or 'parallel'.");
        }
    }
}

void parse_main_pipeline(const YAML::Node& pipeline_modules,
                         PipelineDesc::PTR& pipeline_desc,
                         const std::string& root_path = ".") {
    if (!pipeline_modules || !pipeline_modules.IsMap()) {
        return;
    }
    size_t idx = 0;
    for (auto it = pipeline_modules.begin(); it != pipeline_modules.end(); ++it, ++idx) {
        std::string module_name = it->first.as<std::string>();
        auto module_desc = parse_module(it->second, idx, module_name);
        module_desc->model_type = pipeline_desc->model_type;
        module_desc->config_root_path = root_path;
        pipeline_desc->main_pipeline_desc[module_name] = module_desc;
    }
}

void parse_sub_modules(const YAML::Node& sub_modules,
                       PipelineDesc::PTR& pipeline_desc,
                       const std::string& root_path = ".") {
    if (!sub_modules || !sub_modules.IsSequence()) {
        return;
    }
    std::unordered_set<std::string> sub_pipeline_names;
    for (std::size_t i = 0; i < sub_modules.size(); ++i) {
        const auto& sub_entry = sub_modules[i];
        const std::string sub_ctx = "sub_modules[" + std::to_string(i) + "]";
        if (!sub_entry.IsMap()) {
            throw YamlParseException(sub_ctx + " must be a YAML map.");
        }
        const std::string sub_name = require_non_empty_field(sub_entry, "name", sub_ctx);
        if (!sub_pipeline_names.insert(sub_name).second) {
            throw YamlParseException("Duplicate sub-pipeline name '" + sub_name + "'.");
        }
        PipelineModulesDesc sub_desc;
        size_t idx = 0;
        for (auto it = sub_entry.begin(); it != sub_entry.end(); ++it) {
            std::string key = it->first.as<std::string>();
            if (key == "name")
                continue;
            auto module_desc = parse_module(it->second, idx++, key);
            module_desc->model_type = pipeline_desc->model_type;
            module_desc->config_root_path = root_path;
            sub_desc[key] = module_desc;
        }
        pipeline_desc->sub_pipeline_descs.emplace_back(sub_name, sub_desc);
    }
}

}  // anonymous namespace

void validate_yaml_schema(const YAML::Node& root) {
    // --- 1. global_context and model_type ---
    // (parse_global_context already throws YamlParseException for these; we re-check
    // here so validate_yaml_schema is callable independently and provides clear errors.)
    if (!root["global_context"] || root["global_context"].IsNull()) {
        throw YamlParseException("Missing required top-level key 'global_context'.");
    }
    if (!root["global_context"]["model_type"]) {
        throw YamlParseException("Missing required key 'model_type' inside 'global_context'.");
    }
    if (root["global_context"]["model_type"].as<std::string>().empty()) {
        throw YamlParseException("'global_context.model_type' must be non-empty.");
    }
    reject_library_keys(root, "the top level of pipeline.yaml");
    reject_library_keys(root["global_context"], "'global_context'");

    // --- 2. pipeline_modules ---
    const YAML::Node& pm = root["pipeline_modules"];
    validate_module_map(pm, "", "pipeline_modules");
    validate_sub_modules_schema(root["sub_modules"]);
}

PipelineDesc::PTR load_config(const std::filesystem::path& cfg_path) {
    YAML::Node config = YAML::LoadFile(cfg_path.string());
    std::string root_path =
        cfg_path.has_parent_path() ? cfg_path.parent_path().string() : std::filesystem::current_path().string();

    return load_config_from_node(config, root_path);
}

PipelineDesc::PTR load_config_from_string(const std::string& content) {
    YAML::Node config = YAML::Load(content);
    return load_config_from_node(config);
}

PipelineDesc::PTR load_config_from_node(const YAML::Node& node, const std::string& root_path) {
    if (!node.IsDefined() || node.IsNull()) {
        throw YamlParseException("YAML::Node is undefined or null");
    }

    YAML::Node node_copy = YAML::Clone(node);
    yaml_cfg_auto_padding(node_copy);

    validate_yaml_schema(node_copy);

    auto pipeline_desc = PipelineDesc::create();
    parse_global_context(node_copy["global_context"], pipeline_desc);
    parse_main_pipeline(node_copy["pipeline_modules"], pipeline_desc, root_path);
    parse_sub_modules(node_copy["sub_modules"], pipeline_desc, root_path);
    return pipeline_desc;
}

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
