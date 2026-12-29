// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Pipeline configuration utilities for the JSON native DAG engine — implementation.
// Simplified port from openvino.genai/module_genai/utils/yaml_utils.cpp
// Removed dependencies on logger.hpp, com_utils.hpp, module-specific headers.

#include "engine/utils/json_config_utils.hpp"

#include "engine/core/exceptions.hpp"
#include "engine/schema/execution_mode.hpp"
#include "engine/schema/module_data_type.hpp"
#include "engine/schema/module_desc.hpp"
#include "engine/utils/json_cfg_auto_padding.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

std::string scalar_to_param_string(const std::string& key, const ordered_json& value) {
    if (value.is_boolean()) {
        return value.get<bool>() ? "true" : "false";
    }
    if (value.is_string()) {
        return value.get<std::string>();
    }
    // is_number_unsigned() FIRST: nlohmann reports a uint64 > INT64_MAX as both unsigned and integer, and reading it
    // through is_number_integer() would print a negative number for e.g. 18446744073709551615.
    if (value.is_number_unsigned()) {
        return std::to_string(value.get<std::uint64_t>());
    }
    if (value.is_number_integer()) {
        return std::to_string(value.get<std::int64_t>());
    }
    // 17 significant digits round-trip every IEEE-754 double (GA-14: no precision loss). A value with an integral
    // magnitude keeps a trailing ".0", so a pipeline config that writes `2.0` reads back as "2.0" and not "2" -- the
    // legacy YAML front-end and the JSON files describe the same module params.
    if (value.is_number_float()) {
        const double raw = value.get<double>();
        char buffer[64];
        int written = std::snprintf(buffer, sizeof(buffer), "%.17g", raw);
        std::string text(buffer, written > 0 ? static_cast<std::size_t>(written) : 0);
        if (std::isfinite(raw) && text.find_first_of(".eE") == std::string::npos) {
            text += ".0";
        }
        return text;
    }
    throw YamlParseException("param '" + key + "' must be a string, bool or number, got " + value.type_name() + ".");
}

namespace {

/// A JSON member lookup that never throws: a missing key and a non-object node read as null.
const ordered_json& member_or_null(const ordered_json& node, const char* key) {
    static const ordered_json kNull;
    if (!node.is_object()) {
        return kNull;
    }
    const auto it = node.find(key);
    return it == node.end() ? kNull : *it;
}

bool is_absent(const ordered_json& node) {
    return node.is_null();
}

void reject_library_keys(const ordered_json& node, const std::string& where);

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

std::string require_non_empty_field(const ordered_json& node, const char* field_name, const std::string& context) {
    const ordered_json& value_node = member_or_null(node, field_name);
    if (is_absent(value_node)) {
        throw YamlParseException(context + " is missing required field '" + field_name + "'.");
    }

    std::string value;
    try {
        value = scalar_to_param_string(field_name, value_node);
    } catch (const std::exception& ex) {
        throw YamlParseException(context + " field '" + field_name + "' must be a scalar string: " + ex.what());
    }

    if (value.empty()) {
        throw YamlParseException(context + " field '" + field_name + "' must be non-empty.");
    }
    return value;
}

DataType parse_port_data_type(const ordered_json& node, const std::string& context) {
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

void validate_port_sequence_shape(const ordered_json& port_sequence,
                                  const std::string& module_ctx,
                                  const char* field_name) {
    if (!port_sequence.is_array()) {
        throw YamlParseException(module_ctx + " field '" + field_name + "' must be a sequence.");
    }
}

void validate_module_map(const ordered_json& modules_node,
                         const std::string& scope_context,
                         const std::string& container_name,
                         const std::unordered_set<std::string>& reserved_keys = {}) {
    if (is_absent(modules_node)) {
        return;
    }
    if (!modules_node.is_object()) {
        throw YamlParseException("'" + container_name + "' must be a map.");
    }

    std::unordered_map<std::string, ModuleSchemaInfo> modules;
    std::vector<std::string> module_order;

    for (auto it = modules_node.begin(); it != modules_node.end(); ++it) {
        const std::string module_name = it.key();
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

        const ordered_json& module_node = it.value();
        const std::string mod_ctx = module_context(scope_context, module_name);
        if (!module_node.is_object()) {
            throw YamlParseException(mod_ctx + " definition must be a map.");
        }

        module_info.type_name = require_non_empty_field(module_node, "type", mod_ctx);
        reject_library_keys(module_node, mod_ctx);

        const ordered_json& inputs = member_or_null(module_node, "inputs");
        if (!is_absent(inputs)) {
            validate_port_sequence_shape(inputs, mod_ctx, "inputs");
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const ordered_json& input_node = inputs[i];
                const std::string input_ctx = mod_ctx + ", input[" + std::to_string(i) + "]";
                if (!input_node.is_object()) {
                    throw YamlParseException(input_ctx + " must be a map.");
                }

                const std::string input_name = require_non_empty_field(input_node, "name", input_ctx);
                const DataType input_type = parse_port_data_type(input_node, input_ctx);
                if (!module_info.input_ports.emplace(input_name, input_type).second) {
                    throw YamlParseException(mod_ctx + " has duplicate input port name '" + input_name + "'.");
                }

                const ordered_json& source_node = member_or_null(input_node, "source");
                if (!is_absent(source_node)) {
                    const std::string source_str = scalar_to_param_string("source", source_node);
                    const auto source_parts = parse_source(source_str);
                    module_info.source_references.push_back(
                        {input_name, input_type, source_str, source_parts.first, source_parts.second});
                }
            }
        }

        const ordered_json& outputs = member_or_null(module_node, "outputs");
        if (!is_absent(outputs)) {
            validate_port_sequence_shape(outputs, mod_ctx, "outputs");
            for (std::size_t i = 0; i < outputs.size(); ++i) {
                const ordered_json& output_node = outputs[i];
                const std::string output_ctx = mod_ctx + ", output[" + std::to_string(i) + "]";
                if (!output_node.is_object()) {
                    throw YamlParseException(output_ctx + " must be a map.");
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

void validate_sub_modules_schema(const ordered_json& sub_modules) {
    if (is_absent(sub_modules)) {
        return;
    }
    if (!sub_modules.is_array()) {
        throw YamlParseException("'sub_modules' must be a sequence.");
    }

    std::unordered_set<std::string> sub_pipeline_names;
    for (std::size_t i = 0; i < sub_modules.size(); ++i) {
        const ordered_json& sub_entry = sub_modules[i];
        const std::string sub_ctx = "sub_modules[" + std::to_string(i) + "]";
        if (!sub_entry.is_object()) {
            throw YamlParseException(sub_ctx + " must be a map.");
        }

        const std::string sub_name = require_non_empty_field(sub_entry, "name", sub_ctx);
        if (!sub_pipeline_names.insert(sub_name).second) {
            throw YamlParseException("Duplicate sub-pipeline name '" + sub_name + "'.");
        }

        validate_module_map(sub_entry, "Sub-pipeline '" + sub_name + "'", sub_ctx, {"name"});
    }
}

InputPort parse_input_port(const ordered_json& node, const std::string& context) {
    InputPort port{};
    const ordered_json& name_node = member_or_null(node, "name");
    if (!is_absent(name_node)) {
        port.name = scalar_to_param_string("name", name_node);
    }
    if (!is_absent(member_or_null(node, "type"))) {
        port.dt_type = parse_port_data_type(node, context);
    }
    const ordered_json& source_node = member_or_null(node, "source");
    if (!is_absent(source_node)) {
        auto src = parse_source(scalar_to_param_string("source", source_node));
        port.source_module_name = src.first;
        port.source_module_out_name = src.second;
    }
    return port;
}

OutputPort parse_output_port(const ordered_json& node, const std::string& context) {
    OutputPort port{};
    const ordered_json& name_node = member_or_null(node, "name");
    if (!is_absent(name_node)) {
        port.name = scalar_to_param_string("name", name_node);
    }
    if (!is_absent(member_or_null(node, "type"))) {
        port.dt_type = parse_port_data_type(node, context);
    }
    return port;
}

IBaseModuleDesc::PTR parse_module(const ordered_json& node, size_t parse_index, const std::string& module_name) {
    auto desc = IBaseModuleDesc::create();
    desc->parse_index = parse_index;
    desc->name = module_name;

    const ordered_json& type_node = member_or_null(node, "type");
    if (!is_absent(type_node)) {
        desc->type_name = scalar_to_param_string("type", type_node);
    }

    const ordered_json& device_node = member_or_null(node, "device");
    if (!is_absent(device_node)) {
        desc->device = scalar_to_param_string("device", device_node);
    }
    const ordered_json& description_node = member_or_null(node, "description");
    if (!is_absent(description_node)) {
        desc->description = scalar_to_param_string("description", description_node);
    }

    const ordered_json& inputs = member_or_null(node, "inputs");
    if (!is_absent(inputs) && inputs.is_array()) {
        std::size_t input_index = 0;
        for (const auto& input_node : inputs) {
            desc->inputs.push_back(parse_input_port(
                input_node, "Module '" + module_name + "', input[" + std::to_string(input_index++) + "]"));
        }
    }

    const ordered_json& outputs = member_or_null(node, "outputs");
    if (!is_absent(outputs) && outputs.is_array()) {
        std::size_t output_index = 0;
        for (const auto& output_node : outputs) {
            desc->outputs.push_back(parse_output_port(
                output_node, "Module '" + module_name + "', output[" + std::to_string(output_index++) + "]"));
        }
    }

    bool has_exec_mode_param = false;
    ExecutionMode param_exec_mode = ExecutionMode::INHERIT;

    const ordered_json& params = member_or_null(node, "params");
    if (!is_absent(params) && params.is_object()) {
        for (auto it = params.begin(); it != params.end(); ++it) {
            const std::string& key = it.key();
            if (key == "execution_mode") {
                has_exec_mode_param = true;
                try {
                    param_exec_mode = ExecutionModeConverter::fromString(
                        it.value().is_structured() ? std::string() : scalar_to_param_string(key, it.value()));
                } catch (const std::exception& ex) {
                    throw YamlParseException("Module '" + module_name + "' params.execution_mode: " + ex.what());
                }
            } else {
                desc->params[key] = it.value().is_structured() ? "[Complex Value]" : scalar_to_param_string(key, it.value());
            }
        }
    }

    if (has_exec_mode_param) {
        desc->execution_mode = param_exec_mode;
    }

    return desc;
}

// Rule G14: a pipeline config must never name dynamic libraries; extensions are loaded only by the host
// through ov::genai::add_extension().
void reject_library_keys(const ordered_json& node, const std::string& where) {
    if (!node.is_object()) {
        return;
    }
    for (const char* key : {"model_provider_paths", "plugin"}) {
        if (node.contains(key)) {
            throw YamlParseException("Key '" + std::string(key) + "' is not allowed in " + where +
                                     " (rule G14: pipeline config must not reference dynamic libraries; load "
                                     "extensions with ov::genai::add_extension()).");
        }
    }
}

void parse_global_context(const ordered_json& global_context, PipelineDesc::PTR& pipeline_desc) {
    if (is_absent(global_context)) {
        throw YamlParseException("'global_context' key not found.");
    }
    const ordered_json& model_type_node = member_or_null(global_context, "model_type");
    if (is_absent(model_type_node)) {
        throw YamlParseException("'model_type' key not found in 'global_context'.");
    }
    pipeline_desc->model_type = scalar_to_param_string("model_type", model_type_node);
    if (pipeline_desc->model_type.empty()) {
        throw YamlParseException("'global_context.model_type' must be non-empty.");
    }
    const ordered_json& execution_mode_node = member_or_null(global_context, "execution_mode");
    if (!is_absent(execution_mode_node)) {
        try {
            pipeline_desc->execution_mode =
                ExecutionModeConverter::fromString(scalar_to_param_string("execution_mode", execution_mode_node));
        } catch (const std::exception& ex) {
            throw YamlParseException(std::string("global_context.execution_mode: ") + ex.what());
        }
        if (pipeline_desc->execution_mode == ExecutionMode::INHERIT) {
            throw YamlParseException(
                "'global_context.execution_mode' does not allow 'inherit'. Use 'serial' or 'parallel'.");
        }
    }
}

void parse_main_pipeline(const ordered_json& pipeline_modules,
                         PipelineDesc::PTR& pipeline_desc,
                         const std::string& root_path = ".") {
    if (!pipeline_modules.is_object()) {
        return;
    }
    size_t idx = 0;
    for (auto it = pipeline_modules.begin(); it != pipeline_modules.end(); ++it, ++idx) {
        auto module_desc = parse_module(it.value(), idx, it.key());
        module_desc->model_type = pipeline_desc->model_type;
        module_desc->config_root_path = root_path;
        pipeline_desc->main_pipeline_desc[it.key()] = module_desc;
    }
}

void parse_sub_modules(const ordered_json& sub_modules,
                       PipelineDesc::PTR& pipeline_desc,
                       const std::string& root_path = ".") {
    if (!sub_modules.is_array()) {
        return;
    }
    std::unordered_set<std::string> sub_pipeline_names;
    for (std::size_t i = 0; i < sub_modules.size(); ++i) {
        const ordered_json& sub_entry = sub_modules[i];
        const std::string sub_ctx = "sub_modules[" + std::to_string(i) + "]";
        if (!sub_entry.is_object()) {
            throw YamlParseException(sub_ctx + " must be a map.");
        }
        const std::string sub_name = require_non_empty_field(sub_entry, "name", sub_ctx);
        if (!sub_pipeline_names.insert(sub_name).second) {
            throw YamlParseException("Duplicate sub-pipeline name '" + sub_name + "'.");
        }
        PipelineModulesDesc sub_desc;
        size_t idx = 0;
        for (auto it = sub_entry.begin(); it != sub_entry.end(); ++it) {
            if (it.key() == "name") {
                continue;
            }
            auto module_desc = parse_module(it.value(), idx++, it.key());
            module_desc->model_type = pipeline_desc->model_type;
            module_desc->config_root_path = root_path;
            sub_desc[it.key()] = module_desc;
        }
        pipeline_desc->sub_pipeline_descs.emplace_back(sub_name, sub_desc);
    }
}

}  // anonymous namespace

void validate_config_schema(const ordered_json& root) {
    // --- 1. global_context and model_type ---
    // (parse_global_context already throws YamlParseException for these; we re-check
    // here so validate_config_schema is callable independently and provides clear errors.)
    const ordered_json& global_context = member_or_null(root, "global_context");
    if (is_absent(global_context)) {
        throw YamlParseException("Missing required top-level key 'global_context'.");
    }
    if (is_absent(member_or_null(global_context, "model_type"))) {
        throw YamlParseException("Missing required key 'model_type' inside 'global_context'.");
    }
    if (scalar_to_param_string("model_type", member_or_null(global_context, "model_type")).empty()) {
        throw YamlParseException("'global_context.model_type' must be non-empty.");
    }
    reject_library_keys(root, "the top level of the pipeline config");
    reject_library_keys(global_context, "'global_context'");

    // --- 2. pipeline_modules ---
    validate_module_map(member_or_null(root, "pipeline_modules"), "", "pipeline_modules");
    validate_sub_modules_schema(member_or_null(root, "sub_modules"));
}

PipelineDesc::PTR load_config(const std::filesystem::path& cfg_path) {
    std::ifstream in(cfg_path, std::ios::binary);
    OPENVINO_ASSERT(in.good(), "Cannot open pipeline config '", cfg_path.string(), "'");
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string root_path =
        cfg_path.has_parent_path() ? cfg_path.parent_path().string() : std::filesystem::current_path().string();

    return load_config_from_string_with_root(ss.str(), root_path);
}

PipelineDesc::PTR load_config_from_string(const std::string& content) {
    return load_config_from_string_with_root(content, ".");
}

PipelineDesc::PTR load_config_from_string_with_root(const std::string& content, const std::string& root_path) {
    ordered_json config;
    try {
        config = ordered_json::parse(content);
    } catch (const ordered_json::exception& ex) {
        throw YamlParseException(std::string("pipeline config is not valid JSON: ") + ex.what());
    }
    return load_config_from_node(config, root_path);
}

PipelineDesc::PTR load_config_from_node(const ordered_json& node, const std::string& root_path) {
    if (node.is_null()) {
        throw YamlParseException("pipeline config AST is null");
    }

    ordered_json node_copy = node;
    json_cfg_auto_padding(node_copy);

    validate_config_schema(node_copy);

    auto pipeline_desc = PipelineDesc::create();
    parse_global_context(member_or_null(node_copy, "global_context"), pipeline_desc);
    parse_main_pipeline(member_or_null(node_copy, "pipeline_modules"), pipeline_desc, root_path);
    parse_sub_modules(member_or_null(node_copy, "sub_modules"), pipeline_desc, root_path);
    return pipeline_desc;
}

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
