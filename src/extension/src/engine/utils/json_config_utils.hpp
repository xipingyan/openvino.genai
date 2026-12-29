// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Pipeline configuration utilities for the JSON native DAG engine.
// Simplified port from openvino.genai/module_genai/utils/yaml_utils.hpp

#pragma once

#include "engine/schema/module_desc.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>
#include <utility>

namespace ov {
namespace pipeline {
namespace utils {

/// Parse "module_name.output_name" source strings.
std::pair<std::string, std::string> parse_source(const std::string& source);

/// The config AST type used end to end: nlohmann::ordered_json keeps the declaration order of
/// 'pipeline_modules', which parse_index is derived from, so the engine's stable topological order follows document
/// order (a plain nlohmann::json sorts object keys, which is also what literal-key ctor init lists do).
using ordered_json = nlohmann::ordered_json;

/// Validate the structural schema of a parsed pipeline config (ordered_json AST).
///
/// Checks (in order):
///   1. 'global_context' key exists and contains 'model_type'.
///   2. Each entry in 'pipeline_modules' has a 'type' field.
///   3. Each input port has a 'name' field; if a 'source' field is present, it must be in
///      '<module_name>.<port_name>' format with both segments non-empty.
///   4. Each output port has a 'name' field.
///   5. Every present 'source' field references a module name that exists in 'pipeline_modules'.
///
/// @throws YamlParseException with a descriptive message on any violation.
void validate_config_schema(const ordered_json& root);

/// Load a pipeline descriptor from a JSON pipeline config file.
PipelineDesc::PTR load_config(const std::filesystem::path& cfg_path);

/// Load a pipeline descriptor from a JSON config string.
PipelineDesc::PTR load_config_from_string(const std::string& content);

/// Load a pipeline descriptor from a JSON config string, resolving relative model paths against root_path.
PipelineDesc::PTR load_config_from_string_with_root(const std::string& content, const std::string& root_path);

/// Load a pipeline descriptor from a pre-built JSON AST object.
/// @param node  An ordered_json object holding the pipeline configuration.
/// @param root_path  Optional root path for resolving relative model paths.
///                   Defaults to "." (current directory).
PipelineDesc::PTR load_config_from_node(const ordered_json& node, const std::string& root_path = ".");

/// Render a scalar JSON value as the string form module params carry (bool/int/double/string).
/// @throws YamlParseException for null, arrays and objects.
std::string scalar_to_param_string(const std::string& key, const ordered_json& value);

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
