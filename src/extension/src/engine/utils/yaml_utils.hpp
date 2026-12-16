// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// YAML pipeline configuration utilities.
// Simplified port from openvino.genai/module_genai/utils/yaml_utils.hpp

#pragma once

#include "engine/schema/module_desc.hpp"

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <string>
#include <utility>

namespace ov {
namespace pipeline {
namespace utils {

/// Parse "module_name.output_name" source strings.
std::pair<std::string, std::string> parse_source(const std::string& source);

/// Validate the structural schema of a parsed YAML pipeline config.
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
void validate_yaml_schema(const YAML::Node& root);

/// Load a pipeline descriptor from a YAML file.
PipelineDesc::PTR load_config(const std::filesystem::path& cfg_path);

/// Load a pipeline descriptor from a YAML string.
PipelineDesc::PTR load_config_from_string(const std::string& content);

/// Load a pipeline descriptor from a pre-built YAML::Node object.
/// @param node  A YAML::Node containing the pipeline configuration.
/// @param root_path  Optional root path for resolving relative model paths.
///                   Defaults to "." (current directory).
PipelineDesc::PTR load_config_from_node(const YAML::Node& node, const std::string& root_path = ".");

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
