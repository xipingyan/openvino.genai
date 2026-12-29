// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Isolated legacy front-end: a .yaml pipeline config is parsed by yaml-cpp and converted to the JSON AST the core DAG
// engine consumes. This is the ONLY translation unit (with its .cpp) allowed to reference yaml-cpp: it is compiled and
// linked only when GENAI_EXT_WITH_LEGACY_YAML=ON (see CMakeLists.txt), the core engine never sees it.

#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>
#include <string>

namespace ov::pipeline::ext {

/// Parse a .yaml pipeline config into the JSON AST of the JSON native engine.
///
/// Scalars are resolved exactly as PyYAML's SafeLoader resolves them (YAML 1.1 implicit resolvers; this is what
/// tools/yaml_to_json.py relies on), so the legacy AST equals yaml.safe_load() value for value and type for type:
/// null -> null, bool -> bool, integer -> int64, float -> double, everything else -> string. Mapping keys keep their
/// document order, so the engine's parse_index (declaration order) is preserved.
///
/// Rule G14 Fail-Fast: 'model_provider_paths' / 'plugin' are rejected here, exactly as the JSON core rejects them.
///
/// @throws ov::pipeline::YamlParseException when the text is not a valid YAML mapping or declares a forbidden key.
/// Mapping keys keep document order (nlohmann::ordered_json): the engine derives parse_index, and therefore its stable
/// topological order, from declaration order.
nlohmann::ordered_json parse_legacy_yaml(const std::string& text, const std::string& where);

/// Same as parse_legacy_yaml(), for a file on disk.
nlohmann::ordered_json load_legacy_yaml_file(const std::filesystem::path& path);

}  // namespace ov::pipeline::ext
