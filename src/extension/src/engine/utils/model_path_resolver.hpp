// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Unified resolution of path-like module parameters: model assets stay strictly inside the
// model directory; user media keeps the YAML/CWD fallback.
//
// Modules historically used four different ad-hoc patterns to read the same kind of
// parameter (params.find() + PIPELINE_ERR, params.find() + OPENVINO_ASSERT, params.at(),
// and IBaseModule::get_param() -- the last of which silently skipped the YAML-directory
// join). These helpers are the single entry point that replaces all of them.
//
// The parameter name is an argument, so a module that takes several model paths
// resolves each of them through the same call.

#pragma once

#include "pipeline/engine/schema/module_desc.hpp"

#include <filesystem>
#include <optional>
#include <string>

namespace ov::pipeline::utils {

/// @brief Resolves a required model asset parameter inside the model directory.
///
/// Let @c C be @c desc.config_root_path (the model directory holding the pipeline config) and
/// @c N the configured value after normalization. @c N must be relative and must stay inside
/// @c C: an absolute value is rejected, and a value whose @c lexically_normal() form escapes
/// @c C with @c ".." is rejected. Both checks are purely lexical, so they are enforced before
/// any filesystem access. The only candidate is @c C/N, which must exist.
///
/// There is no process-working-directory fallback and no environment override: resolution of a
/// model asset must not depend on where the process was started or on ambient variables.
///
/// The candidate is reported through PIPELINE_DEBUG and PIPELINE_INFO (naming the "config
/// directory" rule).
///
/// @param desc        Module descriptor supplying @c params and @c config_root_path.
/// @param param_name  Parameter to look up, e.g. "model_path" or "decode_model_path".
/// @return An existing path (file or directory) inside @c desc.config_root_path.
/// @throws PipelineException if the parameter is missing/empty, if it is absolute, if it escapes
///         the model directory, or if @c C/N does not exist.
std::filesystem::path resolve_model_path(const IBaseModuleDesc& desc, const std::string& param_name);

/// @brief Resolves a required user-media file or directory without path confinement.
///
/// An existing absolute path is used as is. For a relative path, the pipeline YAML
/// directory takes precedence, then the process working directory.
/// @throws PipelineException when the parameter is absent/empty or neither candidate exists.
std::filesystem::path resolve_media_path(const IBaseModuleDesc& desc, const std::string& param_name);

/// @brief Same as resolve_model_path(), but tolerates an absent or empty parameter.
///
/// @return @c std::nullopt when the parameter is not present or is an empty string.
/// @throws PipelineException when the parameter *is* configured but cannot be resolved --
///         a configured path that does not exist is a configuration error, not an opt-out.
std::optional<std::filesystem::path> resolve_optional_model_path(const IBaseModuleDesc& desc,
                                                                 const std::string& param_name);

}  // namespace ov::pipeline::utils
