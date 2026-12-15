// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Unified resolution of path-like module parameters: model assets may be
// relocated by PIPELINE_MODEL_ROOT; user media keeps the YAML/CWD fallback only.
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

/// Name of the environment variable that overrides where models are looked up.
constexpr const char* MODEL_ROOT_ENV_VAR = "PIPELINE_MODEL_ROOT";

/// @brief Resolves a required path-like module parameter to an existing filesystem path.
///
/// Let @c R be the directory named by @c $PIPELINE_MODEL_ROOT (when set and non-empty),
/// @c C be @c desc.config_root_path (the directory holding the pipeline YAML) and @c N the
/// configured value after normalization. Candidates are tried in this order and the first
/// existing one wins:
///
///   1. @c R/N -- only when @c $PIPELINE_MODEL_ROOT is set; any root in @c N is stripped
///                first, so a value authored elsewhere is re-anchored under @c R;
///   2. @c N   -- the value exactly as configured; a relative value follows the process
///                working directory (legacy behaviour);
///   3. @c C/N -- relative to the config directory, only when @c N is not rooted
///                (legacy @c get_full_path()).
///
/// Every candidate keeps the configured directory structure intact -- the resolver never
/// falls back to matching on the file name alone, so two parameters can never silently
/// collapse onto the same file. When nothing matches, resolution fails and the exception
/// lists every path that was tried.
///
/// A *validly set* @c $PIPELINE_MODEL_ROOT only *prepends* candidate 1, so it can never
/// invalidate a configuration that already resolved without it. An *invalid* one -- set but not
/// naming an existing directory -- is a hard error for every module: it is rejected before any
/// candidate is tried, including for a module whose own path never needed the root.
///
/// Every candidate is reported through PIPELINE_DEBUG. Candidates 1 and 3 additionally emit a
/// PIPELINE_INFO line naming the rule that was applied. Candidate 2 does not, so a relative
/// value matched against the process working directory is visible at PIPELINE_DEBUG only.
///
/// @param desc        Module descriptor supplying @c params and @c config_root_path.
/// @param param_name  Parameter to look up, e.g. "model_path" or "decode_model_path".
/// @return An existing path (file or directory).
/// @throws PipelineException if the parameter is missing/empty, if @c $PIPELINE_MODEL_ROOT is
///         set to something that is not an existing directory, or if no candidate exists (the
///         message lists every attempted path).
std::filesystem::path resolve_model_path(const IBaseModuleDesc& desc, const std::string& param_name);

/// @brief Resolves a required user-media file or directory without model-root relocation.
///
/// An existing absolute path is used as is. For a relative path, the pipeline YAML
/// directory takes precedence, then the process working directory.
/// $PIPELINE_MODEL_ROOT is never read, even when it points to an invalid directory.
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
