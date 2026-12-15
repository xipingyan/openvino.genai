// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/utils/model_path_resolver.hpp"

#include "pipeline/engine/core/exceptions.hpp"

#include "engine/core/logger.hpp"

#include <cstdlib>
#include <string>
#include <system_error>
#include <vector>

namespace ov::pipeline::utils {

namespace {

namespace fs = std::filesystem;

/// Message/log prefix shared by everything this file emits, e.g.
/// "Module [text_encoder, type TextEncoderModule] ".
std::string prefix(const IBaseModuleDesc& desc) {
    return desc.get_module_name_and_type();
}

/// Non-throwing fs::exists().
///
/// The throwing overload raises std::filesystem::filesystem_error on a permissions or IO
/// failure, which would escape this resolver as a non-project exception type. A candidate
/// that cannot be inspected is treated as "does not exist" so resolution simply moves on.
bool path_exists(const fs::path& p) {
    std::error_code ec;
    return fs::exists(p, ec);
}

/// Non-throwing fs::is_directory(), for the same reason as path_exists().
bool path_is_directory(const fs::path& p) {
    std::error_code ec;
    return fs::is_directory(p, ec);
}

/// Collapses "." / ".." and drops a trailing separator.
///
/// lexically_normal() keeps a trailing separator ("a/b/c/" stays "a/b/c/"), and
/// fs::path("a/b/c/") != fs::path("a/b/c"). Directory-style model paths are common and the
/// resolved value is routinely appended to by callers, so the separator is removed here to
/// keep the returned path canonical.
fs::path normalize_configured_path(const std::string& raw) {
    fs::path normalized = fs::path(raw).lexically_normal();
    if (!normalized.has_filename() && normalized.has_relative_path()) {
        normalized = normalized.parent_path();
    }
    return normalized;
}

/// True for a path that is rooted at some filesystem root, whether or not it also carries a
/// drive/root name.
///
/// fs::path::is_absolute()/is_relative() are platform-dependent for a POSIX-style leading-slash
/// path such as "/models/openvino_model.xml": on Windows that path has a root-directory but no
/// root-name, so is_absolute() reports false and is_relative() reports true, even though the
/// value is clearly not meant to be joined onto another directory like a plain relative name.
/// Config values are frequently authored on Linux (containers, shared YAML) and resolved on
/// Windows, so the "is this rooted" check below must not depend on root-name being present.
bool is_rooted(const fs::path& p) {
    return p.has_root_directory();
}

/// Reads $PIPELINE_MODEL_ROOT. Returns an empty path when the variable is unset or empty.
///
/// A variable that *is* set but does not name an existing directory is a configuration
/// error: silently ignoring it would send every model down the config-directory rule and
/// surface as a confusing "path not found" much later. The variable is read on every call
/// so tests and long-lived hosts observe changes.
fs::path model_root_from_env(const IBaseModuleDesc& desc) {
    const char* value = std::getenv(MODEL_ROOT_ENV_VAR);
    if (value == nullptr || *value == '\0') {
        return {};
    }
    const fs::path root = fs::path(value).lexically_normal();
    if (!path_is_directory(root)) {
        throw PipelineException(prefix(desc) + MODEL_ROOT_ENV_VAR + " is set to '" + value +
                                "', which is not an existing directory");
    }
    return root;
}

/// Accumulates the candidates that were tried so the failure message can list them, and
/// reports every attempt through PIPELINE_DEBUG.
class CandidateTrail {
public:
    bool exists(const fs::path& candidate) {
        const bool found = path_exists(candidate);
        PIPELINE_DEBUG("path candidate '%s' -> %s", candidate.string().c_str(), found ? "found" : "missing");
        m_attempted.push_back(candidate.string());
        return found;
    }

    std::string to_string() const {
        std::string joined;
        for (const auto& entry : m_attempted) {
            if (!joined.empty()) {
                joined += ", ";
            }
            joined += "'" + entry + "'";
        }
        return joined;
    }

private:
    std::vector<std::string> m_attempted;
};

void log_resolution(const IBaseModuleDesc& desc,
                    const std::string& param_name,
                    const std::string& raw,
                    const char* rule,
                    const fs::path& resolved) {
    PIPELINE_INFO("%s'%s' = '%s' resolved via %s -> '%s'",
                  prefix(desc).c_str(),
                  param_name.c_str(),
                  raw.c_str(),
                  rule,
                  resolved.string().c_str());
}

/// Reads a parameter without resolving it. Returns nullopt when absent or empty.
std::optional<std::string> raw_param_value(const IBaseModuleDesc& desc, const std::string& param_name) {
    const auto it = desc.params.find(param_name);
    if (it == desc.params.end() || it->second.empty()) {
        return std::nullopt;
    }
    return it->second;
}

/// Core resolution ladder shared by the required and optional entry points. `use_model_root` also
/// selects the candidate order between "process working directory" and "config/YAML directory"
/// (see the two candidates below) -- it already distinguishes model paths from media paths at
/// every other call site, so it doubles as that switch rather than adding a second bool.
fs::path resolve_configured_value(const IBaseModuleDesc& desc,
                                  const std::string& param_name,
                                  const std::string& raw,
                                  bool use_model_root) {
    const fs::path normalized = normalize_configured_path(raw);
    const fs::path model_root = use_model_root ? model_root_from_env(desc) : fs::path{};
    CandidateTrail trail;

    // Candidate 1 -- $PIPELINE_MODEL_ROOT takes priority whenever it is set.
    //
    // relative_path() strips any root ("/models/a.xml" -> "models/a.xml", "C:/models/a.xml"
    // -> "models/a.xml"), which serves two purposes: it re-anchors a value authored on another
    // machine under the root, and it avoids operator/'s rule that a rooted right-hand side
    // replaces the left-hand side entirely.
    if (!model_root.empty()) {
        const fs::path candidate = (model_root / normalized.relative_path()).lexically_normal();
        if (trail.exists(candidate)) {
            log_resolution(desc, param_name, raw, MODEL_ROOT_ENV_VAR, candidate);
            return candidate;
        }
    }

    // Candidate: the value exactly as configured; a relative value follows the process working
    // directory. Reported by the trail at PIPELINE_DEBUG, but deliberately without a
    // PIPELINE_INFO line: this is the unchanged default inherited from get_full_path().
    auto try_as_configured = [&]() -> std::optional<fs::path> {
        if (trail.exists(normalized)) {
            return normalized;
        }
        return std::nullopt;
    };

    // Candidate: relative to the directory that holds the pipeline YAML.
    auto try_config_directory = [&]() -> std::optional<fs::path> {
        if (!is_rooted(normalized)) {
            const fs::path candidate = (desc.config_root_path / normalized).lexically_normal();
            if (trail.exists(candidate)) {
                log_resolution(desc, param_name, raw, "config directory", candidate);
                return candidate;
            }
        }
        return std::nullopt;
    };

    // Media paths (use_model_root == false) put the config/YAML directory BEFORE the process
    // working directory: a media file is almost always authored relative to the pipeline YAML
    // that references it, and resolving the working-directory candidate first would make
    // resolution depend on the launch directory -- a file that happens to exist at the same
    // relative path under wherever the process was started would silently shadow the intended
    // YAML-relative file, breaking reproducibility across launch locations. Model paths keep the
    // original working-directory-first order (`resolve_model_path`'s own behavior, unaffected).
    if (use_model_root) {
        if (auto found = try_as_configured()) {
            return *found;
        }
        if (auto found = try_config_directory()) {
            return *found;
        }
    } else {
        if (auto found = try_config_directory()) {
            return *found;
        }
        if (auto found = try_as_configured()) {
            return *found;
        }
    }

    throw PipelineException(prefix(desc) + "'" + param_name + "' = '" + raw +
                            "' could not be resolved to an existing path; tried: " + trail.to_string());
}

}  // namespace

fs::path resolve_model_path(const IBaseModuleDesc& desc, const std::string& param_name) {
    const auto raw = raw_param_value(desc, param_name);
    if (!raw.has_value()) {
        throw PipelineException(prefix(desc) + "'" + param_name + "' param is required and must be non-empty");
    }
    return resolve_configured_value(desc, param_name, *raw, true);
}

fs::path resolve_media_path(const IBaseModuleDesc& desc, const std::string& param_name) {
    const auto raw = raw_param_value(desc, param_name);
    if (!raw.has_value()) {
        throw PipelineException(prefix(desc) + "'" + param_name + "' param is required and must be non-empty");
    }
    return resolve_configured_value(desc, param_name, *raw, false);
}

std::optional<fs::path> resolve_optional_model_path(const IBaseModuleDesc& desc, const std::string& param_name) {
    const auto raw = raw_param_value(desc, param_name);
    if (!raw.has_value()) {
        return std::nullopt;
    }
    return resolve_configured_value(desc, param_name, *raw, true);
}

}  // namespace ov::pipeline::utils
