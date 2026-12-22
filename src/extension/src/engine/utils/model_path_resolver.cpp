// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/utils/model_path_resolver.hpp"

#include "pipeline/engine/core/exceptions.hpp"

#include "engine/core/logger.hpp"

#include <algorithm>
#include <cctype>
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

#ifdef _WIN32
/// ASCII lower-cased copy, used for the case-insensitive path component comparison on Windows.
std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}
#endif

/// Drops a trailing separator left by lexically_normal() ("a/b/" stays "a/b/").
///
/// fs::path keeps a trailing empty filename element, and it also takes part in the component-wise comparison below: the
/// model directory from a config spelled "./m/" would otherwise compare as {".", "m", ""} and reject every asset
/// "<abs>/m/x.xml", which normalizes to a path without that element. The leading "/" of a POSIX root and the root of a
/// drive such as "C:/" both have no filename yet, so they are kept: only a separator after a real component goes.
fs::path strip_trailing_separators(fs::path p) {
    while (!p.empty() && !p.has_filename() && p.has_parent_path() && p != p.root_path()) {
        p = p.parent_path();
    }
    return p;
}

/// Canonical base for confinement checks: the absolute, lexically normal form of a root.
///
/// absolute() adds the process working directory of a relative root, so a model directory passed as "my_model" and a
/// configured absolute "/work/my_model" compare equal after lexical normalization on both sides. A trailing separator is
/// removed on both sides (see strip_trailing_separators) so that a directory-style root still matches its contents.
fs::path confined_root(const fs::path& root) {
    std::error_code ec;
    const fs::path absolute = fs::absolute(root, ec);
    return strip_trailing_separators((ec ? root : absolute).lexically_normal());
}

/// True when `candidate` lies inside the `root` subtree (the root itself included).
///
/// Both sides are lexically normalized, so "a/./b/../c" is compared as "a/c". ../.. components that survive
/// normalization ("a/../../etc/passwd") stay in the path and therefore never match the root prefix. The comparison is
/// whole-component based, which keeps "/models2/x" from being accepted under "/models"; on Windows the comparison is
/// case-insensitive because the filesystem is.
bool is_within(const fs::path& candidate, const fs::path& root) {
    const fs::path target = strip_trailing_separators(confined_root(candidate));
    fs::path base = strip_trailing_separators(confined_root(root));
    auto base_it = base.begin();
    for (auto target_it = target.begin(); target_it != target.end(); ++target_it, ++base_it) {
        if (base_it == base.end()) {
            return true;
        }
        const fs::path base_part = *base_it;
        const fs::path target_part = *target_it;
#ifdef _WIN32
        if (lower_ascii(base_part.string()) != lower_ascii(target_part.string())) {
            return false;
        }
#else
        if (base_part != target_part) {
            return false;
        }
#endif
    }
    return base_it == base.end();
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

/// Path confinement of a *model* asset: the value must stay inside the model directory.
///
/// Absolute values and values whose lexically_normal() form leaves desc.config_root_path via ".." are rejected. The check
/// is purely lexical, so it holds before any filesystem access and for paths that do not exist yet.
void check_confinement(const IBaseModuleDesc& desc, const std::string& param_name, const std::string& raw) {
    const fs::path normalized = normalize_configured_path(raw);
    if (is_rooted(normalized)) {
        throw PipelineException(prefix(desc) + "'" + param_name + "' = '" + raw +
                                "' is an absolute path; a model asset must be inside the model directory '" +
                                desc.config_root_path.string() + "'");
    }
    if (!is_within(desc.config_root_path / normalized, desc.config_root_path)) {
        throw PipelineException(prefix(desc) + "'" + param_name + "' = '" + raw +
                                "' escapes the model directory '" + desc.config_root_path.string() +
                                "' and was rejected");
    }
}

/// Core resolution ladder shared by the required and optional entry points. `confine_to_model_root`
/// selects the model path strictness: a model asset must stay inside the config/model directory,
/// while a user media path keeps the legacy "YAML directory, then process working directory" ladder.
fs::path resolve_configured_value(const IBaseModuleDesc& desc,
                                  const std::string& param_name,
                                  const std::string& raw,
                                  bool confine_to_model_root) {
    const fs::path normalized = normalize_configured_path(raw);
    CandidateTrail trail;

    // Candidate 1 -- relative to the directory that holds the pipeline config (the model directory).
    //
    // A rooted value ("/models/a.xml", "C:/models/a.xml") is inside the model bundle only when it is literally under the
    // configured directory, which the confined-model check below enforces; the legacy ladder anchored it by stripping
    // the root instead, which silently reinterpreted an absolute path as bundle relative.
    if (!is_rooted(normalized)) {
        const fs::path candidate = (desc.config_root_path / normalized).lexically_normal();
        if (trail.exists(candidate)) {
            log_resolution(desc, param_name, raw, "config directory", candidate);
            return candidate;
        }
    }

    // Model assets never fall back to the process working directory: a relative value that the model directory does not
    // contain is a broken bundle, and resolving it against wherever the process was started would make the result
    // depend on the launch directory. Media paths keep the legacy behaviour below.
    if (confine_to_model_root) {
        throw PipelineException(prefix(desc) + "'" + param_name + "' = '" + raw +
                                "' does not resolve to an existing path inside the model directory '" +
                                desc.config_root_path.string() + "'; tried: " + trail.to_string());
    }

    // Candidate 2 -- the value exactly as configured; a relative value follows the process working directory.
    // Reported by the trail at PIPELINE_DEBUG, but deliberately without a PIPELINE_INFO line: this is the unchanged
    // default inherited from get_full_path().
    auto try_as_configured = [&]() -> std::optional<fs::path> {
        if (trail.exists(normalized)) {
            return normalized;
        }
        return std::nullopt;
    };

    // Media paths put the config/YAML directory (candidate 1 above) BEFORE the process working directory: a media file
    // is almost always authored relative to the pipeline YAML that references it, and resolving the working-directory
    // candidate first would make resolution depend on the launch directory -- a file that happens to exist at the same
    // relative path under wherever the process was started would silently shadow the intended YAML-relative file.
    if (auto found = try_as_configured()) {
        return *found;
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
    // Reject absolute values and ".." escapes before touching the filesystem, so a hostile pipeline config can never
    // reach outside the model bundle.
    check_confinement(desc, param_name, *raw);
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
    check_confinement(desc, param_name, *raw);
    return resolve_configured_value(desc, param_name, *raw, true);
}

}  // namespace ov::pipeline::utils
