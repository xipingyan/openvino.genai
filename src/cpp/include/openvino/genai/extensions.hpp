// Copyright (C) 2023-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/genai/visibility.hpp"

namespace ov {
namespace genai {

using ExtensionList = std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>;

/**
 * @brief Wrap paths and Extensions into an ov::AnyMap-compatible pair that can be passed to pipeline constructors
 * like LLMPipeline or VLMPipeline. Core-compatible extensions are registered with OpenVINO Core before model loading.
 * When a pipeline uses the GGUF frontend, extensions are also registered on each frontend used for conversion.
 * C++ and Python callers may pass library paths or created `ov::Extension` objects.
 * GGUF extensions are forwarded by LLMPipeline, ContinuousBatchingPipeline and VLMPipeline when the GGUF frontend
 * is used; the `LEGACY` reader ignores them.
 */
template <typename T,
          typename = std::enable_if_t<
              std::is_same_v<std::decay_t<T>,
                             std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>>>>
std::pair<std::string, ov::Any> extensions(T&& vector) {
    return {"extensions", ov::Any(std::forward<T>(vector))};
}

/**
 * @brief A helper allowing a vector of paths instead of explicit std::variant.
 *
 * The following code is an example usage showing how to pass extensions to pipeline constructors
 *
 * @code
 * ov::AnyMap properties = {ov::genai::extensions(std::vector<std::filesystem::path>{"path1", "path2"})};
 * ov::genai::ContinuousBatchingPipeline pipe(models_path, scheduler_config, device, properties);
 * @endcode
 */
inline std::pair<std::string, ov::Any> extensions(const std::vector<std::filesystem::path>& paths) {
    return extensions(
        std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>{paths.begin(), paths.end()});
}

/**
 * @brief A helper allowing a vector of ov::Extension pointers instead of explicit std::variant.
 */
inline std::pair<std::string, ov::Any> extensions(const std::vector<std::shared_ptr<ov::Extension>>& extension_list) {
    return extensions(
        std::vector<std::variant<std::filesystem::path, std::shared_ptr<ov::Extension>>>{extension_list.begin(),
                                                                                         extension_list.end()});
}

/**
 * @brief Loads an extension library explicitly. The library may be an OpenVINO runtime extension, a GenAI extension
 * or both; GenAI extensions become available to ov::genai::GenericPipeline. Calling it again with the same path is a
 * no-op. Throws ov::Exception and leaves no state behind if the library is rejected.
 */
OPENVINO_GENAI_EXPORTS void add_extension(const std::filesystem::path& library_path);

/** @brief Adds an ov::Extension object to the OpenVINO Core used by GenAI pipelines. */
OPENVINO_GENAI_EXPORTS void add_extension(const std::shared_ptr<ov::Extension>& extension);

/** @brief Adds ov::Extension objects to the OpenVINO Core used by GenAI pipelines. */
OPENVINO_GENAI_EXPORTS void add_extension(const std::vector<std::shared_ptr<ov::Extension>>& extensions);

/**
 * @brief Converts a checkpoint with the GenAI extension (loaded with add_extension()) that declares `model_type` (the
 * top level `model_type` of its config.json). Used by `genai-cli export --extension`.
 * @param options genai-cli export options the user set, keyed by long name with '_' (e.g. `weight_format`); canonical
 * values only. The extension throws for options it does not support, before it reads any weight.
 * @param dry_run only validate the options and describe the result: nothing is read or written.
 * @return the conversion report (`submodels`: written IRs with their weight compression, `ov_extensions`: the loaded
 * libraries that are OpenVINO runtime extensions), or std::nullopt if no loaded extension declares `model_type`: the
 * caller then converts the model itself.
 */
OPENVINO_GENAI_EXPORTS std::optional<ov::AnyMap> export_model_with_extensions(
    const std::string& model_type,
    const std::filesystem::path& model_dir,
    const std::filesystem::path& output_dir,
    const ov::AnyMap& options = {},
    bool dry_run = false);

}  // namespace genai
}  // namespace ov
