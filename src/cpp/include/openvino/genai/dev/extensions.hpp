// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include "openvino/core/extension.hpp"
#include "openvino/genai/visibility.hpp"

namespace ov {
namespace genai {
namespace dev {

/**
 * @brief Experimental. Loads an extension library explicitly (process wide). The library may be an OpenVINO runtime
 * extension, a GenAI extension or both; the Runtime extension a GenAI extension links against is registered
 * automatically. Calling it again with the same path is a no-op. Throws ov::Exception and registers no GenAI
 * capability if the library is rejected; like every loaded library it stays mapped until the process exits.
 * The `ov::genai::extensions(...)` property of the pipelines goes through this function too.
 */
OPENVINO_GENAI_EXPORTS void add_extension(const std::filesystem::path& library_path);

/** @brief Experimental. Adds an ov::Extension object to the OpenVINO Core used by GenAI pipelines. */
OPENVINO_GENAI_EXPORTS void add_extension(const std::shared_ptr<ov::Extension>& extension);

/** @brief Experimental. Adds ov::Extension objects to the OpenVINO Core used by GenAI pipelines. */
OPENVINO_GENAI_EXPORTS void add_extension(const std::vector<std::shared_ptr<ov::Extension>>& extensions);

}  // namespace dev
}  // namespace genai
}  // namespace ov
