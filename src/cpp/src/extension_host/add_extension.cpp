// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/genai/extensions.hpp"

#include "extension_host/extension_registry.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {

void add_extension(const std::filesystem::path& library_path) {
    detail::ExtensionRegistry::instance().add_library(library_path);
}

void add_extension(const std::shared_ptr<ov::Extension>& extension) {
    utils::singleton_core().add_extension(extension);
}

void add_extension(const std::vector<std::shared_ptr<ov::Extension>>& extensions) {
    utils::singleton_core().add_extension(extensions);
}

}  // namespace genai
}  // namespace ov
