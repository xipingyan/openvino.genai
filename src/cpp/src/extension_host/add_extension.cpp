// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/genai/dev/extension_export.hpp"
#include "openvino/genai/dev/extensions.hpp"

#include "extension_host/extension_registry.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {
namespace dev {

void add_extension(const std::filesystem::path& library_path) {
    detail::ExtensionRegistry::instance().add_library(library_path);
}

void add_extension(const std::shared_ptr<ov::Extension>& extension) {
    utils::singleton_core().add_extension(extension);
}

void add_extension(const std::vector<std::shared_ptr<ov::Extension>>& extensions) {
    utils::singleton_core().add_extension(extensions);
}

std::optional<ov::AnyMap> export_model_with_extensions(const std::string& model_type,
                                                       const std::filesystem::path& model_dir,
                                                       const std::filesystem::path& output_dir,
                                                       const ov::AnyMap& options,
                                                       bool dry_run) {
    return detail::ExtensionRegistry::instance().export_model(model_type, model_dir, output_dir, options, dry_run);
}

std::vector<std::string> declared_model_types() {
    return detail::ExtensionRegistry::instance().declared_model_types();
}

}  // namespace dev
}  // namespace genai
}  // namespace ov
