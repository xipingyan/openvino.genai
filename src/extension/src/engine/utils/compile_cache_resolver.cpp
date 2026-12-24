// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/utils/compile_cache_resolver.hpp"

#include "openvino/runtime/properties.hpp"

#include <filesystem>

namespace ov {
namespace pipeline {
namespace utils {

ov::AnyMap with_cache_dir_property(const IBaseModuleDesc& desc, ov::AnyMap properties) {
    const auto it = desc.params.find("cache_dir");
    if (it == desc.params.end() || it->second.empty()) {
        return properties;
    }
    std::filesystem::path dir(it->second);
    if (dir.is_relative()) {
        dir = (desc.config_root_path / dir).lexically_normal();
    }
    properties[ov::cache_dir.name()] = dir.string();
    return properties;
}

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
