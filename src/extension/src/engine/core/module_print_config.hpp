// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// ModuleRegistry — print_static_config infrastructure.
// Ported from openvino.genai/module_genai/module_print_config.hpp

#pragma once
#include "engine/core/logger.hpp"

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ov {
namespace pipeline {

class ModuleRegistry {
public:
    using ConfigFunc = std::function<void()>;

    static ModuleRegistry& getInstance();

    void add(const std::string& name, ConfigFunc func) { entries[name] = func; }

    std::vector<std::string> listAll() const {
        std::vector<std::string> names;
        for (auto const& [name, _] : entries)
            names.push_back(name);
        return names;
    }

    void printOne(const std::string& name) const {
        if (entries.count(name)) {
            PIPELINE_INFO("\n--- [" + name + " Configuration] ---");
            entries.at(name)();
        } else {
            PIPELINE_ERR("Module not found: " + name);
        }
    }

    void printAll() const {
        for (auto const& [name, _] : entries) {
            printOne(name);
        }
    }

private:
    std::map<std::string, ConfigFunc> entries;
    ModuleRegistry() = default;
};

#define REGISTER_MODULE_CONFIG(ClassName)                                               \
    static bool ClassName##_entry = []() {                                              \
        ModuleRegistry::getInstance().add(#ClassName, &ClassName::print_static_config); \
        return true;                                                                    \
    }();

}  // namespace pipeline
}  // namespace ov
