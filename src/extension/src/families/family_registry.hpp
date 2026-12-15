// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <vector>

#include "pipeline/engine/registry/module_factory.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// One model family compiled into the extension. Rows come from families.yaml (see cmake/families.cmake).
struct FamilyDescriptor {
    std::string name;
    std::vector<std::string> tasks;
    void (*register_modules)(ov::pipeline::ModuleFactory&);
};

/// Generated from families.yaml at configure time.
const std::vector<FamilyDescriptor>& builtin_families();

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
