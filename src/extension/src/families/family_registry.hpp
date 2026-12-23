// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/runtime/core.hpp"

namespace ov::pipeline {
class ModuleRegistrar;
}

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// One model family compiled into the extension. Rows come from families.yaml (see cmake/families.cmake).
struct FamilyDescriptor {
    std::string name;
    std::vector<std::string> tasks;
    void (*register_family)(ov::pipeline::ModuleRegistrar&);
    /// `model_type` values (config.json) of the checkpoints the family's converter converts; empty without one.
    std::vector<std::string> model_types;
    /// Converts a checkpoint of one of `model_types` (see extension_sdk::IModelExporter::export_model), nullptr: no converter.
    ov::AnyMap (*export_model)(ov::Core& core, const ov::AnyMap& request);
};

/// Generated from families.yaml at configure time.
const std::vector<FamilyDescriptor>& builtin_families();

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
