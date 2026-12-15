// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "pipeline/engine/registry/module_factory.hpp"

namespace ov {
namespace pipeline {

/// Registers the task independent modules: ParameterModule, ResultModule, LoopModule.
void register_common_modules(ModuleFactory& factory);

}  // namespace pipeline
}  // namespace ov
