// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/core/module_print_config.hpp"

namespace ov {
namespace pipeline {

ModuleRegistry& ModuleRegistry::getInstance() {
    static ModuleRegistry instance;
    return instance;
}

}  // namespace pipeline
}  // namespace ov
