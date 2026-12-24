// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/register_capabilities.hpp"

namespace ov {
namespace pipeline {

// Core ships no capability yet: families that need one declare it from their own register function.
void register_builtin_capabilities(ModuleRegistrar&) {}

}  // namespace pipeline
}  // namespace ov
