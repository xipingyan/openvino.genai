// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "capabilities/module_registrar.hpp"

namespace ov {
namespace pipeline {

/// Declares every capability core ships. Call before any family registers its specializations.
void register_builtin_capabilities(ModuleRegistrar& registrar);

}  // namespace pipeline
}  // namespace ov
