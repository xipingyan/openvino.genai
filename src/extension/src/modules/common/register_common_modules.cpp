// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "modules/common/register_common_modules.hpp"

#include "modules/common/io/md_io.hpp"
#include "modules/common/loop/loop_module.hpp"

namespace ov {
namespace pipeline {

void register_common_modules(ModuleFactory& factory) {
    register_module<ParameterModule>(factory, "ParameterModule");
    register_module<ResultModule>(factory, "ResultModule");
    register_module<LoopModule>(factory, "LoopModule");
}

}  // namespace pipeline
}  // namespace ov
