// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/module_registrar.hpp"
#include "families/demo_scale_add/modules/scale_add_module.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

void register_demo_scale_add(ov::pipeline::ModuleRegistrar& registrar) {
    registrar.add_module<ov::pipeline::demo::ScaleAddModule>("ScaleAddModule");
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
