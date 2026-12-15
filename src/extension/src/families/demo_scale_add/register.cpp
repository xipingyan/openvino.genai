// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/demo_scale_add/modules/scale_add_module.hpp"
#include "pipeline/engine/registry/module_factory.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

void register_demo_scale_add(ov::pipeline::ModuleFactory& factory) {
    ov::pipeline::register_module<ov::pipeline::demo::ScaleAddModule>(factory, "ScaleAddModule");
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
