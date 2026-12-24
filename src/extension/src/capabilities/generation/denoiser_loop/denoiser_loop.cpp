// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/generation/denoiser_loop/denoiser_loop.hpp"

namespace ov {
namespace pipeline {

void declare_denoiser_loop_capability(ModuleRegistrar& registrar) {
    ModuleSpec spec(kDenoiserLoopCapability, "denoiser_loop");
    spec.add_param("model_path", "model", false, "Path to the model file or directory containing the model");
    registrar.declare_capability(std::move(spec));
}

}  // namespace pipeline
}  // namespace ov
