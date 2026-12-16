// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Capability `DenoiserLoopModule`: turns the conditioning inputs into latents. Every model loads its network from
// `model_path`; the ports and params beyond that belong to the model's strategy.

#pragma once

#include "capabilities/module_registrar.hpp"

namespace ov {
namespace pipeline {

inline constexpr const char* kDenoiserLoopCapability = "DenoiserLoopModule";

void declare_denoiser_loop_capability(ModuleRegistrar& registrar);

}  // namespace pipeline
}  // namespace ov
