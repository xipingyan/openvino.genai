// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Capability `VAEDecoderModule`: decodes latents into pixels. Every model reads the latents it is wired to and loads
// its decoder from `model_path`; the ports and params beyond that belong to the model's strategy.

#pragma once

#include "capabilities/module_registrar.hpp"

namespace ov {
namespace pipeline {

inline constexpr const char* kVaeDecoderCapability = "VAEDecoderModule";

void declare_vae_decoder_capability(ModuleRegistrar& registrar);

}  // namespace pipeline
}  // namespace ov
