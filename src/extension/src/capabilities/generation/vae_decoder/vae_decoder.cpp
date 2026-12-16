// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/generation/vae_decoder/vae_decoder.hpp"

namespace ov {
namespace pipeline {

void declare_vae_decoder_capability(ModuleRegistrar& registrar) {
    ModuleSpec spec(kVaeDecoderCapability, "vae_decoder");
    spec.add_param("model_path", "model");
    registrar.declare_capability(std::move(spec));
}

}  // namespace pipeline
}  // namespace ov
