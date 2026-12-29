// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/register_capabilities.hpp"

#include "capabilities/generation/denoiser_loop/denoiser_loop.hpp"
#include "capabilities/generation/vae_decoder/vae_decoder.hpp"
#include "capabilities/preprocess/video_preprocess/video_preprocess.hpp"

namespace ov {
namespace pipeline {

void register_builtin_capabilities(ModuleRegistrar& registrar) {
    declare_video_preprocess_capability(registrar);
    declare_denoiser_loop_capability(registrar);
    declare_vae_decoder_capability(registrar);
}

}  // namespace pipeline
}  // namespace ov
