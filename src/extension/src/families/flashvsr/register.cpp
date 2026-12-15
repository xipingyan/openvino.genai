// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/modules/denoiser_loop_module.hpp"
#include "families/flashvsr/modules/vae_decoder_module.hpp"
#include "families/flashvsr/modules/video_preprocess_module.hpp"
#include "pipeline/engine/registry/module_factory.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

void register_flashvsr(ov::pipeline::ModuleFactory& factory) {
    ov::pipeline::register_module<ov::pipeline::flashvsr::VideoPreprocessModule>(factory, "VideoPreprocessModule");
    ov::pipeline::register_module<ov::pipeline::flashvsr::DenoiserLoopModule>(factory, "DenoiserLoopModule");
    ov::pipeline::register_module<ov::pipeline::flashvsr::VAEDecoderModule>(factory, "VAEDecoderModule");
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
