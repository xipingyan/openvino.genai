// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/generation/denoiser_loop/denoiser_loop.hpp"
#include "capabilities/generation/vae_decoder/vae_decoder.hpp"
#include "capabilities/module_registrar.hpp"
#include "capabilities/preprocess/video_preprocess/video_preprocess.hpp"
#include "families/flashvsr/strategies/denoiser_loop/flashvsr_denoiser_loop.hpp"
#include "families/flashvsr/strategies/vae_decoder/flashvsr_vae_decoder.hpp"
#include "families/flashvsr/strategies/video_preprocess/flashvsr_video_preprocess.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

void register_flashvsr(ov::pipeline::ModuleRegistrar& registrar) {
    using namespace ov::pipeline;
    registrar.add_specialization<flashvsr::FlashvsrVideoPreprocess>(kVideoPreprocessCapability);
    registrar.add_specialization<flashvsr::FlashvsrDenoiserLoop>(kDenoiserLoopCapability);
    registrar.add_specialization<flashvsr::FlashvsrVaeDecoder>(kVaeDecoderCapability);
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
