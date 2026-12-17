// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>

#include "openvino/runtime/core.hpp"

#include "families/flashvsr/convert/flashvsr_export_plan.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// Converts the original FlashVSR v1.1 checkpoint in `model_dir` into the model bundle in `output_dir` (the IRs of the
/// plan, config.json, tcdecoder_layers.json, rope_freqs.f32.safetensors and the pipeline*.yaml templates), with the
/// modeling code of this extension. The IR operations (ve1) are created with ov::create_op on the host Core: the OpenVINO
/// runtime extension must be loaded. Weights are built, saved and released one IR at a time.
void run_flashvsr_conversion(const FlashvsrExportPlan& plan,
                             ov::Core& core,
                             const std::filesystem::path& model_dir,
                             const std::filesystem::path& output_dir);

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
