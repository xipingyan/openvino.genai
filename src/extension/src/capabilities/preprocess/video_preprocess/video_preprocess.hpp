// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Capability `VideoPreprocessModule`: turns decoded video frames into the tensors a model consumes. Every model reads
// either `video` or `videos`; the outputs and params belong to the model's strategy.

#pragma once

#include "capabilities/module_registrar.hpp"

namespace ov {
namespace pipeline {

inline constexpr const char* kVideoPreprocessCapability = "VideoPreprocessModule";

void declare_video_preprocess_capability(ModuleRegistrar& registrar);

}  // namespace pipeline
}  // namespace ov
