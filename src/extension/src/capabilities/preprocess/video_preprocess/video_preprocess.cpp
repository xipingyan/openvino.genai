// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/preprocess/video_preprocess/video_preprocess.hpp"

namespace ov {
namespace pipeline {

void declare_video_preprocess_capability(ModuleRegistrar& registrar) {
    ModuleSpec spec(kVideoPreprocessCapability, "video_preprocessor");
    spec.add_input("video",
                   {DataType::OVTensor},
                   true,
                   "video frames [F, H, W, 3] u8",
                   "ParentModuleName.OutputPortName");
    spec.add_input("videos", {DataType::VecOVTensor}, true, "exactly one video", "ParentModuleName.OutputPortName");
    registrar.declare_capability(std::move(spec));
}

}  // namespace pipeline
}  // namespace ov
