// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Runtime subset of the FlashVSR `lq_proj_in` modeling header: IO names and the fixed geometry
// constants the modules use to size the conv2 state. The graph builder lives in the converter.

#pragma once

#include <cstdint>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Parameter/result tensor names for the `lq_proj_in` role's single graph.
struct FlashvsrLqProjInIO {
    static constexpr const char* kVideoClip = "video_clip";
    // `ov::op::util::Variable` id (an `InferRequest::query_state()` name), NOT a graph port.
    static constexpr const char* kCacheConv2State = "cache_conv2";
    // Per-layer outputs are named "lq_latents.<i>" (i in [0, layer_num)).
    static constexpr const char* kLqLatentsPrefix = "lq_latents.";
};

// Fixed geometry constants of `Causal_LQ4x_Proj` (the reference hardcodes them).
struct FlashvsrLqProjIn {
    static constexpr int32_t kPixelShuffleFf = 1;
    static constexpr int32_t kPixelShuffleHh = 16;
    static constexpr int32_t kPixelShuffleWw = 16;
    static constexpr int32_t kHiddenDim1 = 2048;
    static constexpr int32_t kHiddenDim2 = 3072;
    static constexpr int32_t kCacheT = 2;  // `CACHE_T` in utils.py
    // `CausalConv3d(..., (4, 3, 3), stride=(2, 1, 1), padding=(1, 1, 1))` -- both convs.
    static constexpr int32_t kConvKernelT = 4;
    static constexpr int32_t kConvKernelHw = 3;
    // `video_clip`'s temporal extent: the 4 frames of this call's clip plus the 2 preceding source frames.
    static constexpr int32_t kInputFrames = kCacheT + 4;
};

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
