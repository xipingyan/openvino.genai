// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Runtime subset of the FlashVSR `tc_decoder` modeling header: IO names / rt_info keys only.
// The graph builders live in the converter.

#pragma once

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Parameter/result tensor names for the `tc_decoder` role's two graph variants.
struct FlashvsrTcDecoderIO {
    static constexpr const char* kLatentsChunk = "latents_chunk";
    static constexpr const char* kCondVideo = "cond_video";
    static constexpr const char* kFrames = "frames";
    // Per-recurrent-op mem state, exposed by the STEADY-STATE graph as stateful `Variable`s whose
    // `variable_id` is "mem_state.<slot>" (slot = index into `FlashvsrTcDecoderConfig::mem_state_indices`).
    static constexpr const char* kMemStateVariablePrefix = "mem_state.";
    // Pre-stateful bundles exposed the same state as `mem_state_in.<slot>` Parameters; kept only so the
    // runtime facade can detect such a bundle and ask for a re-export.
    static constexpr const char* kLegacyMemStateInPrefix = "mem_state_in.";
    // `mem_state_out.<slot>` `Result`s, still produced by the FIRST-CALL graph variant.
    static constexpr const char* kMemStateOutPrefix = "mem_state_out.";

    // `ov::Model` rt_info path holding the per-mem-slot spatial scale `mem_h / latent_h` as a
    // comma-separated list in slot order (e.g. "1,1,1,2,2,2,4,4,4").
    static constexpr const char* kRtInfoNamespace = "flashvsr_tc_decoder";
    static constexpr const char* kRtInfoMemStateSpatialScale = "mem_state_spatial_scale";
    // `ov::Model` rt_info path holding `FlashvsrTcDecoderConfig::frames_to_trim` as a decimal string.
    static constexpr const char* kRtInfoFramesToTrim = "frames_to_trim";
};

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
