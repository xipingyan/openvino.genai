// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "families/flashvsr/runtime/modeling_flashvsr_config.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// The flashvsr family's legal-shape contract, shared by
// `lq_proj_in`/`dit`/`tc_decoder` so all three roles reject an illegal dynamic-shape request with
// the same actionable, axis-naming error message instead of failing separately (or silently) deep
// inside graph construction. This is validation ONLY -- it does not itself make any graph dynamic
// (that is D2/D3's job); it exists so D2/D3's dynamic `Parameter` construction has one place to
// call before building, and so a caller with an out-of-contract request (e.g. `yaml_pipeline_
// sample`'s CLI, or a future non-`tiny` config) gets a clear rejection rather than an assert deep
// in `ops::reshape`/`window_partition`.
//
// Any field left at its default `0` is treated as "not specified by this caller" and skipped --
// e.g. `lq_proj_in`'s builder does not know `num_frames`/`latent_frames` at Parameter-construction
// time, while the streaming runtime (D4) validates those against the same contract once it knows
// them. `batch`/`video_height`/`video_width` are always checked (every role has them).
struct OV_PIPELINE_MODELING_API FlashvsrLegalShapeInputs {
    int64_t batch = 1;
    int64_t video_height = 0;
    int64_t video_width = 0;
    int64_t num_frames = 0;     // `F`, pixel-frame count entering the streaming schedule (0 = not checked)
    int64_t latent_frames = 0;  // `f`, per-DiT-call latent frame count -- 6 (first chunk) or 2 (steady state)
    int64_t kv_len = 0;         // windowed KV-cache carry depth (config-driven constant, stays 3)
};

// Validates `in` against the legal-shape contract:
//   - batch stays 1 (reference asserts batch 1 throughout -- never faked).
//   - `video_height`/`video_width`: dynamic, but must be a positive multiple of `size_multiple`
//     (128, matching `samples/config_yaml/flashvsr_v1_1_tiny/config.yaml`'s `video_preprocess.
//     size_multiple`); the derived VAE-latent grid (`video_height/16`, `video_width/16`) must also
//     be divisible by `cfg.window_attention.win`'s height/width (8, 8) and `cfg.dit.patch_size`'s
//     height/width (2, 2) -- both implied by the 128 check for this model's real config, but
//     re-derived from `cfg` (not hardcoded) so a future config change stays validated correctly.
//   - `num_frames` (if > 0): `F % 4 == 1` (`$TORCH flashvsr_tiny_long.py:324-325`) and
//     `flashvsr_process_total_num(F) >= 1`.
//   - `latent_frames` (if > 0): exactly 6 or 2 -- the two graph variants this family compiles.
//   - `kv_len` (if > 0): stays exactly 3 -- a config-driven constant, never a free runtime shape.
//
// Throws `ov::Exception` (via `OPENVINO_ASSERT`) naming the exact axis, the offending value, and
// the violated rule on any failure; never silently pads/rounds/truncates.
OV_PIPELINE_MODELING_API void validate_flashvsr_legal_shape(const FlashvsrConfig& cfg,
                                                            const FlashvsrLegalShapeInputs& in);

// `process_total_num = (num_frames - 1) / 8 - 2` (`_pipeline_driver.py::run_streaming`'s loop
// bound / `$TORCH flashvsr_tiny.py`'s derivation) -- the number of steady-state streaming chunks
// (`cur_process_idx` in `[1, process_total_num]`) a clip of `num_frames` pixel frames requires.
// Exposed here (rather than duplicated in D4's streaming-runtime rewrite) so both the validation
// contract and the loop that walks it share exactly one formula. `num_frames` must be > 0.
OV_PIPELINE_MODELING_API int64_t flashvsr_process_total_num(int64_t num_frames);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
