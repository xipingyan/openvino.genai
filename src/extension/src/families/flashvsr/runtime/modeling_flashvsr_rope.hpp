// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Runtime subset of the FlashVSR RoPE header: only the host-side temporal-offset schedule and the
// capacity check against the temporal table a bundle carries.
// The RoPE graph builders live in the converter.

#pragma once

#include "modeling/visibility.hpp"

#include <cstdint>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Rows of the temporal (f) RoPE tables written by the converter; matches upstream
// `precompute_freqs_cis(end=1024)`.
inline constexpr int64_t kFlashvsrRopeTableRows = 1024;

// The general N-chunk RoPE temporal-offset formula as a pure function of the streaming loop's
// `cur_process_idx`: 0 for the first/warm-up chunk (`f=6`), `4 + cur_process_idx * 2` for every later
// steady-state chunk (`f=2`). Matches `diffsynth/pipelines/flashvsr_tiny.py:529`; do not pin it to a
// constant 4 (an earlier revision did, which degraded multi-chunk quality).
OV_PIPELINE_MODELING_API int64_t rope_temporal_offset(int64_t cur_process_idx);

// Throws if a run of `process_total_num` chunks would slice past a temporal table of `table_rows` rows
// (chunk `i` reads `[rope_temporal_offset(i), rope_temporal_offset(i) + flashvsr_chunk_latent_frames(i))`).
OV_PIPELINE_MODELING_API void check_rope_capacity(int64_t process_total_num, int64_t table_rows);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
