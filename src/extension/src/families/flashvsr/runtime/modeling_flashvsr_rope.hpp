// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Runtime subset of the FlashVSR RoPE header: only the host-side temporal-offset schedule.
// The RoPE graph builders live in the converter.

#pragma once

#include "modeling/visibility.hpp"

#include <cstdint>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// The general N-chunk RoPE temporal-offset formula as a pure function of the streaming loop's
// `cur_process_idx`: 0 for the first/warm-up chunk (`f=6`), `4 + cur_process_idx * 2` for every later
// steady-state chunk (`f=2`). Matches `diffsynth/pipelines/flashvsr_tiny.py:529`; do not pin it to a
// constant 4 (an earlier revision did, which degraded multi-chunk quality).
OV_PIPELINE_MODELING_API int64_t rope_temporal_offset(int64_t cur_process_idx);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
