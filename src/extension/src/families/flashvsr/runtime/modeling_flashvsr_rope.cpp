// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_rope.hpp"

#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"

#include <openvino/core/except.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

int64_t rope_temporal_offset(int64_t cur_process_idx) {
    OPENVINO_ASSERT(cur_process_idx >= 0, "flashvsr rope: cur_process_idx must be >= 0");
    if (cur_process_idx == 0) {
        return 0;
    }
    return 4 + cur_process_idx * 2;
}

void check_rope_capacity(int64_t process_total_num, int64_t table_rows) {
    OPENVINO_ASSERT(process_total_num >= 1, "flashvsr rope: process_total_num must be >= 1");
    // The last chunk's slice ends exactly at the total latent frame count (`run_flashvsr_streaming_chunks`).
    const int64_t needed = rope_temporal_offset(process_total_num - 1) + kFlashvsrSteadyLatentFrames;
    OPENVINO_ASSERT(needed <= table_rows,
                    "flashvsr rope: the video needs ",
                    needed,
                    " temporal positions but rope_freqs has only ",
                    table_rows,
                    " rows; use a shorter video or re-export the model");
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
