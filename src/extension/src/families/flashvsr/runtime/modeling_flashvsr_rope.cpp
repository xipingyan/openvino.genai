// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_rope.hpp"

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

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
