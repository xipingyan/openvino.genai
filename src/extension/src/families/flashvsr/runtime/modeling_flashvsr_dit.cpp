// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"

#include <algorithm>
#include <openvino/core/except.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

FlashvsrBlockGrid flashvsr_block_grid_from_patch_grid(int64_t h, int64_t w) {
    // `win = (2, 8, 8)`: `base_h = h // win[1]`, `base_w = w // win[2]`. The reference's
    // `window_size = win[0]*h*w // 128` is the same number by the `2/64 == 1/128` identity.
    FlashvsrBlockGrid grid;
    grid.base_h = h / kFlashvsrWinH;
    grid.base_w = w / kFlashvsrWinW;
    grid.one_len = grid.base_h * grid.base_w;
    OPENVINO_ASSERT(grid.one_len > 0,
                    "flashvsr_block_grid_from_patch_grid: patch grid ",
                    h,
                    "x",
                    w,
                    " yields one_len=0 (needs h >= ",
                    kFlashvsrWinH,
                    " and w >= ",
                    kFlashvsrWinW,
                    ", i.e. video dimensions >= 128)");
    return grid;
}

FlashvsrBlockGrid flashvsr_block_grid(int64_t video_height, int64_t video_width) {
    OPENVINO_ASSERT(video_height > 0 && video_width > 0,
                    "flashvsr_block_grid: video_height/video_width must be positive, got ",
                    video_height,
                    "x",
                    video_width);
    // `h = H // patch(16)`, `w = W // patch(16)`.
    return flashvsr_block_grid_from_patch_grid(video_height / kFlashvsrPatch, video_width / kFlashvsrPatch);
}

int64_t flashvsr_resolve_topk(double sparse_ratio, int64_t video_height, int64_t video_width) {
    OPENVINO_ASSERT(video_height > 0 && video_width > 0,
                    "flashvsr_resolve_topk: video_height/video_width must be positive");
    // `model_fn_wan_video`: square_num = one_len^2, topk_ratio = sparse_ratio*768*1280/(H*W),
    // topk = int(square_num*topk_ratio) - 1. `one_len` comes from `flashvsr_block_grid` so this
    // function cannot drift from the attention builder's own grid derivation.
    const FlashvsrBlockGrid grid = flashvsr_block_grid(video_height, video_width);
    const double square_num = static_cast<double>(grid.one_len) * static_cast<double>(grid.one_len);
    const double topk_ratio =
        sparse_ratio * 768.0 * 1280.0 / (static_cast<double>(video_height) * static_cast<double>(video_width));
    const int64_t topk = static_cast<int64_t>(square_num * topk_ratio) - 1;
    return std::max<int64_t>(topk, 1);
}

// Golden captures were taken at kv_len==3; the ring-buffer lowering below assumes it.
static_assert(flashvsr_required_kv_len() == 3,
              "FlashVSR golden captures were taken at kv_len==3; the ring-buffer lowering assumes it");

int64_t flashvsr_ring_buffer_write_slot(int64_t chunk_index, int64_t kv_len) {
    OPENVINO_ASSERT(chunk_index >= 0, "flashvsr_ring_buffer_write_slot: chunk_index must be >= 0");
    OPENVINO_ASSERT(kv_len > 0, "flashvsr_ring_buffer_write_slot: kv_len must be > 0");
    if (chunk_index == 0) {
        return 0;
    }
    return (chunk_index - 1) % kv_len;
}

int64_t flashvsr_ring_buffer_valid_slots(int64_t chunk_index, int64_t kv_len) {
    OPENVINO_ASSERT(chunk_index >= 0, "flashvsr_ring_buffer_valid_slots: chunk_index must be >= 0");
    OPENVINO_ASSERT(kv_len > 0, "flashvsr_ring_buffer_valid_slots: kv_len must be > 0");
    return chunk_index == 0 ? 0 : kv_len;
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
