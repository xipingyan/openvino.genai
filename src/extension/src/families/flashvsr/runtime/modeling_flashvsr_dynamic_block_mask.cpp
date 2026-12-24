// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_dynamic_block_mask.hpp"

#include "modeling/ops/ops.hpp"

#include <openvino/core/except.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

std::vector<uint8_t> compute_flashvsr_local_block_mask_base(int64_t base_h, int64_t base_w, int64_t local_range) {
    const int64_t base_n = base_h * base_w;
    OPENVINO_ASSERT(base_n > 0, "flashvsr dit: base_h*base_w must be > 0");
    const int64_t win_half = local_range / 2;

    std::vector<int64_t> r_all(static_cast<size_t>(base_n));
    std::vector<int64_t> c_all(static_cast<size_t>(base_n));
    for (int64_t i = 0; i < base_n; ++i) {
        r_all[static_cast<size_t>(i)] = i / base_w;
        c_all[static_cast<size_t>(i)] = i % base_w;
    }

    std::vector<uint8_t> base_mask(static_cast<size_t>(base_n * base_n));
    for (int64_t a = 0; a < base_n; ++a) {
        int64_t start_r = r_all[static_cast<size_t>(a)] - win_half;
        int64_t end_r = start_r + local_range - 1;
        int64_t start_c = c_all[static_cast<size_t>(a)] - win_half;
        int64_t end_c = start_c + local_range - 1;
        for (int64_t b = 0; b < base_n; ++b) {
            bool in_row = r_all[static_cast<size_t>(b)] >= start_r && r_all[static_cast<size_t>(b)] <= end_r;
            bool in_col = c_all[static_cast<size_t>(b)] >= start_c && c_all[static_cast<size_t>(b)] <= end_c;
            base_mask[static_cast<size_t>(a * base_n + b)] = (in_row && in_col) ? 1 : 0;
        }
    }
    return base_mask;
}

std::vector<float> compute_flashvsr_local_block_mask(const FlashvsrLocalBlockMaskShape& shape) {
    const int64_t base_h = shape.base_h;
    const int64_t base_w = shape.base_w;
    const int64_t n_q_blocks = shape.n_q_blocks;
    const int64_t n_kv_blocks = shape.n_kv_blocks;
    const int64_t base_n = base_h * base_w;
    OPENVINO_ASSERT(n_q_blocks % base_n == 0 && n_kv_blocks % base_n == 0,
                    "flashvsr dit: q/kv block counts must be multiples of base_h*base_w");

    std::vector<uint8_t> base_mask = compute_flashvsr_local_block_mask_base(base_h, base_w, shape.local_range);

    std::vector<float> full(static_cast<size_t>(n_q_blocks * n_kv_blocks));
    for (int64_t qi = 0; qi < n_q_blocks; ++qi) {
        int64_t a = qi % base_n;
        for (int64_t ki = 0; ki < n_kv_blocks; ++ki) {
            int64_t b = ki % base_n;
            full[static_cast<size_t>(qi * n_kv_blocks + ki)] =
                base_mask[static_cast<size_t>(a * base_n + b)] ? 0.0f : -1.0e9f;
        }
    }
    return full;
}

Tensor make_flashvsr_local_block_mask_constant(OpContext* op_ctx, const FlashvsrLocalBlockMaskShape& shape) {
    std::vector<float> full = compute_flashvsr_local_block_mask(shape);
    ov::Tensor raw(ov::element::f32,
                   ov::Shape{1, 1, static_cast<size_t>(shape.n_q_blocks), static_cast<size_t>(shape.n_kv_blocks)});
    std::copy(full.begin(), full.end(), raw.data<float>());
    return ops::constant(raw, op_ctx);
}

ov::Tensor make_flashvsr_local_block_mask_tensor(const FlashvsrLocalBlockMaskShape& shape) {
    std::vector<float> full = compute_flashvsr_local_block_mask(shape);
    ov::Tensor raw(ov::element::f32,
                   ov::Shape{1, 1, static_cast<size_t>(shape.n_q_blocks), static_cast<size_t>(shape.n_kv_blocks)});
    std::copy(full.begin(), full.end(), raw.data<float>());
    return raw;
}

ov::Tensor make_flashvsr_local_block_mask_base_tensor(int64_t base_h, int64_t base_w, int64_t local_range) {
    std::vector<uint8_t> base_mask = compute_flashvsr_local_block_mask_base(base_h, base_w, local_range);
    const size_t hw = static_cast<size_t>(base_h * base_w);
    ov::Tensor raw(ov::element::u8, ov::Shape{hw, hw});
    std::copy(base_mask.begin(), base_mask.end(), raw.data<uint8_t>());
    return raw;
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
