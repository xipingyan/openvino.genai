// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include <openvino/core/node.hpp>

#include "modeling/visibility.hpp"

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

/// `ve1::DraftBlockMask`, dual-source with runtime `seqlen`/`topk`/`valid_slots` inputs.
OV_PIPELINE_MODELING_API ov::Output<ov::Node> create_ve1_draft_block_mask(const ov::Output<ov::Node>& q_windows,
                                                                         const ov::Output<ov::Node>& k_ring_windows,
                                                                         const ov::Output<ov::Node>& k_cur_windows,
                                                                         const ov::Output<ov::Node>& local_mask,
                                                                         const ov::Output<ov::Node>& seqlen,
                                                                         const ov::Output<ov::Node>& topk,
                                                                         const ov::Output<ov::Node>& valid_slots,
                                                                         int64_t num_heads,
                                                                         int64_t num_slots,
                                                                         int64_t batch_size,
                                                                         bool key_cache_by_channel);

/// `ve1::BlockSparseAttentionWithCacheWrite`: dual-source attention that writes key_cur / value_cur into the
/// (INOUT) caches at `write_indices`.
OV_PIPELINE_MODELING_API ov::Output<ov::Node> create_ve1_block_sparse_attention(
    const ov::Output<ov::Node>& query,
    const ov::Output<ov::Node>& key_cache,
    const ov::Output<ov::Node>& value_cache,
    const ov::Output<ov::Node>& key_cur,
    const ov::Output<ov::Node>& value_cur,
    const ov::Output<ov::Node>& block_mask,
    const ov::Output<ov::Node>& write_indices,
    int64_t block_size_q,
    int64_t block_size_kv,
    bool causal,
    bool key_cache_by_channel);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
