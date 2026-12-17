// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include "modeling/ops/context.hpp"
#include "modeling/visibility.hpp"

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// The FlashVSR attention operations (BlockSparseAttention, DraftBlockMask) belong to the `ve1` operation set of the
// OpenVINO runtime extension. They are created with ov::create_op on the Core of the graph build
// (`OpContext::core()`), so this library depends on OpenVINO only, not on the extension library.

/// `ve1::DraftBlockMask`, dual-source with runtime `seqlen`/`topk`/`valid_slots` inputs.
OV_PIPELINE_MODELING_API ov::Output<ov::Node> create_ve1_draft_block_mask(OpContext& ctx,
                                                                         const ov::Output<ov::Node>& q_windows,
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

/// `ve1::BlockSparseAttention`, dual-source with write-back of the current K/V into the caches.
OV_PIPELINE_MODELING_API ov::Output<ov::Node> create_ve1_block_sparse_attention(
    OpContext& ctx,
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

/// Last dimension of the (compressed) KV cache of BlockSparseAttention (`ve1::BlockSparseAttention::
/// get_packed_cache_last_dim`): BY_TOKEN appends 4 packed scale/zero-point elements, BY_CHANNEL appends 4 per group of
/// 16 head elements. Must stay equal to the operation, which validates the cache shape against it.
OV_PIPELINE_MODELING_API int64_t ve1_packed_cache_last_dim(int64_t head_dim, bool compressed, bool by_channel);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
