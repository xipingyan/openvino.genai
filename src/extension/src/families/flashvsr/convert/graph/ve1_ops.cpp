// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/graph/ve1_ops.hpp"

#include <openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp>
#include <openvino/extension/dev/ops/ve1/draft_block_mask.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

ov::Output<ov::Node> create_ve1_draft_block_mask(const ov::Output<ov::Node>& q_windows,
                                                 const ov::Output<ov::Node>& k_ring_windows,
                                                 const ov::Output<ov::Node>& k_cur_windows,
                                                 const ov::Output<ov::Node>& local_mask,
                                                 const ov::Output<ov::Node>& seqlen,
                                                 const ov::Output<ov::Node>& topk,
                                                 const ov::Output<ov::Node>& valid_slots,
                                                 int64_t num_heads,
                                                 int64_t num_slots,
                                                 int64_t batch_size,
                                                 bool key_cache_by_channel) {
    return std::make_shared<ov::op::extension::ve1::DraftBlockMask>(q_windows,
                                                                    k_ring_windows,
                                                                    k_cur_windows,
                                                                    local_mask,
                                                                    seqlen,
                                                                    topk,
                                                                    valid_slots,
                                                                    num_heads,
                                                                    num_slots,
                                                                    batch_size,
                                                                    key_cache_by_channel)
        ->output(0);
}

ov::Output<ov::Node> create_ve1_block_sparse_attention(const ov::Output<ov::Node>& query,
                                                       const ov::Output<ov::Node>& key_cache,
                                                       const ov::Output<ov::Node>& value_cache,
                                                       const ov::Output<ov::Node>& key_cur,
                                                       const ov::Output<ov::Node>& value_cur,
                                                       const ov::Output<ov::Node>& block_mask,
                                                       const ov::Output<ov::Node>& write_indices,
                                                       int64_t block_size_q,
                                                       int64_t block_size_kv,
                                                       bool causal,
                                                       bool key_cache_by_channel) {
    return std::make_shared<ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite>(query,
                                                                                        key_cache,
                                                                                        value_cache,
                                                                                        key_cur,
                                                                                        value_cur,
                                                                                        block_mask,
                                                                                        write_indices,
                                                                                        block_size_q,
                                                                                        block_size_kv,
                                                                                        causal,
                                                                                        key_cache_by_channel)
        ->output(0);
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
