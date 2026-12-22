// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/graph/ve1_ops.hpp"

#include <openvino/extension/dev/ops/ve1/block_sparse_attention_cache_write.hpp>
#include <openvino/extension/dev/ops/ve1/draft_block_mask.hpp>
#include <openvino/op/constant.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

ov::Output<ov::Node> create_ve1_draft_block_mask(const ov::Output<ov::Node>& q_windows,
                                                 const ov::Output<ov::Node>& k_ring_windows,
                                                 const ov::Output<ov::Node>& k_cur_windows,
                                                 const ov::Output<ov::Node>& local_mask,
                                                 const ov::Output<ov::Node>& topk,
                                                 const ov::Output<ov::Node>& valid_slots,
                                                 int64_t num_heads,
                                                 int64_t num_slots,
                                                 bool int8_cache,
                                                 bool key_cache_by_channel) {
    using DBM = ov::op::extension::ve1::DraftBlockMask;
    const char* layout = !int8_cache ? DBM::kLayoutUncompressed
                         : key_cache_by_channel ? DBM::kLayoutU8ByChannel
                                                : DBM::kLayoutU8ByToken;
    return std::make_shared<DBM>(q_windows,
                                 k_ring_windows,
                                 k_cur_windows,
                                 local_mask,
                                 topk,
                                 valid_slots,
                                 num_heads,
                                 num_slots,
                                 layout)
        ->output(0);
}

ov::Output<ov::Node> create_ve1_block_sparse_attention(const ov::Output<ov::Node>& query,
                                                       const ov::Output<ov::Node>& key_cache,
                                                       const ov::Output<ov::Node>& value_cache,
                                                       const ov::Output<ov::Node>& key_cur,
                                                       const ov::Output<ov::Node>& value_cur,
                                                       const ov::Output<ov::Node>& block_mask,
                                                       float scale,
                                                       const ov::Output<ov::Node>& write_indices,
                                                       int64_t block_size_q,
                                                       int64_t block_size_kv,
                                                       bool causal,
                                                       bool key_cache_by_channel) {
    auto scale_const = ov::op::v0::Constant::create(query.get_element_type(), ov::Shape{}, std::vector<float>{scale});
    return std::make_shared<ov::op::extension::ve1::BlockSparseAttentionWithCacheWrite>(query,
                                                                                        key_cache,
                                                                                        value_cache,
                                                                                        key_cur,
                                                                                        value_cur,
                                                                                        block_mask,
                                                                                        scale_const,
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
