// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/graph/ve1_ops.hpp"

#include <openvino/core/except.hpp>
#include <openvino/runtime/extension/op_factory.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

constexpr int64_t kByTokenMetaWidth = 4;
constexpr int64_t kByChannelGroupSize = 16;

ov::Output<ov::Node> create_ve1_op(OpContext& ctx,
                                   const std::string& type,
                                   const ov::OutputVector& inputs,
                                   const ov::AnyMap& attributes) {
    const ov::Core* core = ctx.core();
    OPENVINO_ASSERT(core != nullptr, "ve1 ", type, ": the graph build has no ov::Core to create the operation with");
    try {
        return ov::create_op(*core, type, "ve1", inputs, attributes).at(0);
    } catch (const ov::Exception& e) {
        OPENVINO_THROW("cannot create the ve1 operation ",
                       type,
                       ": ",
                       e.what(),
                       " (the OpenVINO runtime extension libopenvino_runtime_extension.so must be loaded in the Core: "
                       "pass --extension with its path)");
    }
}

}  // namespace

ov::Output<ov::Node> create_ve1_draft_block_mask(OpContext& ctx,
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
                                                 bool key_cache_by_channel) {
    return create_ve1_op(
        ctx,
        "DraftBlockMask",
        {q_windows, k_ring_windows, k_cur_windows, local_mask, seqlen, topk, valid_slots},
        // `seqlen`/`topk` are the runtime inputs; -1 is the "not a constant" sentinel of the operation.
        {{"num_heads", num_heads},
         {"seqlen", int64_t{-1}},
         {"topk", int64_t{-1}},
         {"num_slots", num_slots},
         {"batch_size", batch_size},
         {"key_cache_by_channel", key_cache_by_channel}});
}

ov::Output<ov::Node> create_ve1_block_sparse_attention(OpContext& ctx,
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
                                                       bool key_cache_by_channel) {
    return create_ve1_op(ctx,
                         "BlockSparseAttention",
                         {query, key_cache, value_cache, key_cur, value_cur, block_mask, write_indices},
                         {{"causal", causal},
                          {"block_size_q", block_size_q},
                          {"block_size_kv", block_size_kv},
                          {"write_to_cache", true},
                          {"key_cache_by_channel", key_cache_by_channel}});
}

int64_t ve1_packed_cache_last_dim(int64_t head_dim, bool compressed, bool by_channel) {
    if (!compressed) {
        return head_dim;
    }
    return by_channel ? head_dim + head_dim * kByTokenMetaWidth / kByChannelGroupSize : head_dim + kByTokenMetaWidth;
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
