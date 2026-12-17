// Copyright (C) 2026 Intel Corporation

#pragma once

#include "modeling/ops/op_policy.hpp"
#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace ops {
namespace llm {

OV_PIPELINE_MODELING_API std::pair<Tensor, Tensor> rope_cos_sin(const Tensor& positions,
                                                                int32_t head_dim,
                                                                float rope_theta,
                                                                const OpPolicy* policy = nullptr);
OV_PIPELINE_MODELING_API Tensor apply_rope(const Tensor& x,
                                           const Tensor& cos,
                                           const Tensor& sin,
                                           int32_t rotary_ndims,
                                           const OpPolicy* policy = nullptr,
                                           int32_t head_size = -1);
OV_PIPELINE_MODELING_API Tensor apply_rope_interleave(
    const Tensor& x, const Tensor& cos, const Tensor& sin, int32_t head_dim, const OpPolicy* policy = nullptr);
Tensor rope_tail(const Tensor& cos_or_sin, const Tensor& q);
OV_PIPELINE_MODELING_API Tensor repeat_kv(const Tensor& x, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim);
OV_PIPELINE_MODELING_API Tensor causal_mask_from_seq_len(const Tensor& seq_len);
OV_PIPELINE_MODELING_API Tensor sliding_window_causal_mask_from_seq_len(const Tensor& seq_len, int64_t sliding_window);
Tensor causal_mask(const Tensor& scores);
// Build causal mask that works with KV cache: Q shape [batch, heads, q_len, head_dim],
// K shape [batch, heads, kv_len, head_dim]. Returns mask [batch, 1, q_len, kv_len].
// For decode step: q_len=1, mask allows attending to all cached + current positions.
OV_PIPELINE_MODELING_API Tensor build_kv_causal_mask(const Tensor& q, const Tensor& k);
// Build causal mask with attention_mask integration for NPU/NPUW compatibility.
// attention_mask: [batch, kv_len] where 1=attend, 0=mask (padding).
// The attention_mask is incorporated into the causal mask to handle padding correctly.
OV_PIPELINE_MODELING_API Tensor build_kv_causal_mask_with_attention(const Tensor& q,
                                                                    const Tensor& k,
                                                                    const Tensor& attention_mask);
// Build the same causal+padding mask shape as build_kv_causal_mask_with_attention(), but from q_len and attention_mask.
// q_len should be scalar or shape [1], and attention_mask is [batch, kv_len].
Tensor build_kv_causal_mask_with_attention_from_q_len(const Tensor& q_len, const Tensor& attention_mask);
// Helpers for handling qk_head_dim != v_head_dim in SDPA.
Tensor pad_to_head_dim(const Tensor& x, int32_t head_dim, int32_t target_head_dim);
Tensor slice_to_head_dim(const Tensor& x, int32_t head_dim, int32_t target_head_dim);
OV_PIPELINE_MODELING_API Tensor vlsdpa(const Tensor& q,
                                       const Tensor& k,
                                       const Tensor& v,
                                       const Tensor& cu_seq_lens,
                                       const std::vector<int64_t>& order_q = {},
                                       const std::vector<int64_t>& order_k = {},
                                       const std::vector<int64_t>& order_v = {},
                                       const std::vector<int64_t>& order_out = {});
OV_PIPELINE_MODELING_API Tensor sdpa(const Tensor& q,
                                     const Tensor& k,
                                     const Tensor& v,
                                     float scale,
                                     int64_t softmax_axis,
                                     const Tensor* mask = nullptr,
                                     bool causal = false,
                                     const OpPolicy* policy = nullptr);

}  // namespace llm
}  // namespace ops
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
