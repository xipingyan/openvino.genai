// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/graph/modeling_flashvsr_attention_mask.hpp"

#include "modeling/ops/ops.hpp"
#include "modeling/ops/shape.hpp"

#include <algorithm>
#include <openvino/core/except.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/greater.hpp>
#include <openvino/op/minimum.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/squeeze.hpp>
#include <openvino/op/subtract.hpp>
#include <openvino/op/topk.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

// `pooled_scores`' static `[1, nheads, ...]` leading axes; both must be static for either variant
// below (only the two BLOCK-count axes may be dynamic).
int64_t static_num_heads(const Tensor& pooled_scores) {
    const auto& ps = pooled_scores.output().get_partial_shape();
    OPENVINO_ASSERT(ps.rank().is_static() && ps.rank().get_length() == 4,
                    "flashvsr block attention mask: pooled_scores must be rank-4 [1,nheads,n_q,n_kv]");
    OPENVINO_ASSERT(ps[1].is_static(), "flashvsr block attention mask: pooled_scores' nheads axis must be static");
    return ps[1].get_length();
}

}  // namespace

Tensor build_flashvsr_block_attention_mask(const Tensor& pooled_scores,
                                           const Tensor& local_mask,
                                           int64_t seqlen,
                                           int64_t topk) {
    OPENVINO_ASSERT(topk > 0, "flashvsr block attention mask: topk must be > 0, got ", topk);
    OPENVINO_ASSERT(seqlen > 0, "flashvsr block attention mask: seqlen must be > 0, got ", seqlen);
    const int64_t nheads = static_num_heads(pooled_scores);
    const auto& ps = pooled_scores.output().get_partial_shape();
    OPENVINO_ASSERT(ps[2].is_static() && ps[3].is_static(),
                    "flashvsr block attention mask: n_q_blocks/n_kv_blocks axes must be static "
                    "(use build_flashvsr_block_attention_mask_dynamic_kv otherwise)");
    const int64_t n_q_blocks = ps[2].get_length();
    const int64_t n_kv_blocks = ps[3].get_length();
    OPENVINO_ASSERT(n_q_blocks % seqlen == 0,
                    "flashvsr block attention mask: n_q_blocks (",
                    n_q_blocks,
                    ") must be a multiple of seqlen (",
                    seqlen,
                    ")");

    // `generate_draft_block_mask` (`$DATA/torch_ref/wan_video_dit.py`) -- reproduced literally:
    //     scores     = pooled_scores + local_mask
    //     attn       = softmax(scores, dim=-1)                    <-- SOFTMAX first, then top-k
    //     attn       = rearrange(attn, 'h (it s1) s2 -> (h it) s1 s2', it=seqlen)
    //     flat       = attn.reshape(h*it, s1*s2)                  <-- JOINT flatten over (s1, s2)
    //     apply_topk = min(flat.shape[1]-1, topk)
    //     thr        = topk(flat, apply_topk+1).values[:, -1]
    //     mask       = flat > thr                                 <-- strict `>`, never `>=`
    //
    // Two load-bearing details, both re-verified against a real 768x768 reference capture
    // (`$DUMP/attn/chunk*_block*.safetensors`, replayed offline): (1) the top-k runs on the
    // POST-softmax probabilities, not the raw scores, and (2) it runs over the JOINTLY flattened
    // `(s1, s2)` axis pair, not per-`s1`-row over `s2` alone. The two formulations are
    // indistinguishable only when `s1 == 1` (i.e. `n_q_blocks == seqlen`, which is exactly the
    // 128x128 `tiny` profile's `base_h*base_w == 1`); at 768x768 (`s1 == 36`) a per-row top-k
    // reproduces the reference mask only 78-84% of the time versus 99.8-100% for this one, so the
    // earlier per-row implementation was silently wrong at every resolution above `tiny`.
    // (`Tensor::softmax` maps to `opset1::Softmax`, whose axis is unsigned -- pass the explicit
    // positive axis 3, not -1.)
    Tensor attn = (pooled_scores + local_mask).softmax(3);

    const int64_t rows = nheads * seqlen;
    const int64_t s1 = n_q_blocks / seqlen;
    const int64_t cols = s1 * n_kv_blocks;
    Tensor flat = attn.reshape({rows, cols});

    // The reference requests `k = apply_topk + 1` elements and thresholds on the LAST of them with
    // a strict `>` -- that is what keeps exactly `apply_topk` elements per row (ties aside);
    // requesting only `k = apply_topk` would make the strict `>` exclude the threshold value
    // itself, an off-by-one.
    const int64_t apply_topk = std::min<int64_t>(cols - 1, topk);
    const int64_t k = apply_topk + 1;

    auto* op_ctx = pooled_scores.context();
    auto k_node = ops::const_scalar(op_ctx, k);
    auto topk_op = std::make_shared<ov::op::v11::TopK>(flat.output(),
                                                       k_node,
                                                       /*axis=*/-1,
                                                       ov::op::v11::TopK::Mode::MAX,
                                                       ov::op::v11::TopK::SortType::SORT_VALUES,
                                                       ov::element::i64);
    Tensor topk_vals(topk_op->output(0), op_ctx);
    Tensor threshold = ops::slice(topk_vals, apply_topk, k, /*step=*/1, /*axis=*/-1);

    auto greater_op = std::make_shared<ov::op::v1::Greater>(flat.output(), threshold.output());
    Tensor mask(greater_op->output(0), op_ctx);
    return mask.reshape({1, nheads, n_q_blocks, n_kv_blocks});
}

Tensor build_flashvsr_block_attention_mask_dynamic_kv(const Tensor& pooled_scores,
                                                      const Tensor& local_mask,
                                                      int64_t nheads,
                                                      const ov::Output<ov::Node>& seqlen,
                                                      const ov::Output<ov::Node>& topk) {
    OPENVINO_ASSERT(nheads > 0, "flashvsr block attention mask: nheads must be > 0, got ", nheads);
    const auto rank = pooled_scores.output().get_partial_shape().rank();
    OPENVINO_ASSERT(rank.is_static() && rank.get_length() == 4,
                    "flashvsr block attention mask (dynamic): pooled_scores must be rank-4");

    auto* op_ctx = pooled_scores.context();

    // Same op sequence as the static variant above (see its doc comment for the line-by-line
    // reference correspondence); the only differences are that `n_q_blocks`/`n_kv_blocks` -- hence
    // the flattened `s1*n_kv_blocks` top-k axis, the `apply_topk = min(n-1, topk)` clamp and the
    // final un-flatten target shape -- are runtime values, that `topk` itself is a runtime `[1]` i64
    // input, and that `seqlen` (hence `rows = nheads*seqlen`) is ALSO runtime -- see this function's
    // doc comment in the header for why. `topk` has to be runtime because it is resolution-dependent
    // (`int(one_len^2 * sparse_ratio*768*1280/(H*W)) - 1`, see `flashvsr_resolve_topk` in
    // `flashvsr_streaming_runtime.hpp`): 119 at 128x128, 4319 at 768x768. Keeping it a build-time
    // constant is what forced one compiled graph per resolution before this change.
    Tensor attn = (pooled_scores + local_mask).softmax(3);

    auto nheads_c = ops::const_vec(op_ctx, std::vector<int64_t>{nheads});
    ov::Output<ov::Node> rows = std::make_shared<ov::op::v1::Multiply>(nheads_c, seqlen);
    auto minus_one_c = ops::const_vec(op_ctx, std::vector<int64_t>{-1});
    Tensor flat = attn.reshape(shape::make({rows, minus_one_c}));

    auto n_dim = shape::dim(flat, 1);  // [1] i64 -- s1 * n_kv_blocks
    auto one_c = ops::const_vec(op_ctx, std::vector<int64_t>{1});
    auto n_minus_1 = std::make_shared<ov::op::v1::Subtract>(n_dim, one_c);
    ov::Output<ov::Node> apply_topk = std::make_shared<ov::op::v1::Minimum>(n_minus_1, topk);
    ov::Output<ov::Node> k_plus_1 = std::make_shared<ov::op::v1::Add>(apply_topk, one_c);
    auto squeeze_axes = ops::const_vec(op_ctx, std::vector<int64_t>{0});
    auto k_scalar = std::make_shared<ov::op::v0::Squeeze>(k_plus_1, squeeze_axes);  // scalar, TopK's `k` input.

    auto topk_op = std::make_shared<ov::op::v11::TopK>(flat.output(),
                                                       k_scalar,
                                                       /*axis=*/-1,
                                                       ov::op::v11::TopK::Mode::MAX,
                                                       ov::op::v11::TopK::SortType::SORT_VALUES,
                                                       ov::element::i64);
    Tensor topk_vals(topk_op->output(0), op_ctx);
    Tensor threshold = ops::slice(topk_vals, apply_topk, k_plus_1, /*step=*/1, /*axis=*/-1);

    auto greater_op = std::make_shared<ov::op::v1::Greater>(flat.output(), threshold.output());
    Tensor mask(greater_op->output(0), op_ctx);

    auto n_q_blocks = shape::dim(pooled_scores, 2);
    auto n_kv_blocks = shape::dim(pooled_scores, 3);
    return mask.reshape(shape::make({one_c, nheads_c, n_q_blocks, n_kv_blocks}));
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
