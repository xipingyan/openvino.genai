// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_adain.hpp"

#include "modeling/builder_context.hpp"
#include "modeling/ops/ops.hpp"
#include "modeling/ops/shape.hpp"
#include "modeling/ops/tensor.hpp"

#include <memory>
#include <openvino/core/except.hpp>
#include <openvino/op/clamp.hpp>
#include <openvino/op/reduce_mean.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/sqrt.hpp>
#include <openvino/openvino.hpp>
#include <string>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

void set_name(const std::shared_ptr<ov::Node>& node, const std::string& name) {
    node->output(0).set_names({name});
    node->set_friendly_name(name);
}

// `_calc_mean_std`'s variance epsilon (`flashvsr_tiny.py`), materialized as an f32 Constant rather
// than the host port's `double` literal -- see the header's NUMERIC DIFFERENCE note.
constexpr float kAdainEps = 1e-5f;

// `x.mean(dim=(-2, -1), keepdim=True)` over the `H`(3)/`W`(4) axes of an NCTHW tensor. `N`/`C`/`T`
// are deliberately NOT reduced -- the reference flattens `(B, C, f, H, W)` to `(B*f, C, H, W)`
// first, so every `(frame, channel)` pair gets its OWN mean/std pair.
//
// `keep_dims=true` is load-bearing, not cosmetic: it keeps the result at rank 5 (`(1, C, T, 1, 1)`)
// so it broadcasts straight back against `x` without an `Unsqueeze`, which is what lets the whole
// graph stay agnostic to the concrete `H`/`W` extents.
Tensor spatial_mean(const Tensor& x) {
    auto* op_ctx = x.context();
    auto axes = ops::const_vec(op_ctx, std::vector<int64_t>{3, 4});
    auto node = std::make_shared<ov::op::v1::ReduceMean>(x.output(), axes, /*keep_dims=*/true);
    return Tensor(node, op_ctx);
}

// `_calc_mean_std`: per-(frame, channel) spatial mean and standard deviation, returned as
// `(mean, std)` -- both `(1, C, T, 1, 1)`.
//
// The variance uses the reference's own TWO-PASS form (`var = mean((x - mean)^2)`) rather than the
// one-pass `E[x^2] - E[x]^2` shortcut. That is a correctness requirement in f32, not a stylistic
// preference: the one-pass form subtracts two nearly equal large numbers, so on a low-variance
// plane it keeps almost no significant digits and can even land slightly BELOW zero -- and a
// negative variance would survive the `+kAdainEps` nudge (`kAdainEps` is far smaller than that
// cancellation error) straight into `Sqrt`, producing a NaN. The second reduction runs over a
// tensor that is already device-resident, so it costs bandwidth, not a host round trip.
std::pair<Tensor, Tensor> spatial_mean_std(const Tensor& x) {
    auto* op_ctx = x.context();
    auto mean = spatial_mean(x);
    auto centered = x - mean;
    auto var = spatial_mean(centered * centered);
    auto eps = Tensor(ops::const_scalar(op_ctx, kAdainEps), op_ctx);
    auto std_dev = Tensor(std::make_shared<ov::op::v0::Sqrt>((var + eps).output()), op_ctx);
    return {mean, std_dev};
}

}  // namespace

// ============================= Factory =============================

std::shared_ptr<ov::Model> create_flashvsr_adain_color_fix_model(float clip_lo, float clip_hi) {
    OPENVINO_ASSERT(clip_lo <= clip_hi,
                    "create_flashvsr_adain_color_fix_model: clip_lo (",
                    clip_lo,
                    ") must not exceed clip_hi (",
                    clip_hi,
                    ")");

    BuilderContext ctx;

    // EVERY dim of both Parameters is dynamic, including `C` and the batch axis. The host port
    // asserts `(1, 3, T, H, W)`, but nothing in this graph depends on those two being what they
    // are, and pinning them would buy nothing while costing a recompilation per profile: the
    // reductions address `H`/`W` by index from the front (axes 3/4, rank-5 is the one genuine
    // requirement) and the prefix slice addresses `T` the same way (axis 2). One compilation
    // therefore serves every resolution AND every frame count.
    const ov::PartialShape dynamic_ncthw = ov::PartialShape::dynamic(5);
    auto content = ctx.parameter(FlashvsrAdainIO::kContent, ov::element::f32, dynamic_ncthw);
    auto style_full = ctx.parameter(FlashvsrAdainIO::kStyle, ov::element::f32, dynamic_ncthw);

    // `LQ_video[:, :, :frames.shape[2]]` -- the reference's own leading-frames prefix, taken HERE
    // instead of by the caller. `T` comes from `ShapeOf(content)` (via `shape::dim`) and feeds an
    // `ov::op::v8::Slice`'s `stop` input, so the caller may hand over a `style` clip of any length
    // `S >= T` -- in practice the whole `lq_video`, which is exactly the ~3.2 GB tensor this graph
    // exists to keep off the host. `S < T` is not diagnosed here: `Slice` silently clamps `stop` to
    // the real extent, and the resulting `(1, C, S, 1, 1)` statistics then fail the elementwise
    // broadcast against `content`'s `T` -- loudly, at infer time, rather than silently computing
    // something wrong.
    auto* op_ctx = &ctx.op_context();
    auto slice_start = ops::const_vec(op_ctx, std::vector<int64_t>{0});
    auto style = ops::slice(style_full, slice_start, shape::dim(content, 2), /*step=*/1, /*axis=*/2);

    const auto content_stats = spatial_mean_std(content);
    const auto style_stats = spatial_mean_std(style);

    // `(content - c_mean) / c_std * s_std + s_mean`, all of it broadcasting `(1, C, T, 1, 1)`
    // statistics against the `(1, C, T, H, W)` content.
    auto normalized = (content - content_stats.first) / content_stats.second;
    auto recolored = normalized * style_stats.second + style_stats.first;

    // `torch.clamp(out4, *clip_range)` with the bounds baked in as `Clamp` attributes (see
    // `FlashvsrAdainIO`'s comment for why they are not Parameters).
    auto clamped = std::make_shared<ov::op::v0::Clamp>(
        recolored.output(), static_cast<double>(clip_lo), static_cast<double>(clip_hi));
    auto result = std::make_shared<ov::op::v0::Result>(clamped->output(0));
    set_name(result, FlashvsrAdainIO::kOut);

    // No `Assign` sinks to pass along -- unlike `create_flashvsr_lq_proj_in_model`, this graph is
    // completely stateless, so the plain single-argument `build_model` is correct here.
    auto model = ctx.build_model({result->output(0)});
    model->set_friendly_name("flashvsr_adain_color_fix");
    return model;
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
