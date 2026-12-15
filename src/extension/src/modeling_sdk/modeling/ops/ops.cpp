// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "modeling/ops/ops.hpp"

#include <openvino/core/except.hpp>
#include <openvino/opsets/opset13.hpp>

namespace {

ov::pipeline::modeling::OpContext* resolve_context(const ov::pipeline::modeling::Tensor& a,
                                                   const ov::pipeline::modeling::Tensor& b) {
    auto* a_ctx = a.context();
    auto* b_ctx = b.context();
    if (a_ctx && b_ctx && a_ctx != b_ctx) {
        OPENVINO_THROW("Tensor contexts do not match");
    }
    return a_ctx ? a_ctx : b_ctx;
}

}  // namespace

namespace ov {
namespace pipeline {
namespace modeling {
namespace ops {

ov::Output<ov::Node> const_scalar(OpContext* ctx, float value) {
    if (ctx) {
        return ctx->scalar_f32(value);
    }
    return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {value});
}

ov::Output<ov::Node> const_scalar(OpContext* ctx, int64_t value) {
    if (ctx) {
        return ctx->scalar_i64(value);
    }
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {value});
}

ov::Output<ov::Node> const_scalar(OpContext* ctx, int32_t value) {
    if (ctx) {
        return ctx->scalar_i32(value);
    }
    return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {value});
}

ov::Output<ov::Node> const_scalar(OpContext* ctx, bool value) {
    if (ctx) {
        return ctx->scalar_bool(value);
    }
    return ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {value});
}

ov::Output<ov::Node> const_vec(OpContext* ctx, const std::vector<float>& values) {
    (void)ctx;
    return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{values.size()}, values);
}

ov::Output<ov::Node> const_vec(OpContext* ctx, const std::vector<int64_t>& values) {
    if (ctx) {
        return ctx->const_i64_vec(values);
    }
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

ov::Output<ov::Node> const_vec(OpContext* ctx, const std::vector<int32_t>& values) {
    if (ctx) {
        return ctx->const_i32_vec(values);
    }
    return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{values.size()}, values);
}

Tensor constant(const ov::Tensor& tensor, OpContext* ctx) {
    auto node = std::make_shared<ov::op::v0::Constant>(tensor);
    return Tensor(node, ctx);
}

Tensor gather(const Tensor& data, const Tensor& indices, int64_t axis) {
    auto* ctx = resolve_context(data, indices);
    auto axis_node = const_scalar(ctx, axis);
    auto node = std::make_shared<ov::op::v8::Gather>(data.output(), indices.output(), axis_node, 0);
    return Tensor(node, ctx);
}

Tensor slice(const Tensor& data, int64_t start, int64_t stop, int64_t step, int64_t axis) {
    auto* ctx = data.context();
    auto start_node = const_vec(ctx, std::vector<int64_t>{start});
    auto stop_node = const_vec(ctx, std::vector<int64_t>{stop});
    auto step_node = const_vec(ctx, std::vector<int64_t>{step});
    auto axes_node = const_vec(ctx, std::vector<int64_t>{axis});
    auto node = std::make_shared<ov::opset13::Slice>(data.output(), start_node, stop_node, step_node, axes_node);
    return Tensor(node, ctx);
}

Tensor slice(const Tensor& data,
             const ov::Output<ov::Node>& start,
             const ov::Output<ov::Node>& stop,
             int64_t step,
             int64_t axis) {
    auto* ctx = data.context();
    auto step_node = const_vec(ctx, std::vector<int64_t>{step});
    auto axes_node = const_vec(ctx, std::vector<int64_t>{axis});
    auto node = std::make_shared<ov::opset13::Slice>(data.output(), start, stop, step_node, axes_node);
    return Tensor(node, ctx);
}

}  // namespace ops
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
