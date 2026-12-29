// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_time_gather.hpp"

#include "modeling/builder_context.hpp"
#include "modeling/ops/ops.hpp"
#include "modeling/ops/tensor.hpp"

#include <algorithm>
#include <openvino/core/except.hpp>
#include <openvino/op/clamp.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/interpolate.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/strided_slice.hpp>
#include <openvino/op/subtract.hpp>
#include <string>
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

}  // namespace

// ============================= Factory =============================

std::shared_ptr<ov::Model> create_flashvsr_time_gather_model(const ov::element::Type& element_type) {
    BuilderContext ctx;

    // Every dim of `video` is dynamic on purpose (see the header): the operation is pure data
    // movement, so nothing about the topology depends on N/C/F/H/W, and leaving them dynamic means
    // ONE compilation serves every resolution, source length and window length. `frame_index` is
    // likewise a dynamic-length rank-1 vector -- its length IS the output frame count.
    auto video = ctx.parameter(FlashvsrTimeGatherIO::kVideo, element_type, ov::PartialShape{-1, -1, -1, -1, -1});
    auto frame_index = ctx.parameter(FlashvsrTimeGatherIO::kFrameIndex, ov::element::i64, ov::PartialShape{-1});

    // Axis 2 is the temporal axis of NCTHW; `ops::gather` emits `ov::op::v8::Gather` with a scalar
    // `Constant` axis and `batch_dims=0`. The indices are pre-clamped by the host
    // (`make_clamped_frame_index`), so no `Clamp`/`Minimum`/`Maximum` chain is needed here -- which
    // also keeps the graph free of any dependency on the runtime value of `F`.
    auto gathered = ops::gather(video, frame_index, /*axis=*/2);

    auto result = std::make_shared<ov::op::v0::Result>(gathered.output());
    set_name(result, FlashvsrTimeGatherIO::kVideoOut);

    auto model = ctx.build_model({result->output(0)});
    model->set_friendly_name("flashvsr_time_gather");
    return model;
}

std::shared_ptr<ov::Model> create_flashvsr_source_gather_model(const FlashvsrResizeGeometry& geometry) {
    OPENVINO_ASSERT(geometry.valid(),
                    "create_flashvsr_source_gather_model: invalid geometry (up=",
                    geometry.up_w,
                    "x",
                    geometry.up_h,
                    ", crop origin=",
                    geometry.crop_left,
                    ",",
                    geometry.crop_top,
                    ", out=",
                    geometry.out_w,
                    "x",
                    geometry.out_h,
                    ")");
    BuilderContext ctx;

    // Same fully dynamic source as the plain gather -- only the element type differs (raw u8
    // frames, not an already-normalized float clip).
    auto video = ctx.parameter(FlashvsrTimeGatherIO::kVideo, ov::element::u8, ov::PartialShape{-1, -1, -1, -1, -1});
    auto frame_index = ctx.parameter(FlashvsrTimeGatherIO::kFrameIndex, ov::element::i64, ov::PartialShape{-1});

    // 1. Frame selection FIRST, while the data is still u8 at source resolution: everything below
    //    is per-frame independent, so this is the only point where doing the work per window rather
    //    than per clip changes anything at all -- and it changes only how much of it runs.
    auto gathered = ops::gather(video, frame_index, /*axis=*/2);

    // 2. `(1, C, K, H, W)` -> `(K, C, H, W)`, the rank-4 NCHW layout `Interpolate` and the crop
    //    below operate on -- and the exact layout `VideoPreprocessModule_FlashVSR` fed them.
    //    `N == 1` for every flashvsr call site, which `gather()` asserts before it gets here.
    auto frames = gathered.squeeze(0).transpose({1, 0, 2, 3});

    // 3. u8 -> f32. Elementwise, so it commutes with the gather/transpose above; the preprocess
    //    graph did it before the layout change instead of after, with identical values.
    auto frames_f32 = frames.to(ov::element::f32);

    // 4. Bicubic upscale. Attributes are a deliberate, verbatim copy of
    //    `ov::pipeline::multimodal::create_bicubic_resize` (which the modeling layer must not
    //    include -- it lives in `modules/`); the equivalence is pinned by
    //    `FlashVSRVideoPreprocessTest.SourceGatherMatchesWholeClipResize`.
    auto resize_shape = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{2}, std::vector<int64_t>{geometry.up_h, geometry.up_w});
    auto resize_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{2, 3});
    ov::op::v11::Interpolate::InterpolateAttrs attrs;
    attrs.mode = ov::op::v11::Interpolate::InterpolateMode::CUBIC;
    attrs.shape_calculation_mode = ov::op::v11::Interpolate::ShapeCalcMode::SIZES;
    attrs.coordinate_transformation_mode = ov::op::v11::Interpolate::CoordinateTransformMode::PYTORCH_HALF_PIXEL;
    attrs.cube_coeff = -0.75f;
    attrs.nearest_mode = ov::op::v11::Interpolate::NearestMode::ROUND_PREFER_FLOOR;
    attrs.pads_begin = {0, 0};
    attrs.pads_end = {0, 0};
    attrs.antialias = false;
    auto resized = std::make_shared<ov::op::v11::Interpolate>(frames_f32.output(), resize_shape, resize_axes, attrs);

    // 5. `(clamp(x, 0, 255) - 127.5) / 127.5`, i.e. `create_normalization`'s chain with the
    //    preprocess module's own constants -- the reference's `pil_to_tensor` normalization.
    auto clamped = std::make_shared<ov::op::v0::Clamp>(resized, 0, 255);
    auto mean_node =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{1, 1, 1, 1}, std::vector<float>{127.5f});
    auto scale_node = std::make_shared<ov::op::v0::Constant>(
        ov::element::f32, ov::Shape{1, 1, 1, 1}, std::vector<float>{1.0f / 127.5f});
    auto mean_subtracted = std::make_shared<ov::op::v1::Subtract>(clamped, mean_node);
    auto normalized = std::make_shared<ov::op::v1::Multiply>(mean_subtracted, scale_node);

    // 6. Centre crop. The frame axis (0 here) is left whole; only H/W are cut, so the bounds are
    //    the run's fixed geometry and carry no dependency on the window length.
    auto crop_begin = ov::op::v0::Constant::create(
        ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 0, geometry.crop_top, geometry.crop_left});
    auto crop_end = ov::op::v0::Constant::create(
        ov::element::i64,
        ov::Shape{4},
        std::vector<int64_t>{0, 0, geometry.crop_top + geometry.out_h, geometry.crop_left + geometry.out_w});
    auto crop_strides = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{1, 1, 1, 1});
    // Axes 0 and 1 are taken whole via the begin/end MASKS rather than by naming their (dynamic)
    // extents, which is what keeps the frame count out of the baked-in constants.
    const std::vector<int64_t> keep_axes{1, 1, 0, 0};
    auto cropped = std::make_shared<ov::op::v1::StridedSlice>(
        normalized, crop_begin, crop_end, crop_strides, keep_axes, keep_axes);

    // 7. Back to `(1, C, K, out_h, out_w)` NCTHW -- the layout every consumer's Parameter declares.
    auto out = Tensor(cropped->output(0), &ctx.op_context()).transpose({1, 0, 2, 3}).unsqueeze(0);

    auto result = std::make_shared<ov::op::v0::Result>(out.output());
    set_name(result, FlashvsrTimeGatherIO::kVideoOut);

    auto model = ctx.build_model({result->output(0)});
    model->set_friendly_name("flashvsr_source_gather");
    return model;
}

// ============================= Host-side index builder =============================

std::vector<int64_t> make_clamped_frame_index(int64_t start, int64_t count, int64_t src_frames) {
    // A window that lies entirely outside `[0, src_frames)` (e.g. the streaming runtime's priming
    // window `[-kInputFrames, 0)`) is LEGAL and yields `count` copies of frame 0 -- hence only the
    // emptiness of the window and of the source are actual errors.
    OPENVINO_ASSERT(count > 0 && src_frames > 0,
                    "flashvsr make_clamped_frame_index: empty window (count=",
                    count,
                    ") or empty source (src_frames=",
                    src_frames,
                    ")");
    std::vector<int64_t> index(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        index[static_cast<size_t>(i)] = std::min<int64_t>(std::max<int64_t>(start + i, 0), src_frames - 1);
    }
    return index;
}

ov::Tensor make_clamped_frame_index_tensor(int64_t start, int64_t count, int64_t src_frames) {
    const std::vector<int64_t> index = make_clamped_frame_index(start, count, src_frames);
    ov::Tensor out(ov::element::i64, ov::Shape{index.size()});
    std::copy(index.begin(), index.end(), out.data<int64_t>());
    return out;
}

// ============================= Runtime owner =============================

FlashvsrTimeGather::FlashvsrTimeGather(ov::Core& core,
                                       const std::string& device,
                                       const ov::AnyMap& compile_properties,
                                       const ov::element::Type& element_type)
    : m_model(core.compile_model(create_flashvsr_time_gather_model(element_type), device, compile_properties)),
      m_request(m_model.create_infer_request()) {}

FlashvsrTimeGather::FlashvsrTimeGather(ov::Core& core,
                                       const std::string& device,
                                       const FlashvsrResizeGeometry& geometry,
                                       const ov::AnyMap& compile_properties)
    : m_model(core.compile_model(create_flashvsr_source_gather_model(geometry), device, compile_properties)),
      m_request(m_model.create_infer_request()),
      m_geometry(geometry),
      m_upscales(true) {}

FlashvsrTimeGather::FlashvsrTimeGather(ov::Core& core,
                                       const ov::RemoteContext& context,
                                       const FlashvsrResizeGeometry& geometry,
                                       const ov::AnyMap& compile_properties)
    : m_model(core.compile_model(create_flashvsr_source_gather_model(geometry), context, compile_properties)),
      m_request(m_model.create_infer_request()),
      m_remote_context(context),
      m_geometry(geometry),
      m_upscales(true) {}

bool FlashvsrTimeGather::is_valid() const {
    return static_cast<bool>(m_request);
}

bool FlashvsrTimeGather::upscales() const {
    return m_upscales;
}

const FlashvsrResizeGeometry& FlashvsrTimeGather::geometry() const {
    return m_geometry;
}

ov::Tensor FlashvsrTimeGather::gather(const ov::Tensor& src, int64_t start, int64_t count) {
    OPENVINO_ASSERT(is_valid(),
                    "FlashvsrTimeGather::gather: called on a default-constructed instance (no compiled graph)");
    const ov::Shape shape = src.get_shape();
    OPENVINO_ASSERT(
        shape.size() == 5, "FlashvsrTimeGather::gather: expected a 5D NCTHW tensor, got rank ", shape.size());
    OPENVINO_ASSERT(count > 0 && shape[2] > 0,
                    "FlashvsrTimeGather::gather: empty window (count=",
                    count,
                    ") or empty source (frames=",
                    shape[2],
                    ")");
    const int64_t src_frames = static_cast<int64_t>(shape[2]);

    ov::Shape out_shape = shape;
    out_shape[2] = static_cast<size_t>(count);
    ov::element::Type out_type = src.get_element_type();
    if (m_upscales) {
        // The upscaling graph squeezes the batch axis to reach the rank-4 NCHW layout `Interpolate`
        // wants, so it only accepts `N == 1` -- true for every flashvsr call site, checked here
        // rather than left to a confusing shape error deep inside the plugin.
        OPENVINO_ASSERT(
            shape[0] == 1u, "FlashvsrTimeGather::gather: the upscaling variant requires a batch of 1, got ", shape[0]);
        OPENVINO_ASSERT(src.get_element_type() == ov::element::u8,
                        "FlashvsrTimeGather::gather: the upscaling variant expects a u8 source clip, got ",
                        src.get_element_type());
        out_shape[3] = static_cast<size_t>(m_geometry.out_h);
        out_shape[4] = static_cast<size_t>(m_geometry.out_w);
        out_type = ov::element::f32;
    }
    ov::Tensor out(out_type, out_shape);

    m_request.set_tensor(FlashvsrTimeGatherIO::kVideo, src);
    m_request.set_tensor(FlashvsrTimeGatherIO::kFrameIndex, make_clamped_frame_index_tensor(start, count, src_frames));
    // Write straight into the caller-owned `out` instead of letting the request allocate: the
    // result must outlive the next `gather()` call (every call site hands it to another
    // `set_tensor`), which a request-owned `get_output_tensor()` view would not.
    m_request.set_output_tensor(out);
    m_request.infer();

    // `set_output_tensor` normally makes the plugin write straight into `out`, but a plugin is free
    // to reallocate a dynamically-shaped output instead (same caveat as
    // `VideoPreprocessModule_FlashVSR::build_pixel_video`). Copy only in that case, rather than
    // silently returning an unwritten buffer -- and never return the request's own tensor.
    const ov::Tensor produced = m_request.get_output_tensor(0);
    if (produced.data() != out.data()) {
        produced.copy_to(out);
    }
    return out;
}

ov::Tensor FlashvsrTimeGather::gather_remote(const ov::Tensor& src, int64_t start, int64_t count) {
    OPENVINO_ASSERT(m_request && m_remote_context && m_upscales,
                    "FlashvsrTimeGather::gather_remote requires a context-compiled source gather");
    const ov::Shape shape = src.get_shape();
    OPENVINO_ASSERT(shape.size() == 5 && shape[0] == 1 && shape[2] > 0 && count > 0 &&
                        src.get_element_type() == ov::element::u8,
                    "FlashvsrTimeGather::gather_remote expects a nonempty NCTHW u8 source clip");
    const ov::Shape out_shape{shape[0],
                              shape[1],
                              static_cast<size_t>(count),
                              static_cast<size_t>(m_geometry.out_h),
                              static_cast<size_t>(m_geometry.out_w)};
    ov::RemoteTensor output = m_remote_context.create_tensor(ov::element::f32, out_shape);
    m_request.set_tensor(FlashvsrTimeGatherIO::kVideo, src);
    m_request.set_tensor(FlashvsrTimeGatherIO::kFrameIndex,
                         make_clamped_frame_index_tensor(start, count, static_cast<int64_t>(shape[2])));
    m_request.set_output_tensor(output);
    m_request.infer();
    ov::Tensor produced = m_request.get_output_tensor(0);
    OPENVINO_ASSERT(produced.is<ov::RemoteTensor>() && produced.get_shape() == out_shape,
                    "FlashvsrTimeGather::gather_remote: plugin did not preserve the remote output binding");
    return produced;
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
