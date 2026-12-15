// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/modules/video_preprocess_module.hpp"

#include "engine/core/logger.hpp"
#include "engine/utils/profiler.hpp"
#include "engine/utils/type_conversion.hpp"
#include "pipeline/engine/core/exceptions.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {
namespace flashvsr {

namespace {

size_t read_size_param(const IBaseModuleDesc& desc, const std::string& name, size_t default_value) {
    const auto it = desc.params.find(name);
    if (it == desc.params.end() || it->second.empty()) {
        return default_value;
    }
    return utils::str_to_size_t(it->second, name);
}

}  // namespace

const ModuleSpec& VideoPreprocessModule::get_spec() {
    static const ModuleSpec spec = [] {
        ModuleSpec s("VideoPreprocessModule", "video_preprocessor");
        s.add_input("video", {DataType::OVTensor}, true, "video frames [F, H, W, 3] u8", "ParentModuleName.OutputPortName");
        s.add_input("videos", {DataType::VecOVTensor}, true, "exactly one video", "ParentModuleName.OutputPortName");
        s.add_input("out_w",
                    {DataType::Int},
                    true,
                    "requested output width in pixels for this run; must be a multiple of 'size_multiple'. 0 or an "
                    "empty value selects the default output size ('target_width'/'target_height' or 'scale'); nothing "
                    "is remembered between runs. Set together with 'out_h'",
                    "ParentModuleName.OutputPortName");
        s.add_input("out_h",
                    {DataType::Int},
                    true,
                    "requested output height in pixels for this run; must be a multiple of 'size_multiple'. 0 or an "
                    "empty value selects the default output size, as for 'out_w'. Set together with 'out_w'",
                    "ParentModuleName.OutputPortName");
        s.add_output("raw_data",
                     {DataType::OVTensor},
                     true,
                     "(1,3,F',H,W) u8 NCTHW SOURCE-resolution pixel video, frame-aligned but not yet upscaled (the "
                     "upscale happens per window downstream, see 'video_geometry')");
        s.add_output("video_geometry",
                     {DataType::VecInt64},
                     true,
                     "the source->target pixel transform every consumer of 'raw_data' must apply to each window it "
                     "cuts: {up_h, up_w, crop_top, crop_left, out_h, out_w}");
        s.add_param("model_path", "", true, "unused; accepted for YAML compatibility");
        s.add_param("scale", "4.0", true, "spatial super-resolution factor applied to the source frames");
        s.add_param("target_width",
                    "",
                    true,
                    "upscale target width in pixels; overrides 'scale' when set together with 'target_height'");
        s.add_param("target_height",
                    "",
                    true,
                    "upscale target height in pixels; overrides 'scale' when set together with 'target_width'");
        s.add_param("size_multiple", "128", true, "output height/width are floored to this multiple after upscaling");
        s.add_param("frame_multiple", "8", true, "output frame count is aligned to frame_multiple * n + 1");
        s.add_param("tail_repeat", "4", true, "how many times the last source frame is repeated before alignment");
        s.add_param("min_frames", "33", true, "minimum aligned frame count required by the streaming schedule");
        s.add_param("cache_dir", "", true, "unused; accepted for YAML compatibility");
        return s;
    }();
    return spec;
}

VideoPreprocessModule::VideoPreprocessModule(const IBaseModuleDesc::CONST_PTR& desc,
                                             const PipelineDesc::CONST_PTR& pipeline_desc,
                                             PipelineRuntimeContext::PTR runtime_ctx,
                                             std::shared_ptr<ov::Core> core)
    : IBaseModule(desc, pipeline_desc, runtime_ctx, std::move(core)) {
    check_module_spec(*module_desc, get_spec(), /*allow_undeclared_ports=*/false);
}

VideoPreprocessModule::~VideoPreprocessModule() = default;

bool VideoPreprocessModule::initialize() {
    const auto& params = module_desc->params;

    const auto it_scale = params.find("scale");
    if (it_scale != params.end() && !it_scale->second.empty()) {
        m_scale = std::stod(it_scale->second);
    }
    OPENVINO_ASSERT(
        m_scale > 0.0, "VideoPreprocessModule[", module_desc->name, "] (flashvsr): 'scale' must be > 0, got ", m_scale);

    m_target_width = read_size_param(*module_desc, "target_width", m_target_width);
    m_target_height = read_size_param(*module_desc, "target_height", m_target_height);
    OPENVINO_ASSERT((m_target_width == 0) == (m_target_height == 0),
                    "VideoPreprocessModule[",
                    module_desc->name,
                    "] (flashvsr): 'target_width' and 'target_height' must be set together");

    m_size_multiple = read_size_param(*module_desc, "size_multiple", m_size_multiple);
    m_frame_multiple = read_size_param(*module_desc, "frame_multiple", m_frame_multiple);
    m_tail_repeat = read_size_param(*module_desc, "tail_repeat", m_tail_repeat);
    m_min_frames = read_size_param(*module_desc, "min_frames", m_min_frames);
    OPENVINO_ASSERT(m_size_multiple > 0 && m_frame_multiple > 0,
                    "VideoPreprocessModule[",
                    module_desc->name,
                    "] (flashvsr): 'size_multiple' and 'frame_multiple' must be > 0");
    return true;
}

bool VideoPreprocessModule::outputs_need_detach() const {
    return false;
}

std::pair<size_t, size_t> VideoPreprocessModule::compute_upscaled_size(size_t src_h,
                                                                       size_t src_w,
                                                                       size_t requested_h,
                                                                       size_t requested_w) const {
    if (requested_w > 0 && requested_h > 0) {
        return {requested_h, requested_w};
    }
    if (m_target_width > 0 && m_target_height > 0) {
        return {m_target_height, m_target_width};
    }
    const size_t up_h = static_cast<size_t>(std::llround(static_cast<double>(src_h) * m_scale));
    const size_t up_w = static_cast<size_t>(std::llround(static_cast<double>(src_w) * m_scale));
    return {up_h, up_w};
}

std::pair<size_t, size_t> VideoPreprocessModule::read_requested_output_size() {
    const std::string prefix = "VideoPreprocessModule[" + module_desc->name + "] (flashvsr): ";
    const auto read_dim = [&](const char* port) -> int64_t {
        if (!exists_input(port)) {
            return 0;
        }
        const ov::Any& value = inputs[port].data;
        if (value.empty()) {
            return 0;
        }
        return utils::any_to_nonnegative_int64(value, prefix + "input '" + port + "'");
    };

    const int64_t out_w = read_dim("out_w");
    const int64_t out_h = read_dim("out_h");
    const std::string requested = std::to_string(out_w) + "x" + std::to_string(out_h);
    if ((out_w == 0) != (out_h == 0)) {
        throw PipelineException(prefix +
                                "'out_w' and 'out_h' must be set together (0 or unset selects the "
                                "'target_width'/'target_height' or 'scale' default), got " +
                                requested);
    }
    if (out_w > 0) {
        const auto multiple = static_cast<int64_t>(m_size_multiple);
        if (out_w % multiple != 0 || out_h % multiple != 0) {
            throw PipelineException(prefix + "'out_w'/'out_h' must be multiples of " + std::to_string(m_size_multiple) +
                                    ", got " + requested +
                                    " (round the requested size up to the grid, e.g. 1080 -> 1152, 720 -> 768)");
        }
    }
    return {static_cast<size_t>(out_h), static_cast<size_t>(out_w)};
}

ov::Tensor VideoPreprocessModule::build_source_clip(const ov::Tensor& frames, size_t out_frames) {
    const ov::Shape src_shape = frames.get_shape();
    const size_t src_frames = src_shape[0];
    const size_t h = src_shape[1];
    const size_t w = src_shape[2];
    const size_t plane = h * w;

    ov::Tensor clip(ov::element::u8, ov::Shape{1, 3, out_frames, h, w});
    const uint8_t* src = frames.data<const uint8_t>();
    uint8_t* dst = clip.data<uint8_t>();

    for (size_t f = 0; f < out_frames; ++f) {
        // Output frame `f` reads source frame `min(f, F-1)`: the last source frame is repeated for the tail padding,
        // the same replicate rule `FlashvsrTimeGather` applies at the clip edges.
        const uint8_t* src_frame = src + std::min(f, src_frames - 1) * plane * 3;
        for (size_t p = 0; p < plane; ++p) {
            const uint8_t* pixel = src_frame + p * 3;
            for (size_t c = 0; c < 3; ++c) {
                dst[(c * out_frames + f) * plane + p] = pixel[c];
            }
        }
    }
    return clip;
}

void VideoPreprocessModule::clear_outputs() {
    this->outputs["raw_data"].data = {};
}

void VideoPreprocessModule::run() {
    prepare_inputs();

    const bool has_video_input =
        exists_input("video") && !inputs["video"].data.empty() && get_input("video").as<ov::Tensor>();
    const bool has_videos_input = exists_input("videos") && !inputs["videos"].data.empty() &&
                                  !get_input("videos").as<std::vector<ov::Tensor>>().empty();
    if (!has_video_input && !has_videos_input) {
        PIPELINE_WARN(" Module [%s]: No video input found, returning.", module_desc->name.c_str());
        clear_outputs();
        return;
    }
    OPENVINO_ASSERT(
        !(has_video_input && has_videos_input),
        "VideoPreprocessModule: Both 'video' and 'videos' inputs exist. Please provide only one of them.");

    PROFILE(pm, "VideoPreprocessModule::run_video");
    ov::Tensor frames;
    if (has_videos_input) {
        const auto videos = get_input("videos").as<std::vector<ov::Tensor>>();
        OPENVINO_ASSERT(videos.size() == 1u,
                        "VideoPreprocessModule[",
                        module_desc->name,
                        "] (flashvsr): exactly one video is supported, got ",
                        videos.size());
        frames = videos.front();
    } else {
        frames = get_input("video").as<ov::Tensor>();
    }

    const ov::Shape src_shape = frames.get_shape();
    OPENVINO_ASSERT(src_shape.size() == 4u && src_shape[3] == 3u,
                    "VideoPreprocessModule[",
                    module_desc->name,
                    "] (flashvsr): expected a decoded video tensor of shape [F, H, W, 3], got ",
                    src_shape);
    OPENVINO_ASSERT(frames.get_element_type() == ov::element::u8,
                    "VideoPreprocessModule[",
                    module_desc->name,
                    "] (flashvsr): expected u8 RGB frames, got ",
                    frames.get_element_type());
    OPENVINO_ASSERT(src_shape[0] > 0, "VideoPreprocessModule[", module_desc->name, "] (flashvsr): empty video input");

    const size_t src_frames = src_shape[0];
    const size_t src_h = src_shape[1];
    const size_t src_w = src_shape[2];

    // This run's own request; unset/0 selects the YAML default. Nothing is remembered between runs.
    const auto [requested_h, requested_w] = read_requested_output_size();

    const auto [up_h, up_w] = compute_upscaled_size(src_h, src_w, requested_h, requested_w);
    const size_t out_h = (up_h / m_size_multiple) * m_size_multiple;
    const size_t out_w = (up_w / m_size_multiple) * m_size_multiple;
    if ((requested_w > 0 && requested_h > 0) || (m_target_width > 0 && m_target_height > 0)) {
        OPENVINO_ASSERT(out_h > 0 && out_w > 0,
                        "VideoPreprocessModule[",
                        module_desc->name,
                        "] (flashvsr): target resolution ",
                        up_w,
                        "x",
                        up_h,
                        " does not fill one ",
                        m_size_multiple,
                        "-pixel grid cell; use a larger 'target_width'/'target_height'");
    } else {
        OPENVINO_ASSERT(out_h > 0 && out_w > 0,
                        "VideoPreprocessModule[",
                        module_desc->name,
                        "] (flashvsr): source resolution ",
                        src_w,
                        "x",
                        src_h,
                        " upscaled by ",
                        m_scale,
                        " does not fill one ",
                        m_size_multiple,
                        "-pixel grid cell; use a larger input or a larger 'scale'");
    }

    // Repeat the last frame `tail_repeat` times, then truncate to the largest `frame_multiple * n + 1` count that
    // still fits -- the FlashVSR chunk schedule.
    const size_t padded_frames = src_frames + m_tail_repeat;
    const size_t out_frames = ((padded_frames - 1) / m_frame_multiple) * m_frame_multiple + 1;
    OPENVINO_ASSERT(out_frames >= m_min_frames,
                    "VideoPreprocessModule[",
                    module_desc->name,
                    "] (flashvsr): ",
                    src_frames,
                    " source frames align to only ",
                    out_frames,
                    " frames, but the schedule needs at least ",
                    m_min_frames,
                    "; provide more frames");

    const ov::Tensor clip = build_source_clip(frames, out_frames);

    // The centre crop is taken from the UPSCALED image, so its origin is in upscaled pixels.
    const std::vector<int64_t> geometry{static_cast<int64_t>(up_h),
                                        static_cast<int64_t>(up_w),
                                        static_cast<int64_t>((up_h - out_h) / 2),
                                        static_cast<int64_t>((up_w - out_w) / 2),
                                        static_cast<int64_t>(out_h),
                                        static_cast<int64_t>(out_w)};

    PIPELINE_INFO(
        "Module [%s] (flashvsr): %zux%zu x%zu frames -> (1,3,%zu,%zu,%zu) u8 source clip; "
        "consumers upscale each window to %zux%zu",
        module_desc->name.c_str(),
        src_w,
        src_h,
        src_frames,
        out_frames,
        src_h,
        src_w,
        out_w,
        out_h);

    this->outputs["raw_data"].data = clip;
    this->outputs["video_geometry"].data = geometry;
}

}  // namespace flashvsr
}  // namespace pipeline
}  // namespace ov
