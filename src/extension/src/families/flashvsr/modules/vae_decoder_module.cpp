// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/modules/vae_decoder_module.hpp"

#include "engine/core/exceptions.hpp"
#include "engine/core/logger.hpp"
#include "engine/utils/compile_cache_resolver.hpp"
#include "engine/utils/model_path_resolver.hpp"
#include "engine/utils/profiler.hpp"
#include "engine/utils/streamer_utils.hpp"
#include "engine/utils/type_conversion.hpp"
#include "families/flashvsr/modules/flashvsr_tc_decoder.hpp"
#include "families/flashvsr/runtime/video_geometry.hpp"

#include <string>
#include <tuple>

namespace ov::pipeline::flashvsr {

namespace {

constexpr const char* kOutputPort = "video";

ModuleSpec build_spec() {
    ModuleSpec spec("VAEDecoderModule", "vae_decoder");
    spec.add_input("video_latents",
                   {DataType::OVTensor},
                   true,
                   "video latents from DenoiserLoopModule (the denoiser's `latents_total_cat`)");
    spec.add_output(kOutputPort, {DataType::OVTensor}, true, "decoded video");
    spec.add_param("model_path", "model");
    spec.add_input("lq_video",
                   {DataType::OVTensor},
                   true,
                   "the SAME SOURCE-resolution u8 LQ pixel video passed to "
                   "DenoiserLoopModule; provides both tc_decoder's `cond` slice and the color-fix "
                   "`style` slice (FlashVSR reuses 'video_latents' for the denoiser's "
                   "`latents_total_cat`)");
    spec.add_input("video_geometry",
                   {DataType::VecInt64},
                   true,
                   "VideoPreprocessModule's companion output for 'lq_video': "
                   "{up_h, up_w, crop_top, crop_left, out_h, out_w}");
    spec.add_input("latent_frame_offset",
                   {DataType::Int},
                   true,
                   "where 'video_latents' sits on the WHOLE clip's latent "
                   "timeline. WIRING THIS PORT SWITCHES THE MODULE TO PER-CHUNK MODE: each run() "
                   "decodes one chunk and continues the tc_decoder mem state from the previous "
                   "one, so 'video' carries only that chunk's frames. Leave it unwired (or empty, "
                   "which means 0) to decode a whole clip per run(), unchanged. Drive it from "
                   "DenoiserLoopModule's output port of the same name.");
    spec.add_input("video_streamer",
                   {DataType::VideoStreamerVariantPtr},
                   true,
                   "Optional streamer that receives every decoded chunk as it is "
                   "produced: u8 [1, 3, F, H, W], in playback order. In per-chunk mode ('latent_frame_offset' "
                   "wired) that is one write() per run(); in whole-clip mode it is one write() for the whole "
                   "clip, or -- with drop_video_output_when_streaming (the default) -- several smaller ones. "
                   "The 'video' output is published only if that param is false. A streamer returning "
                   "anything but RUNNING from write() is ended immediately and receives no further chunks of "
                   "that clip.");
    spec.add_input("has_more",
                   {DataType::Int},
                   true,
                   "Per-chunk mode: non-zero while more chunks follow this one. Drives the "
                   "end-of-stream notification of 'video_streamer' (end() is called after the chunk for "
                   "which this is 0 or empty). Wire it to DenoiserLoopModule's 'has_more_chunks'. Only used "
                   "in per-chunk mode; whole-clip mode always treats a run() as a complete clip.");
    spec.add_param("tc_decoder_chunk_latent_frames",
                   "0",
                   true,
                   "Expected per-call latent chunk size of the streaming tc_decoder "
                   "graph. 0 (default) accepts whatever tc_decoder.xml was exported with; a non-zero "
                   "value is asserted against the IR so a stale bundle fails at load time. The value "
                   "itself is baked in at export time (fixed at 1 by ovmx_model_convert) because the "
                   "27-op schedule is unrolled over it; it is the decoder's GPU-memory knob "
                   "(~= 197 + 1386*chunk MB).");
    spec.add_param("drop_video_output_when_streaming",
                   "true",
                   true,
                   "Default true. When a 'video_streamer' is active, leave the 'video' output "
                   "EMPTY: the application receives the frames through the streamer only, and in whole-clip "
                   "mode (no 'latent_frame_offset') the clip is not even assembled -- its frames are streamed "
                   "one decoder call at a time (a few frames per write()), so host memory for the output is one "
                   "call's frames instead of the whole clip. Set false to also publish 'video' (the whole clip, "
                   "assembled) next to the streamer. Has no effect without an active streamer: 'video' then "
                   "carries the clip, so the same YAML serves both.");
    spec.add_param("target_video_height",
                   "0",
                   true,
                   "Optional static decoder output height; set together with target_video_width. "
                   "A static decoder follows the output resolution of the video_geometry input: these values are "
                   "only the INITIAL resolution, and the decoder is recompiled (only when it changed) at the "
                   "start of a clip; a change in the middle of a clip is an error. Omit both to keep spatial "
                   "dimensions dynamic.");
    spec.add_param("target_video_width",
                   "0",
                   true,
                   "Optional static decoder output width; set together with target_video_height. "
                   "See target_video_height. Omit both to keep spatial dimensions dynamic.");
    spec.add_param("cache_dir",
                   "ov_cache_dir/<module name>",
                   true,
                   "OpenVINO compiled-model cache directory (ov::cache_dir); speeds up repeated compiles. "
                   "Default: \"ov_cache_dir/<module name>\".");
    return spec;
}

}  // namespace

const ModuleSpec& VAEDecoderModule::get_spec() {
    static const ModuleSpec spec = build_spec();
    return spec;
}

VAEDecoderModule::VAEDecoderModule(const IBaseModuleDesc::CONST_PTR& desc,
                                   const PipelineDesc::CONST_PTR& pipeline_desc,
                                   PipelineRuntimeContext::PTR runtime_ctx,
                                   std::shared_ptr<ov::Core> core)
    : IBaseModule(desc, pipeline_desc, runtime_ctx, std::move(core)) {
    OPENVINO_ASSERT(desc->model_type.empty() || desc->model_type == "flashvsr",
                    "VAEDecoderModule[",
                    desc->name,
                    "]: unsupported model_type '",
                    desc->model_type,
                    "' (only 'flashvsr')");
    check_module_spec(*module_desc, get_spec(), /*allow_undeclared_ports=*/false);
}

VAEDecoderModule::~VAEDecoderModule() = default;

bool VAEDecoderModule::initialize() {
    OPENVINO_ASSERT(module_desc->has_output(kOutputPort),
                    "VAEDecoderModule[",
                    module_desc->name,
                    "]: required output port '",
                    kOutputPort,
                    "' not declared");
    // Descriptor/param resolution only: compilation belongs to acquire_weights(), which the
    // engine calls once for the eager lifetime or before each run when offloading is enabled.
    m_bundle_dir = utils::resolve_model_path(*module_desc, "model_path");
    m_device = module_desc->device.empty() ? "CPU" : module_desc->device;
    m_expected_chunk_latent_frames = 0;
    const auto& params = module_desc->params;
    if (const auto it = params.find("tc_decoder_chunk_latent_frames"); it != params.end()) {
        m_expected_chunk_latent_frames =
            static_cast<int64_t>(utils::str_to_size_t(it->second, "tc_decoder_chunk_latent_frames"));
    }
    m_target_video_height = 0;
    if (const auto it = params.find("target_video_height"); it != params.end()) {
        m_target_video_height = static_cast<int64_t>(utils::str_to_size_t(it->second, "target_video_height"));
    }
    m_target_video_width = 0;
    if (const auto it = params.find("target_video_width"); it != params.end()) {
        m_target_video_width = static_cast<int64_t>(utils::str_to_size_t(it->second, "target_video_width"));
    }
    OPENVINO_ASSERT((m_target_video_height == 0) == (m_target_video_width == 0),
                    "FlashVSR vae_decoder: target_video_height and target_video_width must be set together");
    m_last_video_height = 0;
    m_last_video_width = 0;
    // Fail at load time, not on the first chunk: per-chunk streaming cannot know which chunk is the
    // last one without 'has_more', so it would end the stream after the very first chunk.
    OPENVINO_ASSERT(!(module_desc->has_input("video_streamer") && module_desc->has_input("latent_frame_offset") &&
                      !module_desc->has_input("has_more")),
                    "VAEDecoderModule[",
                    module_desc->name,
                    "]: 'video_streamer' in per-chunk mode ('latent_frame_offset' wired) also requires 'has_more' "
                    "(wire it to DenoiserLoopModule's 'has_more_chunks')");
    m_drop_video_when_streaming = true;
    if (const auto it = params.find("drop_video_output_when_streaming"); it != params.end()) {
        // Throws on anything but an explicit boolean; utils::str_to_bool() would silently fall back.
        m_drop_video_when_streaming = utils::any_to_bool(
            ov::Any(it->second), "VAEDecoderModule[" + module_desc->name + "]: drop_video_output_when_streaming");
    }
    m_compile_properties = utils::with_cache_dir_property(*module_desc);
    return true;
}

bool VAEDecoderModule::supports_dynamic_weights() const {
    // Per-chunk mode must retain the compiled decoder and its mem state across run() calls.
    // This hook is consulted before initialize(), so use the descriptor's declared port.
    return !module_desc->has_input("latent_frame_offset");
}

const char* VAEDecoderModule::dynamic_weights_unsupported_reason() const {
    return "this FlashVSR decoder runs in per-chunk mode ('latent_frame_offset' is wired), where "
           "the tc_decoder mem state must survive between run() calls; releasing weights per run "
           "would restart the decode stream at every chunk boundary";
}

bool VAEDecoderModule::acquire_weights() {
    // Per-chunk mode reports false from supports_dynamic_weights(), but still requires the
    // decoder: the engine calls this hook once during construction for the eager lifetime.
    if (m_decoder) {
        return true;
    }
    // Reload for the resolution the last run used, not for the YAML initial one that the next run()
    // would immediately replace (a fully dynamic decoder never records one, so it resumes at the YAML value).
    const bool resume_last = m_last_video_height > 0;
    try {
        m_decoder = std::make_shared<FlashvsrTcDecoder>(m_bundle_dir,
                                                        m_device,
                                                        m_core,
                                                        m_compile_properties,
                                                        m_expected_chunk_latent_frames,
                                                        resume_last ? m_last_video_height : m_target_video_height,
                                                        resume_last ? m_last_video_width : m_target_video_width);
    } catch (const std::exception& e) {
        // A failed acquire must release its partial state: the engine will not call release_weights().
        m_decoder.reset();
        PIPELINE_ERR("VAEDecoderModule[%s]: Failed to load FlashvsrTcDecoder: %s", module_desc->name.c_str(), e.what());
        return false;
    }
    return true;
}

void VAEDecoderModule::release_weights() {
    m_decoder.reset();
}

bool VAEDecoderModule::outputs_need_detach() const {
    // decode() allocates the u8 clip independently of the infer request; it remains valid after
    // offload. The answer is the same for whole-clip and per-chunk modes.
    return false;
}

ov::Tensor VAEDecoderModule::decode_clip(const FrameSink* on_frames) {
    OPENVINO_ASSERT(this->inputs.find("video_latents") != this->inputs.end() &&
                        this->inputs.find("lq_video") != this->inputs.end() &&
                        this->inputs.find("video_geometry") != this->inputs.end(),
                    "VAEDecoderModule[",
                    module_desc->name,
                    "]: 'video_latents', 'lq_video' and 'video_geometry' inputs are all required for "
                    "FlashVSR (see samples/config_yaml/flashvsr_v1_1_tiny/config.yaml)");
    const auto& latents_total_cat = this->inputs["video_latents"].data.as<ov::Tensor>();
    const auto& lq_video = this->inputs["lq_video"].data.as<ov::Tensor>();
    const auto geometry = flashvsr::parse_video_geometry(this->inputs["video_geometry"].data.as<std::vector<int64_t>>(),
                                                         module_desc->name);

    // A declared offset selects per-chunk mode. The loop seeds an empty offset on its first
    // iteration, which is equivalent to the start of the clip.
    const int64_t latent_frame_offset = current_latent_frame_offset();

    auto decoded = m_decoder->decode(latents_total_cat, lq_video, geometry, latent_frame_offset, on_frames);
    // Remembered for the next acquire_weights() (see there).
    std::tie(m_last_video_height, m_last_video_width) = m_decoder->compiled_video_resolution();
    return decoded;
}

int64_t VAEDecoderModule::current_latent_frame_offset() {
    if (!exists_input("latent_frame_offset")) {
        return 0;
    }
    const ov::Any& offset_any = this->inputs["latent_frame_offset"].data;
    return offset_any.empty() ? 0 : static_cast<int64_t>(offset_any.as<int>());
}

std::shared_ptr<genai::VideoStreamerVariant> VAEDecoderModule::active_video_streamer() {
    if (!exists_input("video_streamer")) {
        return nullptr;
    }
    const ov::Any& streamer_any = this->inputs["video_streamer"].data;
    if (streamer_any.empty()) {
        return nullptr;
    }
    auto streamer = streamer_any.as<std::shared_ptr<genai::VideoStreamerVariant>>();
    return (streamer && is_active_video_streamer(*streamer)) ? streamer : nullptr;
}

void VAEDecoderModule::run() {
    prepare_inputs();
    // A run that starts a clip (whole-clip mode, or chunk 0) re-arms the stream even when this run's
    // streamer turns out to be inactive, so a stop from a previous clip never leaks into this one.
    const bool per_chunk = exists_input("latent_frame_offset");
    const bool starts_clip = !per_chunk || current_latent_frame_offset() == 0;
    if (starts_clip) {
        m_stream_done = false;
    }

    const auto streamer = active_video_streamer();
    if (per_chunk && starts_clip && !streamer) {
        // Long videos only leave the pipeline through 'video_streamer' (see config_long_video.yaml);
        // 'video' is just this chunk's frames, so without a consumer they are decoded and dropped.
        PIPELINE_WARN(
            "VAEDecoderModule[%s]: per-chunk mode without an active 'video_streamer': each chunk's frames are "
            "only published on the 'video' output, so unless a downstream module consumes it the decoded video "
            "is discarded",
            module_desc->name.c_str());
    }
    if (streamer && m_drop_video_when_streaming && !per_chunk) {
        run_streaming_whole_clip(*streamer);
        return;
    }

    // Decode failures deliberately propagate to generate(); end() is not guaranteed on a failed clip.
    // Application-owned sinks handle their own cleanup; no cross-iteration recovery is attempted here.
    OPENVINO_ASSERT(m_decoder != nullptr, "VAEDecoderModule[", module_desc->name, "]: VAE model not loaded");
    prepare_inputs();
    ov::Tensor image;
    {
        PROFILE(pm, "vae infer");
        image = decode_clip(nullptr);
    }
    this->outputs.at(kOutputPort).data = image;
    if (streamer) {
        stream_decoded_chunk(*streamer);
        if (m_drop_video_when_streaming) {
            // The chunk is already with the application; do not keep it alive on the output port.
            assign_any(this->outputs.at(kOutputPort).data, ov::Any{});
        }
    }
}

void VAEDecoderModule::end_stream(const genai::VideoStreamerVariant& streamer,
                                           const std::string& write_error) {
    std::string error;
    finish_video_stream(streamer, error);
    m_stream_done = true;
    if (!write_error.empty()) {
        throw InferenceError("VAEDecoderModule[" + module_desc->name +
                             "]: video_streamer write() failed: " + write_error);
    }
    if (!error.empty()) {
        throw InferenceError("VAEDecoderModule[" + module_desc->name + "]: video_streamer end() failed: " + error);
    }
}

void VAEDecoderModule::run_streaming_whole_clip(const genai::VideoStreamerVariant& streamer) {
    OPENVINO_ASSERT((m_decoder != nullptr), "VAEDecoderModule[", module_desc->name, "]: VAE model not loaded");
    prepare_inputs();

    std::string error;
    const FrameSink sink = [&](const ov::Tensor& frames) {
        const genai::StreamingStatus status = dispatch_video_chunk(streamer, frames, error);
        if (status != genai::StreamingStatus::RUNNING) {
            PIPELINE_INFO(
                "VAEDecoderModule[%s]: video_streamer asked to stop; ending the stream and skipping the rest of the "
                "clip",
                module_desc->name.c_str());
            return false;
        }
        return true;
    };
    {
        PROFILE(pm, "vae infer");
        // A decode failure aborts the run directly, even after some frames were delivered.
        // end() signals completion/STOP, not recovery of a failed clip.
        (void)decode_clip(&sink);
    }
    end_stream(streamer, error);
    // Nothing was assembled, so there is nothing to publish.
    assign_any(this->outputs.at(kOutputPort).data, ov::Any{});
}

void VAEDecoderModule::stream_decoded_chunk(const genai::VideoStreamerVariant& streamer) {
    if (m_stream_done) {
        return;
    }

    // Empty (unwired or loop-seeded) means "last chunk", so a stream that never produces a real flag
    // is still finalized. Whole-clip mode: every run is a complete clip.
    bool has_more = false;
    if (exists_input("has_more") && exists_input("latent_frame_offset")) {
        const ov::Any& has_more_any = this->inputs["has_more"].data;
        has_more = !has_more_any.empty() && has_more_any.as<int>() != 0;
    }

    const ov::Tensor& chunk = this->outputs.at(kOutputPort).data.as<ov::Tensor>();
    std::string error;
    const genai::StreamingStatus status = dispatch_video_chunk(streamer, chunk, error);
    const bool stop_requested = status != genai::StreamingStatus::RUNNING;
    if (stop_requested) {
        PIPELINE_INFO(
            "VAEDecoderModule[%s]: video_streamer asked to stop; ending the stream, later chunks of this "
            "clip are not delivered",
            module_desc->name.c_str());
    }
    if (stop_requested || !has_more) {
        end_stream(streamer, error);
    }
}

}  // namespace ov::pipeline
