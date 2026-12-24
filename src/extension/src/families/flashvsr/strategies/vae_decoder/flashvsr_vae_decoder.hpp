// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// FlashVSR strategy of the `VAEDecoderModule` capability (model_type `flashvsr`): decodes the denoiser's latents with
// the streaming `tc_decoder` (see flashvsr_tc_decoder.hpp) and optionally delivers the frames to a video streamer.

#pragma once

#include "capabilities/capability.hpp"
#include "engine/schema/module_spec.hpp"
#include "pipeline/engine/utils/genai_streamer_types.hpp"

#include "openvino/core/any.hpp"
#include "openvino/runtime/tensor.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace ov::pipeline::flashvsr {

class FlashvsrTcDecoder;

class FlashvsrVaeDecoder final : public CapabilityStrategy {
public:
    static constexpr const char* kModelType = "flashvsr";

    /// Everything FlashVSR adds to the capability's common spec.
    static void extend_spec(ModuleSpec& spec);

    explicit FlashvsrVaeDecoder(ModuleHost& host);
    ~FlashvsrVaeDecoder() override;

    /// Descriptor/param resolution only; the decoder is compiled by acquire_weights().
    bool initialize() override;

    // Per-run offload is allowed only when the decoder need not carry mem state between runs.
    bool supports_dynamic_weights() const override;
    const char* dynamic_weights_unsupported_reason() const override;
    bool acquire_weights() override;
    void release_weights() override;
    bool outputs_need_detach() const override;

    // Decodes, publishes 'video', and forwards the result to the optional 'video_streamer' input.
    // With `drop_video_output_when_streaming` (default true) and an active streamer 'video' is left EMPTY, and a
    // whole-clip run does not even assemble the clip: its frames are streamed one decoder call at
    // a time (see FlashvsrTcDecoder::decode's `on_frames`).
    void run() override;

private:
    // Frame sink of FlashvsrTcDecoder::decode (same type as FlashvsrTcDecoder::FrameSink): receives
    // each piece of frames, returns false to stop decoding.
    using FrameSink = std::function<bool(const ov::Tensor&)>;

    // Decodes this run's inputs. With a sink the frames are streamed to it and the returned tensor
    // is empty; without one the whole (chunk's) frames are returned.
    ov::Tensor decode_clip(const FrameSink* on_frames);

    // 0 for an empty/undeclared 'latent_frame_offset' (whole clip, or the first chunk).
    int64_t current_latent_frame_offset();
    // The 'video_streamer' input when one is supplied and callable, else nullptr.
    std::shared_ptr<pipeline::VideoStreamerVariant> active_video_streamer();
    // Delivers the chunk published on 'video' to `streamer` (per-chunk mode, or whole-clip keep mode).
    void stream_decoded_chunk(const pipeline::VideoStreamerVariant& streamer);
    // Whole-clip + drop: decode straight into `streamer` without assembling the clip.
    void run_streaming_whole_clip(const pipeline::VideoStreamerVariant& streamer);
    void end_stream(const pipeline::VideoStreamerVariant& streamer, const std::string& write_error = {});

    ModuleHost& m_host;
    std::shared_ptr<FlashvsrTcDecoder> m_decoder;
    // Resolved once in initialize(); acquire_weights() can then reload without re-reading
    // the descriptor during an engine-owned run.
    std::filesystem::path m_bundle_dir;
    std::string m_device;
    ov::AnyMap m_compile_properties;
    int64_t m_expected_chunk_latent_frames = 0;
    int64_t m_target_video_height = 0;
    int64_t m_target_video_width = 0;
    // `m_target_video_*` stay the YAML initial resolution; `m_last_video_*` (runtime state, 0 until the first
    // successful run of a static decoder) is the resolution the last run used, which acquire_weights()
    // prefers on a reload.
    int64_t m_last_video_height = 0;
    int64_t m_last_video_width = 0;
    // True once the current clip's stream was ended (last chunk delivered, or the streamer asked to
    // stop). Reset when a new clip starts, so the same module instance can serve several generate()s.
    bool m_stream_done = false;
    // `drop_video_output_when_streaming` (default true): an active streamer replaces the 'video' output.
    bool m_drop_video_when_streaming = false;
};

}  // namespace ov::pipeline::flashvsr
