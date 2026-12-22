// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// genai_streamer_types.hpp — lightweight definition of the engine's streamer types.
//
// Text:
//   ov::genai::StreamerVariant — the canonical definition lives in the upstream header
//   openvino/genai/llm_pipeline.hpp. Any engine or module header that included that path would gain an
//   engine→facade dependency, which the architecture rule G15 forbids. This header spells the same three
//   alternatives out using only openvino/genai/streamer_base.hpp (an upstream leaf header):
//       std::variant<
//           std::function<StreamingStatus(std::string)>,   // callback
//           std::shared_ptr<StreamerBase>,                 // object
//           std::monostate>                                // no-op sentinel
//   The variant is declared once, here: include this header instead of llm_pipeline.hpp.
//
// Audio / video (pipeline private):
//   ov::pipeline::AudioStreamerBase, AudioStreamerCallback, AudioStreamerVariant and their video
//   counterparts are engine types, not public GenAI API. They live in the private ov::pipeline namespace
//   defined here (they own no facade header), so nothing outside the engine — and nothing a user of
//   libopenvino_genai would link against — depends on them.

#pragma once

#include "openvino/genai/streamer_base.hpp"

#include <functional>
#include <memory>
#include <string>
#include <variant>

namespace ov {
namespace genai {

// StreamerVariant: mirrors the upstream definition from llm_pipeline.hpp.
// Alternatives, in order:
//   [0] std::function<StreamingStatus(std::string)> — text callback
//   [1] std::shared_ptr<StreamerBase>               — object-based streamer
//   [2] std::monostate                              — no streamer (sentinel)
//
// NOTE: StreamerVariant{} default-constructs to alternative [0] with an empty
// callable.  Prefer std::monostate{} as the explicit "no streamer" value, or
// use ov::pipeline::normalize_streamer() (streamer_utils.hpp) to collapse all
// inactive forms to monostate before passing to downstream sinks.
using StreamerVariant =
    std::variant<std::function<StreamingStatus(std::string)>, std::shared_ptr<StreamerBase>, std::monostate>;

}  // namespace genai

namespace pipeline {

// ---------------------------------------------------------------------------
// AudioStreamerBase — OOP interface for streaming PCM audio chunks.
// Symmetric to ov::genai::StreamerBase but receives ov::Tensor chunks instead
// of decoded token strings.
// ---------------------------------------------------------------------------
class AudioStreamerBase {
public:
    /// Called with each PCM audio chunk (shape [N], element f32, native sample rate).
    /// Return STOP to abort generation early; RUNNING to continue.
    virtual ov::genai::StreamingStatus write(const ov::Tensor& audio_chunk) = 0;

    /// Called once after the last chunk to signal end-of-stream.
    virtual void end() = 0;

    virtual ~AudioStreamerBase() = default;
};

// ---------------------------------------------------------------------------
// AudioStreamerCallback — functional alternative to AudioStreamerBase.
// ---------------------------------------------------------------------------
using AudioStreamerCallback = std::function<ov::genai::StreamingStatus(const ov::Tensor&)>;

// ---------------------------------------------------------------------------
// AudioStreamerVariant — holds any of the three streaming modes:
//   [0] std::monostate            — no audio streamer (default, no-op)
//   [1] AudioStreamerCallback     — lightweight lambda / function object
//   [2] shared_ptr<AudioStreamerBase> — OOP subclass
//
// std::monostate is first so default construction yields the no-op state
// (unlike ov::genai::StreamerVariant where the callback alternative is first).
// ---------------------------------------------------------------------------
using AudioStreamerVariant = std::variant<std::monostate, AudioStreamerCallback, std::shared_ptr<AudioStreamerBase>>;

// ---------------------------------------------------------------------------
// VideoStreamerBase — OOP interface for streaming decoded video chunks.
// Symmetric to AudioStreamerBase, but with an explicit end-of-stream hook that matters here:
// a video container cannot be finalized until the last chunk has been seen.
// ---------------------------------------------------------------------------
class VideoStreamerBase {
public:
    /// Called with each decoded chunk of consecutive frames: u8 tensor, layout [1, 3, F, H, W]
    /// (batch, RGB channel, frame, height, width), F >= 1. Chunks arrive in playback order.
    /// The tensor is only guaranteed valid for the duration of the call; copy it to retain it.
    /// Return STOP to ask the producer to stop emitting further chunks; RUNNING to continue.
    /// FlashVSR reports a thrown exception to the generate() caller after attempting end().
    virtual ov::genai::StreamingStatus write(const ov::Tensor& frames) = 0;

    /// Called once after normal completion (or STOP) to signal end-of-stream. Not guaranteed on
    /// pipeline/decode failure, even after partial delivery: the error propagates to the caller,
    /// and the application owns sink cleanup. This is not an error-recovery hook.
    /// FlashVSR propagates an end() failure unless a write() failure already takes precedence.
    virtual void end() = 0;

    virtual ~VideoStreamerBase() = default;
};

// ---------------------------------------------------------------------------
// VideoStreamerCallback — functional alternative to VideoStreamerBase. It has no end-of-stream
// notification; use VideoStreamerBase when the sink needs one.
// ---------------------------------------------------------------------------
using VideoStreamerCallback = std::function<ov::genai::StreamingStatus(const ov::Tensor&)>;

// ---------------------------------------------------------------------------
// VideoStreamerVariant — same three streaming modes as AudioStreamerVariant (monostate first so
// default construction yields the no-op state). Distinct from AudioStreamerVariant on purpose: a
// port's declared type is checked against the payload's runtime type, so the two must differ.
// ---------------------------------------------------------------------------
using VideoStreamerVariant = std::variant<std::monostate, VideoStreamerCallback, std::shared_ptr<VideoStreamerBase>>;

}  // namespace pipeline
}  // namespace ov
