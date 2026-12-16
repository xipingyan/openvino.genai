// Copyright (C) 2026 Intel Corporation
//
// genai_streamer_types.hpp — lightweight definition of ov::genai::StreamerVariant.
//
// Motivation
// ----------
// The canonical definition of StreamerVariant lives in the upstream header
// openvino/genai/llm_pipeline.hpp.  In this repository that path is shadowed by
// src/cpp/include/openvino/genai/llm_pipeline.hpp, which forwards into the
// pipeline facade layer (genai_types.hpp, genai_llm_pipeline.hpp).
// Any module or engine header that includes llm_pipeline.hpp therefore gains an
// accidental modules→facade (or engine→facade) dependency, which is forbidden by
// the architecture rules enforced in scripts/check_architecture.py.
//
// This header provides StreamerVariant using only streamer_base.hpp (which is
// an upstream leaf header and is NOT shadowed).  The three alternatives of the
// variant are identical to the upstream definition:
//
//   std::variant<
//       std::function<StreamingStatus(std::string)>,   // callback
//       std::shared_ptr<StreamerBase>,                 // object
//       std::monostate>                                // no-op sentinel
//
// SYNC RULE: If the upstream llm_pipeline.hpp changes the StreamerVariant
// definition, this header must be updated to match.  The sync is verified by
// scripts/check_genai_types_sync.py (same script that checks genai_types.hpp).
//
// Usage
// -----
// Replace:
//   #include "openvino/genai/llm_pipeline.hpp"   // pulls in shadow → facade
// With:
//   #include "pipeline/engine/utils/genai_streamer_types.hpp"   // module/engine safe
//
// The type ov::genai::StreamerVariant is then available without any facade dep.

// genai_audio_streamer_types.hpp — lightweight definition of
//   ov::pipeline::AudioStreamerBase,
//   ov::pipeline::AudioStreamerCallback,
//   ov::pipeline::AudioStreamerVariant.
//
// Motivation
// ----------
// The canonical definitions of these types live in the public facade header
// pipeline/facade/genai_omni_types.hpp.  That header pulls in
// facade-layer includes (genai_types.hpp, openvino/genai/generation_config.hpp,
// etc.) which create an engine→facade or modules→facade dependency — both
// forbidden by the architecture rules in scripts/check_architecture.py.
//
// This header provides the same three types using only engine-safe includes:
//   - openvino/genai/streamer_base.hpp   (upstream leaf, not shadowed)
//   - openvino/runtime/tensor.hpp        (upstream leaf, not shadowed)
//
// The public facade header (genai_omni_types.hpp) includes this file and uses
// the types directly, so there is exactly one definition in the binary.
//
// SYNC RULE: If AudioStreamerVariant's alternatives ever change in the facade
// layer, update this file to match and rerun scripts/check_genai_types_sync.py.
//
// Usage
// -----
// Replace (in engine / module headers):
//   #include "pipeline/facade/genai_omni_types.hpp"
// With:
//   #include "engine/utils/genai_audio_streamer_types.hpp"
//
// The types ov::pipeline::AudioStreamerBase, AudioStreamerCallback, and
// AudioStreamerVariant are then available without any facade dependency.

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

}  // namespace genai

namespace pipeline {
// Pipeline-owned spelling for omni facade consumers that state ov::pipeline
// types directly (shadow-header removal, shadow-header removal). Note: the
// ov::genai::OmniSpeechStreamerVariant name is intentionally NOT aliased here —
// in release-closure TUs that name is owned by the real upstream
// openvino/genai/omni/speech_streamer_base.hpp with a different variant shape.
using OmniSpeechStreamerVariant = genai::AudioStreamerVariant;
}  // namespace pipeline

}  // namespace ov
