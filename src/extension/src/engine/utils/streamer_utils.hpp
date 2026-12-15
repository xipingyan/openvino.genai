// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// streamer_utils.hpp — predicates for ov::genai::StreamerVariant,
//                      ov::pipeline::AudioStreamerVariant and
//                      ov::pipeline::VideoStreamerVariant.
//
// Shared by both the facade layer (genai_vlm_pipeline.cpp, genai_omni_pipeline.cpp)
// and the modules layer (token_queue_streamer.hpp, llm_inference_cb_module.cpp,
// text_to_speech_module.cpp, …) so neither layer needs to duplicate the same
// "is this streamer actually callable?" logic.
//
// NOTE: StreamerVariant is defined in openvino/genai/llm_pipeline.hpp as:
//   using StreamerVariant = std::variant<
//       std::function<StreamingStatus(std::string)>,
//       std::shared_ptr<StreamerBase>,
//       std::monostate>;
// This header only requires streamer_base.hpp (for StreamerBase/StreamingStatus)
// and spells out the variant alternatives explicitly, avoiding the heavyweight
// llm_pipeline.hpp include at the engine layer.
//
// NOTE: AudioStreamerVariant and its associated types are defined in
//   engine/utils/genai_audio_streamer_types.hpp (engine-safe, no facade dep).
// The public facade header pipeline/facade/genai_omni_types.hpp
// re-exports them from there.

#pragma once

#include "pipeline/engine/utils/genai_streamer_types.hpp"

#include "openvino/genai/streamer_base.hpp"

#include <functional>
#include <memory>
#include <string>
#include <variant>

namespace ov {
namespace pipeline {

/// Returns true when @p sv represents an actively callable streamer.
///
/// ov::genai::StreamerVariant is a std::variant of three alternatives:
///   - std::function<StreamingStatus(string)> — callback; may be default-constructed (empty/falsy)
///   - std::shared_ptr<StreamerBase>          — object; may be nullptr
///   - std::monostate                         — explicitly "no streamer"
///
/// std::monostate is the canonical sentinel, but StreamerVariant{} default-
/// constructs to the std::function alternative with an empty callable — calling
/// it throws std::bad_function_call.  A null shared_ptr dereferences to UB.
/// This predicate normalises all three "do nothing" forms to false.
///
/// The template parameter accepts any variant with the same three alternatives
/// (i.e. ov::genai::StreamerVariant), without requiring llm_pipeline.hpp.
template <typename StreamerVariantT>
inline bool is_active_streamer(const StreamerVariantT& sv) {
    using Fn = std::function<ov::genai::StreamingStatus(std::string)>;
    using Base = std::shared_ptr<ov::genai::StreamerBase>;

    if (std::holds_alternative<std::monostate>(sv)) {
        return false;
    }
    if (const auto* fn = std::get_if<Fn>(&sv)) {
        return static_cast<bool>(*fn);  // false when the callable object is empty
    }
    if (const auto* base = std::get_if<Base>(&sv)) {
        return (*base) != nullptr;  // false when the pointer is null
    }
    return false;
}

/// Normalise @p sv so that inactive alternatives are canonical std::monostate{}.
///
/// An empty std::function or null shared_ptr<StreamerBase> are not safely
/// invocable.  Collapsing them to monostate here means every downstream site
/// (make_streamer, CombinedStreamer::write, etc.) can rely on a clean value
/// without repeating the same defensiveness.
template <typename StreamerVariantT>
inline StreamerVariantT normalize_streamer(StreamerVariantT sv) {
    if (!is_active_streamer(sv)) {
        return std::monostate{};
    }
    return sv;
}

// ---------------------------------------------------------------------------
// AudioStreamerVariant predicates
// ---------------------------------------------------------------------------

/// Returns true when @p av represents an actively callable audio streamer.
///
/// ov::pipeline::AudioStreamerVariant is a std::variant of three alternatives:
///   - std::monostate                                         — no streamer (default)
///   - std::function<StreamingStatus(const ov::Tensor&)>     — callback; may be empty
///   - std::shared_ptr<AudioStreamerBase>                     — object; may be nullptr
///
/// This mirrors is_active_streamer() for the text StreamerVariant.
inline bool is_active_audio_streamer(const genai::AudioStreamerVariant& av) {
    using Fn = std::function<ov::genai::StreamingStatus(const ov::Tensor&)>;
    using Base = std::shared_ptr<genai::AudioStreamerBase>;

    if (std::holds_alternative<std::monostate>(av)) {
        return false;
    }
    if (const auto* fn = std::get_if<Fn>(&av)) {
        return static_cast<bool>(*fn);  // false when the callable object is empty
    }
    if (const auto* base = std::get_if<Base>(&av)) {
        return (*base) != nullptr;  // false when the pointer is null
    }
    return false;
}

/// Normalise @p av so that inactive alternatives are canonical std::monostate{}.
///
/// An empty std::function or null shared_ptr<AudioStreamerBase> are not safely
/// invocable.  Collapsing them to monostate here means every downstream site
/// can rely on a clean value without repeating the same defensiveness.
inline genai::AudioStreamerVariant normalize_audio_streamer(genai::AudioStreamerVariant av) {
    if (!is_active_audio_streamer(av)) {
        return std::monostate{};
    }
    return av;
}

// ---------------------------------------------------------------------------
// VideoStreamerVariant predicates and dispatch
// ---------------------------------------------------------------------------

/// Returns true when @p vv represents an actively callable video streamer (see
/// is_active_audio_streamer(); the two variants have the same three alternatives).
inline bool is_active_video_streamer(const genai::VideoStreamerVariant& vv) {
    using Base = std::shared_ptr<genai::VideoStreamerBase>;

    if (std::holds_alternative<std::monostate>(vv)) {
        return false;
    }
    if (const auto* fn = std::get_if<genai::VideoStreamerCallback>(&vv)) {
        return static_cast<bool>(*fn);
    }
    if (const auto* base = std::get_if<Base>(&vv)) {
        return (*base) != nullptr;
    }
    return false;
}

/// Collapse every inactive form (empty callback, null object) to std::monostate{}.
inline genai::VideoStreamerVariant normalize_video_streamer(genai::VideoStreamerVariant vv) {
    if (!is_active_video_streamer(vv)) {
        return std::monostate{};
    }
    return vv;
}

/// Deliver one chunk of frames to @p vv. Streaming callbacks must never throw into the pipeline
/// engine, so an exception escaping the streamer is converted into STOP and its message stored in
/// @p error (left untouched on success). An inactive streamer reports RUNNING and does nothing.
inline genai::StreamingStatus dispatch_video_chunk(const genai::VideoStreamerVariant& vv,
                                                   const ov::Tensor& frames,
                                                   std::string& error) {
    if (!is_active_video_streamer(vv)) {
        return genai::StreamingStatus::RUNNING;
    }
    try {
        if (const auto* fn = std::get_if<genai::VideoStreamerCallback>(&vv)) {
            return (*fn)(frames);
        }
        return std::get<std::shared_ptr<genai::VideoStreamerBase>>(vv)->write(frames);
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unknown exception";
    }
    return genai::StreamingStatus::STOP;
}

/// Signal end-of-stream to @p vv. Only the object form has an end hook; a plain callback has
/// nothing to notify. Exceptions are swallowed and their message stored in @p error, as for
/// dispatch_video_chunk().
inline void finish_video_stream(const genai::VideoStreamerVariant& vv, std::string& error) {
    const auto* base = std::get_if<std::shared_ptr<genai::VideoStreamerBase>>(&vv);
    if (base == nullptr || *base == nullptr) {
        return;
    }
    try {
        (*base)->end();
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unknown exception";
    }
}

}  // namespace pipeline
}  // namespace ov
