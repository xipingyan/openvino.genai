// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// streamer_utils.hpp — predicates for ov::genai::StreamerVariant,
//                      ov::pipeline::AudioStreamerVariant and
//                      ov::pipeline::VideoStreamerVariant.
//
// Shared by the entry layer (pipeline_runner.cpp) and the modules layer (vae_decoder and the other
// capability strategies) so neither duplicates the same "is this streamer actually callable?" logic.
//
// NOTE: StreamerVariant is the upstream name for:
//   using StreamerVariant = std::variant<
//       std::function<StreamingStatus(std::string)>,
//       std::shared_ptr<StreamerBase>,
//       std::monostate>;
// This header spells the alternatives out in genai_streamer_types.hpp, which requires only
// streamer_base.hpp (for StreamerBase/StreamingStatus) and avoids the heavyweight llm_pipeline.hpp
// include at the engine layer.
//
// NOTE: AudioStreamerVariant / VideoStreamerVariant and their associated types are private engine types
// (ov::pipeline), defined in engine/utils/genai_streamer_types.hpp. They are not part of the public
// GenAI API, so no facade header declares them.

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
inline bool is_active_audio_streamer(const pipeline::AudioStreamerVariant& av) {
    using Fn = std::function<ov::genai::StreamingStatus(const ov::Tensor&)>;
    using Base = std::shared_ptr<pipeline::AudioStreamerBase>;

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
inline pipeline::AudioStreamerVariant normalize_audio_streamer(pipeline::AudioStreamerVariant av) {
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
inline bool is_active_video_streamer(const pipeline::VideoStreamerVariant& vv) {
    using Base = std::shared_ptr<pipeline::VideoStreamerBase>;

    if (std::holds_alternative<std::monostate>(vv)) {
        return false;
    }
    if (const auto* fn = std::get_if<pipeline::VideoStreamerCallback>(&vv)) {
        return static_cast<bool>(*fn);
    }
    if (const auto* base = std::get_if<Base>(&vv)) {
        return (*base) != nullptr;
    }
    return false;
}

/// Collapse every inactive form (empty callback, null object) to std::monostate{}.
inline pipeline::VideoStreamerVariant normalize_video_streamer(pipeline::VideoStreamerVariant vv) {
    if (!is_active_video_streamer(vv)) {
        return std::monostate{};
    }
    return vv;
}

/// Deliver one chunk of frames to @p vv. Streaming callbacks must never throw into the pipeline
/// engine, so an exception escaping the streamer is converted into STOP and its message stored in
/// @p error (left untouched on success). An inactive streamer reports RUNNING and does nothing.
inline genai::StreamingStatus dispatch_video_chunk(const pipeline::VideoStreamerVariant& vv,
                                                   const ov::Tensor& frames,
                                                   std::string& error) {
    if (!is_active_video_streamer(vv)) {
        return genai::StreamingStatus::RUNNING;
    }
    try {
        if (const auto* fn = std::get_if<pipeline::VideoStreamerCallback>(&vv)) {
            return (*fn)(frames);
        }
        return std::get<std::shared_ptr<pipeline::VideoStreamerBase>>(vv)->write(frames);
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
inline void finish_video_stream(const pipeline::VideoStreamerVariant& vv, std::string& error) {
    const auto* base = std::get_if<std::shared_ptr<pipeline::VideoStreamerBase>>(&vv);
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
