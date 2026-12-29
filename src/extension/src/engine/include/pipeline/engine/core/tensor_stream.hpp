// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// ITensorSource / ITensorSink — the generic, application-supplied, per-iteration data boundary
// for a LoopModule loop body.
//
// The engine core has ZERO knowledge of where a loop's per-tick data actually comes from or goes
// to (a live microphone, a WAV file, a frame directory, a network stream, a speaker, ...). It only
// ever sees these two tiny interfaces, injected as opaque std::shared_ptr handles that flow
// through ordinary pipeline ports (DataType::TensorSourcePtr / DataType::TensorSinkPtr) exactly
// like ov::genai::StreamerVariant already does for text_streamer ports. StreamSourceModule and
// StreamSinkModule (modules/utility/stream_io/) are the two generic modules that consume these
// handles inside a LoopModule's `sub_modules:` body, calling next()/push() once per iteration.
//
// The concrete implementation is entirely the application's concern -- see
// samples/cpp/minicpmo_duplex/minicpmo_duplex_sample.cpp for microphone/WAV/frame-directory
// sources and speaker/WAV-file sinks.

#pragma once

#include "openvino/core/any.hpp"

namespace ov {
namespace pipeline {

/// One iteration's worth of data pulled from an ITensorSource.
struct TensorStreamItem {
    /// This iteration's value. May legitimately be empty (e.g. a zero-length audio chunk, or an
    /// empty text turn) -- an empty value is NOT the same thing as has_more == false.
    ov::Any value;
    /// false marks this as the LAST item the source will ever produce; the loop should stop after
    /// this iteration. true (default) means the stream continues.
    bool has_more = true;
};

/// Pull-based per-iteration data source, injected into a LoopModule body via a StreamSourceModule.
class ITensorSource {
public:
    virtual ~ITensorSource() = default;

    /// Returns this iteration's data. Called exactly once per LoopModule iteration; a real-time
    /// implementation (e.g. wrapping a live microphone) is expected to block here until the next
    /// tick's data is actually available, which is what paces the loop in real time.
    virtual TensorStreamItem next() = 0;
};

/// Push-based per-iteration data sink, injected into a LoopModule body via a StreamSinkModule.
class ITensorSink {
public:
    virtual ~ITensorSink() = default;

    /// Delivers this iteration's value. Called exactly once per LoopModule iteration, synchronously,
    /// on the same wall-clock tick the value was produced -- a real-time implementation (e.g.
    /// writing to a speaker) plays/streams it out immediately, not after the whole session ends.
    virtual void push(const ov::Any& value) = 0;
};

}  // namespace pipeline
}  // namespace ov
