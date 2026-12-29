// Copyright (C) 2026 Intel Corporation
//
// Public request-mode types shared by the pipeline engine and facade layers.
// Defined in the engine include tree so the facade can depend on it without the
// engine ever depending on the facade.

#pragma once

#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"

#include <cctype>
#include <cstdint>
#include <string>

namespace ov {
namespace pipeline {

/// Lifecycle status of a request submitted through the request-mode API.
enum class RequestStatus {
    WAITING,    ///< Admitted to the engine queue, not yet advanced.
    PREPARING,  ///< A preparation worker is building request-module inputs.
    READY,      ///< Prefix preparation completed; ready for backend admission.
    RUNNING,    ///< Handed to the request-capable module and being generated.
    FINISHED,   ///< Completed successfully; outputs are available.
    CANCELLED,  ///< Cancelled before completion.
    FAILED,     ///< Terminated by an error; error_message is populated.
};

/// Execution mode of a pipeline instance, fixed at construction time and
/// selected through the facade properties key returned by
/// pipeline_mode_property_key(). The two values map directly to the facade API
/// family the caller uses.
enum class PipelineMode {
    GENERATE,  ///< Blocking, whole-graph generate(). The default.
    REQUEST,   ///< Continuous-batching request API: add_request()/step()/read().
};

/// Convert a PipelineMode to its canonical lowercase string.
inline std::string to_string(PipelineMode mode) {
    switch (mode) {
        case PipelineMode::GENERATE:
            return "generate";
        case PipelineMode::REQUEST:
            return "request";
    }
    return "generate";
}

/// Parse a PipelineMode from a string (case-insensitive). Throws on an
/// unrecognised value.
inline PipelineMode pipeline_mode_from_string(std::string value) {
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (value == "generate") {
        return PipelineMode::GENERATE;
    }
    if (value == "request") {
        return PipelineMode::REQUEST;
    }
    OPENVINO_THROW("Invalid pipeline_mode '", value, "'. Valid values: 'generate', 'request'.");
}

/// Well-known facade properties key selecting the pipeline execution mode.
inline const char* pipeline_mode_property_key() {
    return "pipeline_mode";
}

/// Extract and REMOVE the pipeline_mode entry from a properties map. Accepts
/// either a PipelineMode value or a string ("generate"/"request"). Defaults to
/// GENERATE when absent. The key is erased so the control property never
/// propagates to downstream module/backend property consumers.
inline PipelineMode extract_pipeline_mode(ov::AnyMap& properties) {
    const auto it = properties.find(pipeline_mode_property_key());
    if (it == properties.end()) {
        return PipelineMode::GENERATE;
    }
    PipelineMode mode = PipelineMode::GENERATE;
    const ov::Any& value = it->second;
    if (value.is<PipelineMode>()) {
        mode = value.as<PipelineMode>();
    } else if (value.is<std::string>()) {
        mode = pipeline_mode_from_string(value.as<std::string>());
    } else if (value.is<const char*>()) {
        mode = pipeline_mode_from_string(std::string(value.as<const char*>()));
    } else {
        OPENVINO_THROW("Property 'pipeline_mode' must be a PipelineMode or a string ('generate'/'request').");
    }
    properties.erase(it);
    return mode;
}

/// Final result of a request-mode job.
struct PipelineRequestResult {
    uint64_t request_id = 0;
    ov::AnyMap outputs;
    RequestStatus status = RequestStatus::WAITING;
    std::string error_message;
};

}  // namespace pipeline
}  // namespace ov
