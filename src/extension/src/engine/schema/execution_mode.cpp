// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/schema/execution_mode.hpp"

#include "engine/core/exceptions.hpp"

#include <string>

namespace ov {
namespace pipeline {

std::string ExecutionModeConverter::toString(ExecutionMode mode) {
    switch (mode) {
        case ExecutionMode::INHERIT:
            return "inherit";
        case ExecutionMode::SERIAL:
            return "serial";
        case ExecutionMode::PARALLEL:
            return "parallel";
    }
    throw PipelineException("Unknown ExecutionMode value: " + std::to_string(static_cast<int>(mode)));
}

ExecutionMode ExecutionModeConverter::fromString(const std::string& str) {
    if (str == "inherit") {
        return ExecutionMode::INHERIT;
    }
    if (str == "serial") {
        return ExecutionMode::SERIAL;
    }
    if (str == "parallel") {
        return ExecutionMode::PARALLEL;
    }
    throw PipelineException("Unknown ExecutionMode string: '" + str +
                            "'. Valid values: 'inherit', 'serial', 'parallel'.");
}

}  // namespace pipeline
}  // namespace ov
