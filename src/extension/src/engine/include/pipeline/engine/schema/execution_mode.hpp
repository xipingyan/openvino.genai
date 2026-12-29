// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Execution mode definitions — canonical public header.
//
// Note: module types are identified by plain strings (see `ModuleFactory` /
// `IBaseModuleDesc::type_name`); there is no enum registry for module types. This
// header only defines the pipeline-scheduling `ExecutionMode` enum.

#pragma once

#include <ostream>
#include <string>

namespace ov {
namespace pipeline {

// Formal execution mode for pipeline scheduling.
enum class ExecutionMode : int { INHERIT = 0, SERIAL = 1, PARALLEL = 2 };

struct ExecutionModeConverter {
    static std::string toString(ExecutionMode mode);
    static ExecutionMode fromString(const std::string& str);
};

inline std::ostream& operator<<(std::ostream& os, ExecutionMode mode) {
    return os << ExecutionModeConverter::toString(mode);
}

}  // namespace pipeline
}  // namespace ov
