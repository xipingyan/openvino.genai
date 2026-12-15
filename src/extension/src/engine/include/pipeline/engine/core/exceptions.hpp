// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/except.hpp"

#include <string>

namespace ov {
namespace pipeline {

class PipelineException : public ov::Exception {
public:
    explicit PipelineException(const std::string& what_arg) : ov::Exception(what_arg) {}
};

class YamlParseException : public PipelineException {
public:
    explicit YamlParseException(const std::string& msg) : PipelineException("[YamlParseException] " + msg) {}
};

class ModuleNotFoundError : public PipelineException {
public:
    explicit ModuleNotFoundError(const std::string& msg) : PipelineException("[ModuleNotFoundError] " + msg) {}
};

class BackendError : public PipelineException {
public:
    explicit BackendError(const std::string& msg) : PipelineException("[BackendError] " + msg) {}
};

// A GenAI.PKG CREATE failure classified as "unsupported" (backend/model/device/API
// not supported by the worker). This is the ONLY fallback-eligible CREATE error
// category besides worker-unavailability; every other CREATE failure throws
// BackendError and is NOT silently retried on the in-process GenAI.MX path.
class GenAiPkgUnsupportedError : public BackendError {
public:
    explicit GenAiPkgUnsupportedError(const std::string& msg) : BackendError(msg) {}
};

class InferenceError : public PipelineException {
public:
    explicit InferenceError(const std::string& msg) : PipelineException("[InferenceError] " + msg) {}
};

class ConcurrentGenerateError : public PipelineException {
public:
    explicit ConcurrentGenerateError(const std::string& msg) : PipelineException("[ConcurrentGenerateError] " + msg) {}
};

}  // namespace pipeline
}  // namespace ov
