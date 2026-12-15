// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

#include "openvino/core/any.hpp"

namespace ov {
namespace genai {
namespace detail {

/**
 * Validates `value` against the canonical value set and returns a normalized copy: narrow integers become int64_t /
 * uint64_t, float becomes double, containers are rebuilt recursively. Throws ov::Exception with the key path
 * (rooted at `path`) for any other type. GenericStreamerCallback is accepted here.
 */
ov::AnyMap canonicalize_inputs(const ov::AnyMap& value, const std::string& path);

/**
 * Validates and re-creates the extension output inside the host DSO: every ov::Any wrapper is rebuilt, tensors are
 * bound to `library` so the extension code outlives them, empty tensors are dropped from maps. Callbacks are rejected.
 */
ov::AnyMap rewrap_outputs(const ov::AnyMap& value, const std::shared_ptr<void>& library, const std::string& path);

}  // namespace detail
}  // namespace genai
}  // namespace ov
