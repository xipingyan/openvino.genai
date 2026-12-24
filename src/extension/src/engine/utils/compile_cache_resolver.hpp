// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Resolves the optional "cache_dir" module param into an ov::cache_dir compile property.
// The result is passed to each compile_model() call; the host ov::Core is never configured (G10).

#pragma once

#include "pipeline/engine/schema/module_desc.hpp"

#include "openvino/core/any.hpp"

namespace ov {
namespace pipeline {
namespace utils {

/// Merges `ov::cache_dir` into `properties` from the optional "cache_dir" param. Opt-in: an absent or empty param
/// leaves `properties` unchanged. A relative value is resolved against the pipeline.yaml directory (the model bundle),
/// not the process working directory.
ov::AnyMap with_cache_dir_property(const IBaseModuleDesc& desc, ov::AnyMap properties = {});

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
