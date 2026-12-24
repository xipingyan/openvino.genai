// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Shared environment-variable value helpers. Previously duplicated as a
// static member on ProviderHost (engine/registry) and a local static in
// worker_client.cpp (backend_genai_pkg).

#pragma once

namespace ov::pipeline {
namespace env_utils {

/// Case-insensitive "none" check used for the kill-switch env vars
/// (PIPELINE_MODEL_PROVIDER_PATH=none, PIPELINE_OV_RELEASE_DIR=none,
/// PIPELINE_GENAI_PKG_WORKER_PATH=none). Returns false for nullptr and for
/// the empty string. Does NOT trim: " none " is NOT none.
bool value_equals_none_ci(const char* value);

}  // namespace env_utils
}  // namespace ov::pipeline
