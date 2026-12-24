// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Minimal .safetensors reader: u64 LE header size + JSON header + raw tensor bytes.

#pragma once

#include "openvino/runtime/tensor.hpp"

#include <filesystem>
#include <map>
#include <string>

namespace ov {
namespace pipeline {
namespace utils {

/// Reads every tensor of a .safetensors file into host tensors (data is copied). Supports F64/F32/F16/BF16, I64/I32/
/// I16/I8 and U8/BOOL; throws on a malformed header, an unsupported dtype or out-of-range data offsets.
std::map<std::string, ov::Tensor> read_safetensors(const std::filesystem::path& path);

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
