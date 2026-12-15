// Copyright (C) 2026 Intel Corporation
//
// Debug helper: dump module port values (ov::Tensor / std::vector<ov::Tensor> /
// std::vector<int64_t>) to a
// self-describing binary ".dat" file, so that one expensive module can be replayed in
// isolation from a small single-module YAML config instead of re-running the whole
// pipeline.
//
// Enabled only when PIPELINE_DUMP_DIR is set; otherwise every entry point is a cheap
// no-op and pipeline behaviour is unchanged. The engine hook that drives this skips the
// boundary modules (ParameterModule / ResultModule), whose ports only mirror values already
// dumped under the real producing/consuming module.
//
// ---------------------------------------------------------------------------
// File format (little-endian; version 1)
// ---------------------------------------------------------------------------
//   magic     char[8]  "OVPIPEDT"
//   version   u32      1
//   kind      u32      1 = ov::Tensor, 2 = std::vector<ov::Tensor>, 3 = std::vector<int64_t>
//   count     u32      number of tensors (kind 1/2) or int64 values (kind 3) that follow
//                      (always 1 for kind == 1)
//   reserved  u32      0
//   kind 3 payload: count x i64
//   per tensor (kind 1/2):
//     et_len  u32      length of the element-type name
//     et_name char[et_len]   ov::element::Type::get_type_name() (e.g. "f32")
//     rank    u32      number of dimensions
//     dims    u64[rank]
//     bytes   u64      payload size
//     data    byte[bytes]    raw contiguous element data
//
// The sample-side reader lives in samples/utils/tensor_dat_loader.hpp. Samples may not
// include engine headers, so the two implementations are deliberately separate; the magic
// and version fields plus the round-trip test in
// tests/cpp/unit/samples/test_tensor_dat_dump_load.cpp keep them in sync.

#pragma once

#include "openvino/core/any.hpp"
#include "openvino/runtime/tensor.hpp"

#include <string>
#include <vector>

namespace ov {
namespace pipeline {
namespace tensor_dump {

/// True when PIPELINE_DUMP_DIR is set to a non-empty value. Evaluated once per process.
bool is_dump_enabled();

/// Directory dumps are written to, or an empty string when dumping is disabled.
const std::string& dump_dir();

/// True when `module_name` passes the optional PIPELINE_DUMP_MODULES filter (a
/// comma-separated module-name allow list). Always true when the filter is unset.
bool is_module_selected(const std::string& module_name);

/// Which side of a module a dumped port belongs to.
enum class PortDirection { INPUT, OUTPUT };

/// Build "<dump_dir>/<module_name>.<input|output>.<port_name>.dat". The direction is always
/// part of the name: a module may declare an input and an output with the same port name
/// (for example an in-place "latents" port), and without it the output dump would silently
/// overwrite the input dump that a replay config needs.
std::string port_file_path(const std::string& module_name, PortDirection direction, const std::string& port_name);

/// Write a single tensor. Throws on I/O or unsupported-element-type errors.
void dump_tensor(const ov::Tensor& tensor, const std::string& file_path);

/// Write a tensor list. Throws on I/O or unsupported-element-type errors.
void dump_tensors(const std::vector<ov::Tensor>& tensors, const std::string& file_path);

/// Write an int64 vector. Throws on I/O errors.
void dump_int64_vector(const std::vector<int64_t>& values, const std::string& file_path);

/// Dump `value` when it carries an ov::Tensor, std::vector<ov::Tensor>, or
/// std::vector<int64_t>; silently skip any other payload (including an empty ov::Any).
/// Returns true when a file was written. Never throws: a dump failure is a debugging-aid
/// problem, not a pipeline error, so it is reported through PIPELINE_WARN and the run
/// continues.
bool dump_any(const ov::Any& value, const std::string& file_path);

}  // namespace tensor_dump
}  // namespace pipeline
}  // namespace ov
