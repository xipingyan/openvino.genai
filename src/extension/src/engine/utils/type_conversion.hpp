// Copyright (C) 2026 Intel Corporation

#pragma once

#include "openvino/core/any.hpp"
#include "openvino/runtime/tensor.hpp"

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <string>
#include <vector>

// Shared helpers for converting YAML/params string values (and ov::Any) into typed values
// (bool, size_t, ...). Add new type-conversion helpers here instead of duplicating
// ad-hoc parsing logic across modules.
namespace ov::pipeline::utils {

bool any_to_bool(const ov::Any& value, const std::string& property_name);

bool str_to_bool(const std::string& value, bool default_value = false);

/// @brief Parses `value` as a non-negative integer.
/// @param property_name used only to build a descriptive error message.
/// @throws ov::Exception if `value` is not a valid non-negative integer (empty, malformed,
///         has trailing characters, or is out of range).
std::size_t str_to_size_t(const std::string& value, const std::string& property_name);

/// @brief Parses a finite float, rejecting malformed, out-of-range, and trailing input.
/// @throws PipelineException if `value` is not a finite float.
float str_to_float(const std::string& value, const std::string& property_name);

/// @brief Parses `value` as a finite floating-point number.
/// @param property_name used only to build a descriptive error message.
/// @throws ov::Exception if `value` is not a valid finite number (empty, malformed, has
///         trailing characters, is out of range, or is NaN/infinity).
double str_to_double(const std::string& value, const std::string& property_name);

/// @brief Parses `value` as a strict positive integer: `value` must hold an actual integer
/// type (not bool, not float/double, not string) and be > 0. Used for engine-level scheduling
/// controls (e.g. dag_scheduler_max_threads) where silently truncating a float or accepting a
/// bool/zero would hide a real misconfiguration.
/// @param property_name used only to build a descriptive error message.
/// @throws ov::Exception if `value` does not hold an integer type, is <= 0, or cannot be
///         represented by std::size_t.
std::size_t any_to_positive_size_t(const ov::Any& value, const std::string& property_name);

/// @brief Reads `value` as a strict non-negative integer: `value` must hold an actual integer
/// type (not bool, not float/double, not string), be >= 0 and fit in int64_t. Unlike
/// any_to_positive_size_t, zero is accepted (callers use it as "unset").
/// @param property_name used only to build a descriptive error message.
/// @throws PipelineException if `value` does not hold an integer type, is negative, or does not
///         fit in int64_t.
std::int64_t any_to_nonnegative_int64(const ov::Any& value, const std::string& property_name);

/// @brief Converts an i64 or i32 tensor to a flat std::vector<int64_t> (widening i32 elements).
/// @return An empty vector if `ids` holds any other element type.
std::vector<int64_t> tensor_to_int64_vector(const ov::Tensor& ids);

/// @brief Reads a numeric field from a parsed model config.json node, with a documented fallback.
/// @param node the JSON object to read from (e.g. the top-level config or a nested sub-object).
/// @param key the field name to look up.
/// @param default_value returned (and logged via PIPELINE_WARN under `warn_context`) if `key` is
///        absent from `node` or not a JSON number.
/// @param warn_context free-form text identifying the caller in the warning message (e.g.
///        "TextToSpeechModule_QWEN3_OMNI_NEXT[<name>]: config.json").
int64_t json_get_int64_or_warn(const nlohmann::json& node,
                               const char* key,
                               int64_t default_value,
                               const std::string& warn_context);

}  // namespace ov::pipeline::utils
