// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// port_type_check.hpp — match the runtime type held by an ov::Any against the
// DataType a port declares in YAML.
//
// Motivation
// ----------
// A port's `type:` used to be pure graph-wiring metadata: nothing verified that
// the ov::Any a caller actually put into `generate(inputs)` held the C++ type the
// receiving port declared. A wrong type therefore survived the pipeline boundary
// and only surfaced deep inside a worker thread as an `ov::Any::as<T>()` throw —
// far away from the caller, with a mangled-typeid message, and (for parallel
// plans with a blocking ConcurrentQueue consumer) potentially as a hang instead
// of an error.
//
// This helper gives the engine a cheap, data-size-independent way to reject that
// input at the boundary instead. `ov::Any::is<T>()` reduces to a single
// std::type_info comparison, so validating a whole request costs well under a
// microsecond and never touches tensor payloads.
//
// Deliberately NOT a coercion layer: it only answers "does this match?". Fixing
// up loosely-typed values (e.g. parsing a CLI string into an int) stays in
// utils/yaml_input_wrapper.hpp, which runs before the value reaches the engine.

#pragma once

#include "engine/schema/module_data_type.hpp"

#include "openvino/core/any.hpp"

#include <string>

namespace ov {
namespace pipeline {
namespace utils {

/// Outcome of matching an ov::Any against a declared port DataType.
enum class PortTypeMatch {
    /// The value holds exactly the C++ type the DataType denotes.
    MATCH,
    /// The declared DataType is a vector and the value holds a single element of
    /// that vector's element type. This is an established input contract in this
    /// codebase, not a near miss: a module whose port declares a Vec* type may
    /// accept the one-element shorthand, branching on `data.is<Element>()` before
    /// falling back to `as<std::vector<Element>>()` (see VAEDecoderTilingModule's
    /// `latents` port). The boundary must therefore let it through; only the
    /// module knows whether it implements the shorthand, and a module that does
    /// not will raise a clear ov::Any::as<T>() error rather than hang.
    ELEMENT_FOR_VECTOR,
    /// The value holds a different type; the caller should reject the input.
    MISMATCH,
    /// No exact runtime type is registered for this DataType, so the helper has
    /// no opinion and the caller must let the value through. Used for
    /// DataType::Unknown and for the remote-tensor types, whose values are
    /// polymorphic (ov::Any stores the concrete derived type, e.g. a GPU
    /// ClBufferTensor), which makes an exact typeid comparison unsound.
    UNCHECKED,
};

/// Match `value`'s runtime type against `declared`.
/// An empty ov::Any always reports UNCHECKED: emptiness is a meaningful
/// "not supplied for this run" signal at the pipeline boundary (see
/// ParameterModule::run_with_context), not a type error.
/// Only MISMATCH means "reject"; MATCH, ELEMENT_FOR_VECTOR and UNCHECKED are all
/// values the boundary must pass through.
PortTypeMatch match_port_data_type(const ov::Any& value, DataType declared);

/// Human-readable name of `value`'s runtime type, for diagnostics: the DataType
/// spelling when the type is one the pipeline knows, otherwise the raw
/// implementation-defined typeid name.
std::string describe_any_type(const ov::Any& value);

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
