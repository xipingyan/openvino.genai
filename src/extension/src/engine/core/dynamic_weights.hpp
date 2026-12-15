// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Engine-side support for per-run module weight offload ("dynamic weights").
//
// A module that opts in (supports_dynamic_weights() == true plus the YAML param
// `enable_dynamic_weights: true`) has its compiled model acquired immediately before
// run() and released immediately after, so the memory it occupies is only resident
// while that module executes. The engine drives the whole lifecycle from run_module(),
// which is the single choke point for every execution path (serial, DAG scheduler,
// request-mode prefix and postfix).

#pragma once

#include "engine/core/module_base.hpp"
#include "engine/schema/module_data_type.hpp"

namespace ov {
namespace pipeline {
namespace dynamic_weights {

/// True when an output port of this declared type can be safely detached from the
/// module's compiled model before it is released.
///
/// Remote tensors are bound to a plugin RemoteContext and cannot be generically cloned
/// by the engine (copying them to host would silently change both the type and the
/// semantics of the port), so they are rejected. Unknown means the YAML port never
/// declared a type, which is a configuration error for an opted-in module. A concurrent
/// queue is rejected for a different reason: its payload is popped and read by the peer
/// module on another thread after run() returned, so no copy taken at detach time can
/// make it safe (validate_module() rejects queue *input* ports for the same reason).
///
/// The remaining handle-like types (streamer / generation-config pointers) are safe:
/// their lifetime is owned by whoever created them, not by the module's compiled model.
bool is_offload_safe_output_type(DataType dt);

/// Construction-time validation of a module that asked for per-run weight offload.
/// Throws PipelineException with an actionable message when the module cannot participate.
/// This is an engine-side hard gate a module cannot bypass by overriding
/// supports_dynamic_weights().
void validate_module(const IBaseModule& module);

/// Deep-copies tensor payloads published on the module's output ports so downstream
/// modules never alias memory owned by the module's InferRequest / CompiledModel.
/// Dispatches on the actual ov::Any content (not the declared port type), so a port
/// that happens to carry no tensor is left untouched.
void detach_outputs(IBaseModule& module);

/// RAII guard used by ModulePipelineImpl::run_module().
///
/// When the module is not in per-run mode this is a no-op, so the default execution path
/// pays nothing. Otherwise it acquires the weights on construction, and the caller must
/// call finish() once run() returned normally.
///
/// Two distinct paths, on purpose:
///   * finish()    — the normal path. Detaching the outputs is part of the feature's
///                   correctness guarantee, so a detach failure must fail this module run
///                   instead of letting downstream modules read memory owned by the
///                   released model. Weights are still released before it throws.
///   * destructor  — reached only when run() (or finish()) threw. Nothing may escape a
///                   destructor and the in-flight exception must not be masked, so this is
///                   best-effort cleanup that only logs. The module's outputs are discarded
///                   by the failing generate() anyway.
class ScopedWeights {
public:
    explicit ScopedWeights(IBaseModule& module);
    ~ScopedWeights();

    ScopedWeights(const ScopedWeights&) = delete;
    ScopedWeights& operator=(const ScopedWeights&) = delete;

    /// Detach the module's tensor outputs, then release its weights. Call exactly once,
    /// right after run() returned normally. No-op when the module is not in per-run mode
    /// or when finish() already ran.
    /// @throws PipelineException if the outputs could not be detached (the weights are
    ///         released first, so a failure never leaks the compiled model).
    void finish();

private:
    /// release_weights_if_loaded(), with any contract violation contained and logged.
    void release_best_effort();

    IBaseModule& m_module;
    bool m_active = false;
};

}  // namespace dynamic_weights
}  // namespace pipeline
}  // namespace ov
