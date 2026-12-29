// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// LoopModule — composite/subgraph loop.
//
// This superseded the OLD LoopBeginModule/LoopEndModule pair (which represented a loop as an index
// INTERVAL over the outer pipeline's topological order, paired by a `loop_begin` name reference)
// for the same reasons that design was retired:
//   1. Membership depended on the config's declaration order (same-layer ties were broken by parse_index).
//   2. The pipeline config had to inject semantically empty data edges purely to pin down which modules
//      the scheduler inferred to be "in" the loop.
//   3. Cross-iteration (loop-carried) state was invisible to the engine -- buried in module
//      private fields, with no reset hook between separate top-level generate() calls.
//
// LoopModule instead embeds an inner sub-pipeline (a `sub_modules:` block, built and re-run as
// its own private ModulePipelineImpl instance -- the same mechanism VAEDecoderTilingModule already
// uses for its tiling sub-pipeline, see init_sub_pipeline()). From the outer pipeline's point of
// view this is a single, ordinary, acyclic node:
//   - Loop-body membership is structural: whatever is declared inside the named sub_modules
//     block, full stop. No dependence on declaration order in the OUTER pipeline config.
//   - No phantom edges: the outer graph only wires this module's real input/output ports.
//   - Cross-iteration state is an explicit, declared property of this module (`loop_carried`),
//     not a hidden module-private field, and `reset_between_calls` gives the inner sub-pipeline an
//     explicit reset point between separate top-level generate() calls.
//
// Boundary port convention (matches init_sub_pipeline()/VAEDecoderTilingModule -- ports are
// matched by NAME, not declared in a schema):
//   - An outer input port named X seeds the inner sub-pipeline's ParameterModule output port X
//     for the first iteration (via the ov::AnyMap ModulePipelineImpl::generate() takes).
//   - An outer output port named Y is populated, once the loop stops, from the inner
//     sub-pipeline's ResultModule input port Y (the last iteration's value).
//   - `loop_carried` (param) is a comma-separated list of "inner_output:inner_input" pairs: after
//     each iteration, inner_output's value is copied into inner_input for the NEXT iteration's
//     generate() call. This is the explicit loop-carried (phi-node) feedback edge.
//
// Engine-level session reset (IBaseModule::reset_session()) is forwarded into whatever inner
// sub-pipeline instance currently exists -- see LoopModule::reset_session() below. This resets
// every module INSIDE the loop body without rebuilding/recompiling it (unlike
// reset_between_calls=true, which is a much higher-cost full rebuild).
//
// Undeclared ports are allowed (like LoopBeginModule/LoopEndModule): the port surface comes
// entirely from the wiring of this module in the pipeline config, not a fixed spec.

#pragma once

#include "engine/core/module_base.hpp"
#include "engine/core/module_print_config.hpp"
#include "engine/core/pipeline_impl.hpp"
#include "engine/schema/module_spec.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {

class LoopModule : public IBaseModule {
public:
    static std::shared_ptr<IBaseModule> create(const IBaseModuleDesc::CONST_PTR& desc,
                                               const PipelineDesc::CONST_PTR& pipeline_desc,
                                               PipelineRuntimeContext::PTR runtime_ctx,
                                               std::shared_ptr<ov::Core> core);

    LoopModule(const IBaseModuleDesc::CONST_PTR& desc,
               const PipelineDesc::CONST_PTR& pipeline_desc,
               PipelineRuntimeContext::PTR runtime_ctx,
               std::shared_ptr<ov::Core> core);
    ~LoopModule() override;

    void run() override;

    static void print_static_config();
    static const ModuleSpec& get_spec();

    bool initialize() override;

    /// Wall-clock duration (ms) of each iteration's `m_sub_pipeline_impl->generate()` call from the
    /// most recent run(). Index 0 is the first ("warm-up") tick; callers computing steady-state
    /// statistics typically want to exclude it. This is the single generic latency primitive this
    /// module exposes -- domain-specific derivations (e.g. a Real-Time-Factor = latency / assumed
    /// per-tick real-time duration, for a loop body that represents a live audio/video stream) are
    /// deliberately NOT computed here; callers that need that (a benchmark tool, a sample, a test
    /// harness) already know their own tick's real-time duration and can divide this vector by it
    /// themselves. Keeping that formula out of this generic control-flow primitive avoids leaking
    /// a streaming-media concept into the engine layer.
    const std::vector<double>& last_run_tick_durations_ms() const { return m_last_tick_duration_ms; }

    /// Average iteration duration (ms) across the most recent run()'s ticks. `exclude_warmup_tick=
    /// true` (default) drops the first tick (model/cache warm-up, not representative of
    /// steady-state throughput).
    double last_run_average_duration_ms(bool exclude_warmup_tick = true) const;

    /// Percentile iteration duration (ms) (e.g. p(95.0) or p(99.0)) across the most recent run()'s
    /// ticks, using the same warm-up exclusion rule as last_run_average_duration_ms().
    double last_run_percentile_duration_ms(double percentile, bool exclude_warmup_tick = true) const;

    // Forwards into the inner sub-pipeline (if one currently exists -- it may not, right after a
    // reset_between_calls=true rebuild-on-next-run() has not yet happened), resetting every module
    // inside the loop body. Does NOT rebuild/recompile the sub-pipeline itself.
    void reset_session() override;

protected:
    /// Resolves the `sub_module_name` block in pipeline_desc; throws when it is absent.
    const PipelineModulesDesc& find_loop_body() const;

    const std::string& sub_module_name() const { return m_sub_module_name; }

private:
    /// (Re)builds the inner sub-pipeline instance from the named sub_modules block.
    void build_sub_pipeline();

    /// Returns the recorded tick durations (ms), optionally dropping the first (warm-up) tick.
    std::vector<double> duration_samples_ms(bool exclude_warmup_tick) const;

    std::shared_ptr<ModulePipelineImpl> m_sub_pipeline_impl;
    std::string m_sub_module_name;
    std::string m_continue_output;       ///< inner output name; 0 ends the loop; empty = ignore
    std::size_t m_max_iterations = 0;    ///< 0 = unlimited
    bool m_reset_between_calls = false;  ///< rebuild the inner sub-pipeline at the start of every run()
    std::vector<std::pair<std::string, std::string>> m_loop_carried;  ///< (inner_output, inner_input) pairs
    std::vector<double> m_last_tick_duration_ms;  ///< per-iteration wall-clock durations from the last run()
};

REGISTER_MODULE_CONFIG(LoopModule);

}  // namespace pipeline
}  // namespace ov
