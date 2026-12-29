// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// ModulePipelineImpl — production pipeline engine.
// Constructs modules from YAML-derived PipelineDesc, wires them,
// topologically sorts by parse_index for stable ordering, and executes
// generate() via a unified ExecutionPlan (serial fast-path or dependency-driven DAG).

#pragma once

#include "pipeline/engine/core/perf_metrics.hpp"

#include "engine/core/bounded_thread_pool.hpp"
#include "engine/core/module_base.hpp"
#include "engine/core/pipeline_runtime_context.hpp"
#include "engine/environment/pipeline_environment.hpp"
#include "engine/schema/module_desc.hpp"

#include "openvino/core/any.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ov {
namespace pipeline {

class ModulePipelineImpl {
public:
    using PTR = std::shared_ptr<ModulePipelineImpl>;

    /// Construct from a pre-parsed PipelineDesc and runtime properties.
    /// @param env  Module factory + ov::Core the pipeline runs against (required).
    explicit ModulePipelineImpl(const PipelineDesc::CONST_PTR& pipeline_desc,
                                const ov::AnyMap& properties,
                                std::shared_ptr<PipelineEnvironment> env,
                                const ModelResourceStore& model_resource_store = {});

    ~ModulePipelineImpl();

    /// Execute the pipeline using the unified ExecutionPlan.
    /// Fully-serial plans use a fast serial path; plans with parallel segments
    /// are executed by a dependency-driven DAG scheduler backed by a bounded,
    /// reused worker-thread pool.
    void generate(ov::AnyMap& inputs);

    /// Get a named output after generate().
    ov::Any get_output(const std::string& output_name) const;

    /// Get default (first) output after generate().
    ov::Any get_output() const;

    /// Get all outputs after generate().
    ov::AnyMap get_outputs() const;

    /// Per-module performance metrics collected during the last generate(),
    /// keyed by YAML module name. Mirrors get_outputs() shape.
    PipelinePerfMetricsMap get_performance_metrics() const;

    /// Calls IBaseModule::reset_session() on every module in this pipeline's topological order
    /// (composite modules, e.g. LoopModule, forward it into their own nested ModulePipelineImpl).
    /// start_chat() calls this; exposed publicly so a composite module's reset_session() override
    /// can forward into a nested pipeline instance without depending on chat-specific semantics.
    void reset_module_sessions();

    /// Access the pipeline descriptor.
    const PipelineDesc::CONST_PTR& pipeline_desc() const { return m_pipeline_desc; }

    /// @brief Computes the default (no explicit override) bounded-pool worker count for a
    /// parallel GENERATE execution plan: bounded by node count and hardware concurrency, but never
    /// below `queue_participants` (see configure_dag_scheduler()). Exposed as a pure, host-
    /// independent static function so its floor/ceiling arithmetic can be unit-tested
    /// deterministically across hw=0/1/2/large without depending on the actual test host's core
    /// count.
    static size_t compute_default_dag_scheduler_thread_count(size_t topo_node_count,
                                                             unsigned hardware_concurrency,
                                                             size_t queue_participants);

#ifdef PIPELINE_TEST
    /// Test-only: exposes the stable topological order for white-box stability assertions.
    const std::vector<IBaseModule::PTR>& get_topo_order_for_test() const { return m_topo_order; }
    /// Test-only: number of live BoundedThreadPool worker threads (0 until the first
    /// parallel-plan generate() lazily constructs the pool). Proves the bounded
    /// pool is created once and reused across generate() calls.
    size_t get_dag_scheduler_thread_count_for_test() const {
        return m_dag_scheduler ? m_dag_scheduler->thread_count() : 0;
    }
    /// Test-only: finds a module instance by its YAML name among this pipeline's own
    /// top-level modules (does NOT reach inside a composite module's private inner
    /// sub-pipeline, e.g. a LoopModule's own loop body -- that is a separate
    /// ModulePipelineImpl instance owned by the LoopModule). Returns nullptr if not found.
    IBaseModule::PTR get_module_by_name_for_test(const std::string& name) const {
        for (const auto& module : m_topo_order) {
            if (module->get_name() == name) {
                return module;
            }
        }
        return nullptr;
    }
#endif

private:
    PipelineDesc::CONST_PTR m_pipeline_desc;
    std::shared_ptr<PipelineEnvironment> m_env;
    PipelineRuntimeContext::PTR m_runtime_context;
    /// All modules (flat list, used during construction / topo_sort).
    std::vector<IBaseModule::PTR> m_all_modules;
    /// Modules grouped by topological level (Kahn's algorithm output).
    std::vector<std::vector<IBaseModule::PTR>> m_topo_levels;
    /// Stable flat topological order, sorted by parse_index within each level.
    std::vector<IBaseModule::PTR> m_topo_order;
    ov::AnyMap m_outputs;
    std::mutex m_output_mutex;              ///< protects m_outputs during parallel execution
    PipelinePerfMetricsMap m_perf_metrics;  ///< per-module timing + GenAI perf, keyed by module name
    mutable std::mutex m_perf_mutex;        ///< protects m_perf_metrics during parallel execution
    std::atomic_flag m_generate_in_progress = ATOMIC_FLAG_INIT;
    std::shared_ptr<ov::Core> m_core;
    std::unique_ptr<BoundedThreadPool>
        m_dag_scheduler;  ///< bounded worker pool for the parallel DAG path (lazily created)
    /// Validated BoundedThreadPool worker count, resolved once during construction (see
    /// configure_dag_scheduler()). 0 until construction completes; never recomputed afterward,
    /// so a pipeline's scheduler budget is fixed for its whole lifetime regardless of later
    /// runtime-property lookups.
    size_t m_dag_scheduler_thread_count{0};

    void construct_and_connect();
    void topo_sort();
    /// Resolve the per-module `enable_dynamic_weights` YAML param into
    /// IBaseModule::dynamic_weights_enabled(). Called once per module during construction,
    /// right after initialize(). Warns (and leaves the module in legacy mode) when the module
    /// type does not support the contract; throws when the request is supported but unsafe
    /// (REQUEST mode, boundary module, or a non-detachable output port type).
    void resolve_dynamic_weights(IBaseModule& module) const;
    /// Execute a single module via the unified module execution hook.
    void run_module(const IBaseModule::PTR& mod, ModuleExecutionContext& context);

    // ExecutionPlan support (077).
    struct ExecutionSegment {
        ExecutionMode mode;  // SERIAL or PARALLEL
        std::vector<IBaseModule::PTR> modules;
    };
    struct ExecutionPlan {
        std::vector<ExecutionSegment> segments;
        bool is_fully_serial() const;
    };

    ExecutionPlan build_execution_plan() const;
    static ExecutionMode resolve_effective_mode(ExecutionMode module_mode, ExecutionMode pipeline_default);
    void execute(ov::AnyMap& inputs);
    /// Boundary type check for generate(): verify that every request input consumed by an
    /// INPUT_BOUNDARY module holds the C++ type its port declares in YAML, and throw
    /// PipelineException naming the port if it does not.
    ///
    /// Runs on the calling thread BEFORE any module is dispatched. That placement is the
    /// point of the check: a type error raised from inside a worker thread can only be
    /// reported after every dispatched node has finished, and a parallel plan may contain a
    /// node that blocks forever on a ConcurrentQueue whose producer never ran — turning a
    /// caller mistake into a hang. Validating up front keeps the failure a plain, immediate
    /// exception out of generate().
    ///
    /// Cost is a std::type_info comparison per declared port (see
    /// engine/utils/port_type_check.hpp); it never inspects payload data.
    void validate_request_input_types(const ModuleExecutionContext& context) const;
    void execute_serial(ModuleExecutionContext& context, const ExecutionPlan& plan);
    /// Execute a plan containing parallel segments via a dependency-driven DAG scheduler
    /// (in-degree counting; ready modules are dispatched to a bounded, reused
    /// worker-thread pool). The first module failure cancels the run: modules that have not
    /// started are skipped, pipeline-owned queues are aborted until every running module has
    /// returned, and the first exception is rethrown.
    void execute_dag_scheduler(ModuleExecutionContext& context, const ExecutionPlan& plan);
    /// Resolve, validate, and cache the BoundedThreadPool worker count into
    /// `m_dag_scheduler_thread_count`. Called exactly once from the constructor
    /// (after topo_sort()), so the scheduler's concurrency budget is a fixed,
    /// construction-time property of the pipeline instance — not something
    /// re-derived (and potentially silently ignored) on every generate() call.
    ///
    /// All DAG nodes, including topological roots, are dispatched to the bounded
    /// worker pool (see execute_dag_scheduler(): the calling generate() thread only
    /// waits, it never executes a module body inline). This makes the pool the
    /// SOLE source of module-execution concurrency, so `dag_scheduler_max_threads`
    /// means exactly "max number of modules that can run at once" with no hidden
    /// "+1" caller slot to reason about.
    ///
    /// Validation is fail-fast, not warn-and-degrade:
    ///   - An explicit `dag_scheduler_max_threads` that is not a positive integer
    ///     throws PipelineException (previously: warned and silently fell back).
    ///   - Any resolved thread count (explicit or default) below the number of
    ///     concurrent ConcurrentQueue producer/consumer participants
    ///     (count_concurrent_queue_participants()) throws PipelineException: running
    ///     anyway would mean starting a pipeline that is already known to be able to
    ///     stall or deadlock the first time those participants need to run together.
    /// hardware_concurrency() <= 1 is deliberately NOT a hard error here: it is a
    /// host performance characteristic, not a pool-sizing bug, and the OS can still
    /// time-slice more runnable threads than there are hardware threads. It is
    /// logged once (PIPELINE_WARN) when the pipeline has ConcurrentQueue participants.
    void configure_dag_scheduler();
    /// Cached result of configure_dag_scheduler(); see that method for the contract.
    size_t resolve_dag_scheduler_thread_count() const { return m_dag_scheduler_thread_count; }
    /// True if any module exposes a TbbConcurrentBoundedQueuePtr output (producer/consumer marker).
    bool pipeline_has_concurrent_queue() const;
    /// Number of distinct modules that participate in a ConcurrentQueue producer/consumer
    /// relationship (the queue-producing module plus every module it feeds). These modules
    /// may need to make progress simultaneously for the producer/consumer pair(s) to complete.
    size_t count_concurrent_queue_participants() const;
};

// Initialize sub-pipeline for modules like VAEDecoderTilingModule
// sub_pipeline_name: name of the sub-pipeline
// pipeline_desc: the overall pipeline description containing sub-pipelines
// module_desc: the module description of the current module
ModulePipelineImpl::PTR init_sub_pipeline(const std::string& sub_pipeline_name,
                                          const PipelineDesc::CONST_PTR& pipeline_desc,
                                          IBaseModuleDesc::CONST_PTR module_desc,
                                          std::shared_ptr<PipelineEnvironment> env);

}  // namespace pipeline
}  // namespace ov
