// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// ModulePipelineImpl — production pipeline engine implementation.
// Supports parallel execution of independent topological branches.

#include "engine/core/pipeline_impl.hpp"

#include "logger.hpp"
#include "performance_logger.hpp"
#include "engine/utils/type_conversion.hpp"

#include "engine/core/bounded_thread_pool.hpp"
#include "engine/core/dynamic_weights.hpp"
#include "engine/core/exceptions.hpp"
#include "engine/environment/pipeline_environment.hpp"
#include "pipeline/engine/registry/module_factory.hpp"
#include "engine/utils/port_type_check.hpp"
#include "engine/utils/profiler.hpp"
#include "engine/utils/tensor_dump.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <tbb/concurrent_queue.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {

namespace {

/// Runtime property key capping the BoundedThreadPool worker-pool size.
constexpr const char* kDagSchedulerMaxThreadsProp = "dag_scheduler_max_threads";

/// Runtime type of a TbbConcurrentBoundedQueuePtr port value.
using PipelineQueuePtr = std::shared_ptr<tbb::concurrent_bounded_queue<ov::Any>>;

/// How often a cancelled DAG run re-aborts the pipeline queues while modules are still running.
/// tbb::concurrent_bounded_queue::abort() only wakes push()/pop() calls that are already waiting,
/// so a module that starts waiting after an abort() needs another one.
constexpr std::chrono::milliseconds kCancelReabortInterval{20};

std::string describe_exception(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& e) {
        return e.what();
    } catch (...) {
        return "unknown exception";
    }
}

/// True if `mod` publishes queues the pipeline owns, i.e. it has a TbbConcurrentBoundedQueuePtr
/// output port and is not an INPUT_BOUNDARY module (a queue supplied by the caller through
/// ParameterModule belongs to the caller, who may also be using it from its own threads).
bool publishes_pipeline_queues(const IBaseModule& mod) {
    if (mod.boundary_role() == ModuleBoundaryRole::INPUT_BOUNDARY) {
        return false;
    }
    for (const auto& [port_name, port] : mod.outputs) {
        if (port.dt_type == DataType::TbbConcurrentBoundedQueuePtr) {
            return true;
        }
    }
    return false;
}

/// Queues currently held by `mod`'s TbbConcurrentBoundedQueuePtr output ports.
std::vector<PipelineQueuePtr> output_queues(const IBaseModule& mod) {
    std::vector<PipelineQueuePtr> queues;
    for (const auto& [port_name, port] : mod.outputs) {
        if (port.dt_type == DataType::TbbConcurrentBoundedQueuePtr && port.data.is<PipelineQueuePtr>()) {
            if (auto queue = port.data.as<PipelineQueuePtr>()) {
                queues.push_back(std::move(queue));
            }
        }
    }
    return queues;
}

/// Debugging aid: persist every tensor-valued port of a module that just finished running to
/// PIPELINE_DUMP_DIR as "<module name>.<input|output>.<port name>.dat", so the module can be
/// replayed in isolation from a single-module pipeline config (the sample loader recognises the
/// file format). The direction tag keeps an output port from overwriting a same-named input.
/// Inputs are read after the run because that is when they still hold exactly the values run()
/// consumed (prepare_inputs() populates them inside run_with_context()).
/// No-op unless PIPELINE_DUMP_DIR is set.
///
/// Boundary modules (ParameterModule / ResultModule) are skipped: they only forward the
/// request inputs and the pipeline results verbatim, so every port they own is already
/// dumped under the real producing/consuming module's name. Dumping them again would just
/// duplicate large tensors on disk.
void dump_module_ports(const IBaseModule& mod) {
    if (!tensor_dump::is_dump_enabled() || mod.boundary_role() != ModuleBoundaryRole::NORMAL ||
        !tensor_dump::is_module_selected(mod.get_name())) {
        return;
    }
    using tensor_dump::PortDirection;
    for (const auto& [port_name, port] : mod.inputs) {
        tensor_dump::dump_any(port.data, tensor_dump::port_file_path(mod.get_name(), PortDirection::INPUT, port_name));
    }
    for (const auto& [port_name, port] : mod.outputs) {
        tensor_dump::dump_any(port.data, tensor_dump::port_file_path(mod.get_name(), PortDirection::OUTPUT, port_name));
    }
}

class ScopedGenerateInvocation {
public:
    explicit ScopedGenerateInvocation(std::atomic_flag& guard) : m_guard(guard) {
        if (m_guard.test_and_set(std::memory_order_acq_rel)) {
            throw ConcurrentGenerateError(
                "ModulePipelineImpl::generate(): cannot run generate() while another generate() or a module "
                "session reset (reset_session()/start_chat()) is in progress on the same pipeline instance; "
                "create separate instances or wait for it to complete first.");
        }
    }

    ~ScopedGenerateInvocation() { m_guard.clear(std::memory_order_release); }

private:
    std::atomic_flag& m_guard;
};

/// Guards reset_module_sessions() against a concurrently in-flight generate() in GENERATE mode,
/// using the SAME m_generate_in_progress atomic_flag generate() itself holds for its entire call
/// (see ScopedGenerateInvocation above). Sharing the flag gives true mutual exclusion in both
/// directions: constructing this guard fails fast if generate() already holds the flag, and a
/// concurrent generate() call's own test_and_set fails fast while this guard is alive. A separate
/// class (rather than reusing ScopedGenerateInvocation) exists only to give a message specific to
/// this call site instead of ScopedGenerateInvocation's generate()-specific wording.
class ScopedResetSessionInvocation {
public:
    explicit ScopedResetSessionInvocation(std::atomic_flag& guard) : m_guard(guard) {
        if (m_guard.test_and_set(std::memory_order_acq_rel)) {
            throw ConcurrentGenerateError(
                "ModulePipelineImpl::reset_module_sessions(): cannot reset module sessions while a synchronous "
                "generate() is in progress on the same pipeline instance; wait for it to complete first.");
        }
    }

    ~ScopedResetSessionInvocation() { m_guard.clear(std::memory_order_release); }

private:
    std::atomic_flag& m_guard;
};

}  // namespace

ModulePipelineImpl::ModulePipelineImpl(const PipelineDesc::CONST_PTR& pipeline_desc,
                                       const ov::AnyMap& properties,
                                       std::shared_ptr<PipelineEnvironment> env,
                                       const ModelResourceStore& model_resource_store) try
    : m_pipeline_desc(pipeline_desc),
      m_env(std::move(env)),
      m_runtime_context(PipelineRuntimeContext::create()) {
    OPENVINO_ASSERT(m_pipeline_desc != nullptr, "PipelineDesc must not be null");
    OPENVINO_ASSERT(m_env != nullptr, "ModulePipelineImpl requires a PipelineEnvironment");
    m_runtime_context->set_environment(m_env);
    m_runtime_context->set_properties(properties);
    m_runtime_context->set_model_resource_store(model_resource_store);
    auto t0_build = std::chrono::steady_clock::now();
    construct_and_connect();
    topo_sort();
    configure_dag_scheduler();
    // Release build-phase resources (safetensors data, serialized bin tensors, etc.).
    // All modules have stored their compiled models; the cache is not used in run().
    m_runtime_context->resource_cache().clear();
    double build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_build).count();
    PIPELINE_PERF("pipeline build total: %.1f ms", build_ms);
} catch (const PipelineException&) {
    throw;
} catch (const std::exception& e) {
    throw PipelineException(std::string("ModulePipelineImpl construction failed: ") + e.what());
} catch (...) {
    throw PipelineException("ModulePipelineImpl construction failed with an unknown exception");
}

ModulePipelineImpl::~ModulePipelineImpl() = default;

void ModulePipelineImpl::construct_and_connect() {
    // Step 1: Create all modules via factory
    std::unordered_map<std::string, IBaseModule::PTR> module_map;

    m_core = m_env->core();

    for (auto& [name, desc] : m_pipeline_desc->main_pipeline_desc) {
        auto t0_create = std::chrono::steady_clock::now();
        IBaseModule::PTR module =
            m_env->module_factory().create(desc->type_name, desc, m_pipeline_desc, m_runtime_context, m_core);
        if (!module) {
            throw ModuleNotFoundError("Module '" + name + "' uses unknown type '" + desc->type_name +
                                      "', but no creator is registered in this environment.");
        }
        double create_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_create).count();

        auto t0_init = std::chrono::steady_clock::now();
        if (!module->initialize()) {
            OPENVINO_THROW("ModulePipelineImpl: module '", name, "' failed to initialize");
        }
        resolve_dynamic_weights(*module);
        if (!module->dynamic_weights_enabled()) {
            // Legacy lifetime: weights are acquired once here and stay resident until the
            // pipeline is destroyed. Modules that have not migrated inherit the default
            // no-op acquire_weights(), so this is behaviour-neutral for them.
            module->ensure_weights_acquired();
        }
        double init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_init).count();

        PIPELINE_PERF("module '%s' create=%.1f ms  initialize=%.1f ms", name.c_str(), create_ms, init_ms);
        m_perf_metrics[name].init_time = create_ms + init_ms;
        module_map[name] = module;
    }

    // Step 2: Wire modules — connect input ports to source module output ports
    for (auto& [name, module] : module_map) {
        for (auto& [input_name, input_port] : module->inputs) {
            auto& desc_inputs = module->module_desc->inputs;
            for (auto& desc_input : desc_inputs) {
                if (desc_input.name == input_name) {
                    const auto& src_name = desc_input.source_module_name;
                    if (src_name.empty()) {
                        break;  // no source — input will be fed externally
                    }
                    const auto& src_port = desc_input.source_module_out_name;
                    auto src_it = module_map.find(src_name);
                    OPENVINO_ASSERT(src_it != module_map.end(),
                                    "Module '" + name + "' references unknown source module '" + src_name + "'");
                    // Set backward link: this input -> source module
                    input_port.module_ptr = src_it->second;
                    input_port.parent_port_name = src_port;
                    // Set forward link: source output -> this module
                    src_it->second->outputs[src_port].module_ptrs.push_back(module);
                    break;
                }
            }
        }
    }

    // Store all modules in a flat list (needed by topo_sort)
    m_all_modules.clear();
    for (auto& [name, module] : module_map) {
        m_all_modules.push_back(module);
    }
}

void ModulePipelineImpl::resolve_dynamic_weights(IBaseModule& module) const {
    const auto& params = module.module_desc->params;
    const auto it = params.find(kEnableDynamicWeightsParam);
    if (it == params.end()) {
        return;  // not configured — legacy "load once, keep resident" lifetime
    }

    // str_to_bool() falls back to the supplied default for unrecognized text. Asking it
    // twice with opposite defaults distinguishes "parsed as false" from "not understood",
    // so a typo surfaces instead of silently disabling the feature the user asked for.
    const bool as_false_default = utils::str_to_bool(it->second, false);
    const bool as_true_default = utils::str_to_bool(it->second, true);
    if (as_false_default != as_true_default) {
        throw PipelineException(module.module_desc->get_module_name_and_type() + "param '" +
                                kEnableDynamicWeightsParam + "' has unrecognized boolean value '" + it->second +
                                "'; use true or false.");
    }
    if (!as_false_default) {
        return;
    }

    if (!module.supports_dynamic_weights()) {
        PIPELINE_WARN("Module '%s' (%s): '%s: true' is ignored — %s.",
                      module.get_name().c_str(),
                      module.module_desc->type_name.c_str(),
                      kEnableDynamicWeightsParam,
                      module.dynamic_weights_unsupported_reason());
        return;
    }

    dynamic_weights::validate_module(module);
    module.set_dynamic_weights_enabled(true);
    PIPELINE_INFO(
        "Module '%s' (%s): dynamic weights enabled — weights are acquired before and released after "
        "every run().",
        module.get_name().c_str(),
        module.module_desc->type_name.c_str());
}

void ModulePipelineImpl::topo_sort() {
    // Kahn's algorithm — produces levels for parallel execution.
    // Within each level, modules are sorted by parse_index for a stable, declaration-order-preserving result
    // (both front-ends feed an ordered AST: the JSON one and the legacy .yaml one).
    std::unordered_map<std::string, int> in_degree;
    std::unordered_map<std::string, IBaseModule::PTR> by_name;

    for (auto& mod : m_all_modules) {
        const auto& name = mod->get_name();
        by_name[name] = mod;
        in_degree[name] = 0;
    }

    for (auto& mod : m_all_modules) {
        for (auto& [port_name, input_port] : mod->inputs) {
            if (input_port.module_ptr.lock()) {
                in_degree[mod->get_name()]++;
            }
        }
    }

    // Collect initial level (in-degree == 0), sorted by parse_index.
    std::vector<std::string> current_level;
    for (auto& [name, deg] : in_degree) {
        if (deg == 0) {
            current_level.push_back(name);
        }
    }
    std::sort(current_level.begin(), current_level.end(), [&](const std::string& a, const std::string& b) {
        return by_name[a]->module_desc->parse_index < by_name[b]->module_desc->parse_index;
    });

    m_topo_levels.clear();
    m_topo_order.clear();
    size_t total_sorted = 0;

    while (!current_level.empty()) {
        std::vector<IBaseModule::PTR> level_modules;
        level_modules.reserve(current_level.size());
        for (auto& name : current_level) {
            level_modules.push_back(by_name[name]);
            m_topo_order.push_back(by_name[name]);
        }
        total_sorted += level_modules.size();

        std::vector<std::string> next_level;
        for (auto& name : current_level) {
            for (auto& [port_name, output_port] : by_name[name]->outputs) {
                for (auto& downstream : output_port.module_ptrs) {
                    auto& dn = downstream->get_name();
                    in_degree[dn]--;
                    if (in_degree[dn] == 0) {
                        next_level.push_back(dn);
                    }
                }
            }
        }
        std::sort(next_level.begin(), next_level.end(), [&](const std::string& a, const std::string& b) {
            return by_name[a]->module_desc->parse_index < by_name[b]->module_desc->parse_index;
        });

        m_topo_levels.push_back(std::move(level_modules));
        current_level = std::move(next_level);
    }

    OPENVINO_ASSERT(total_sorted == m_all_modules.size(), "Topological sort failed — cycle detected in module graph");
}

// --- ExecutionPlan helpers ---------------------------------------------------

bool ModulePipelineImpl::ExecutionPlan::is_fully_serial() const {
    for (const auto& seg : segments) {
        if (seg.mode == ExecutionMode::PARALLEL) {
            return false;
        }
    }
    return true;
}

ExecutionMode ModulePipelineImpl::resolve_effective_mode(ExecutionMode module_mode, ExecutionMode pipeline_default) {
    if (module_mode == ExecutionMode::INHERIT) {
        return (pipeline_default == ExecutionMode::PARALLEL) ? ExecutionMode::PARALLEL : ExecutionMode::SERIAL;
    }
    return module_mode;
}

ModulePipelineImpl::ExecutionPlan ModulePipelineImpl::build_execution_plan() const {
    ExecutionMode pipeline_default = m_pipeline_desc->execution_mode;

    ExecutionPlan plan;
    for (const auto& mod : m_topo_order) {
        ExecutionMode eff = resolve_effective_mode(mod->module_desc->execution_mode, pipeline_default);
        if (plan.segments.empty() || plan.segments.back().mode != eff) {
            plan.segments.push_back({eff, {}});
        }
        plan.segments.back().modules.push_back(mod);
    }
    return plan;
}

// --- Public execution entry points ------------------------------------------

void ModulePipelineImpl::generate(ov::AnyMap& inputs) {
    ScopedGenerateInvocation guard(m_generate_in_progress);
    try {
        execute(inputs);
    } catch (const PipelineException&) {
        throw;
    } catch (const std::exception& e) {
        throw InferenceError(std::string("ModulePipelineImpl::generate() failed: ") + e.what());
    } catch (...) {
        throw InferenceError("ModulePipelineImpl::generate() failed with an unknown exception");
    }
}

void ModulePipelineImpl::execute(ov::AnyMap& inputs) {
    m_outputs.clear();
    m_runtime_context->reset_generate_start_time();

    // Per-generate reset of the per-run metric fields (last-generate semantics of the
    // get_performance_metrics() API introduced by commit a64be495). Zero run_time /
    // is_llm / pipeline_TTFT / GenAI perf object for every module at the START of each
    // generate, so a module that throws — or a plan that fails to build, or an empty
    // pipeline — represents THIS generate's state instead of leaking the previous
    // generate's per-run data. init_time is construction-time state and must survive.
    {
        std::lock_guard<std::mutex> lock(m_perf_mutex);
        for (auto& [name, metrics] : m_perf_metrics) {
            const double init_time = metrics.init_time;
            metrics = PipelinePerfMetrics{};
            metrics.init_time = init_time;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    ExecutionPlan plan = build_execution_plan();

    if (plan.segments.empty()) {
        PIPELINE_PERF("generate() total=%.1f ms (empty pipeline)",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        return;
    }

    ModuleExecutionContext context(inputs, m_outputs, m_output_mutex);

    validate_request_input_types(context);

    if (plan.is_fully_serial()) {
        execute_serial(context, plan);
    } else {
        execute_dag_scheduler(context, plan);
    }

    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    PIPELINE_PERF("generate() total=%.1f ms", ms);
}

void ModulePipelineImpl::validate_request_input_types(const ModuleExecutionContext& context) const {
    // A request input reaches a module through one of two paths, and both key off the
    // same flat request-input namespace, so both must be validated here:
    //   1. an INPUT_BOUNDARY module's OUTPUT port (ParameterModule and friends copy the
    //      request input into the port of the same name);
    //   2. any module's source-less INPUT port (IBaseModule::run_with_context() fills an
    //      unconnected, empty input port from a request input of the same name).
    // Leaving (2) out would keep exactly the failure mode this check exists to remove:
    // the type error would only be raised on a worker thread, where it can be
    // undeliverable while another node blocks on a queue that never gets fed.
    const auto check = [&context](const std::string& module_name,
                                  const std::string& port_name,
                                  const std::string& direction,
                                  DataType declared) {
        if (!context.has_request_input(port_name)) {
            // A missing input is a separate concern, reported by the boundary module
            // itself (ParameterModule::run_with_context). Do not duplicate it here.
            return;
        }
        const ov::Any& value = context.get_request_input(port_name);
        if (utils::match_port_data_type(value, declared) != utils::PortTypeMatch::MISMATCH) {
            return;
        }
        throw PipelineException("Pipeline input '" + port_name + "' has the wrong type: module '" + module_name +
                                "' declares it as '" + DataTypeConverter::toString(declared) + "' on its " + direction +
                                " port, but the supplied value holds '" + utils::describe_any_type(value) + "'.");
    };

    for (const auto& mod : m_all_modules) {
        if (mod->boundary_role() == ModuleBoundaryRole::INPUT_BOUNDARY) {
            for (const auto& [port_name, output_port] : mod->outputs) {
                check(mod->get_name(), port_name, "output", output_port.dt_type);
            }
        }
        for (const auto& [port_name, input_port] : mod->inputs) {
            // Mirror IBaseModule::run_with_context(): only source-less empty inputs
            // can be filled from the request map.
            if (input_port.module_ptr.lock() || !input_port.data.empty()) {
                continue;
            }
            check(mod->get_name(), port_name, "input", input_port.dt_type);
        }
    }
}

size_t ModulePipelineImpl::compute_default_dag_scheduler_thread_count(size_t topo_node_count,
                                                                      unsigned hardware_concurrency,
                                                                      size_t queue_participants) {
    if (topo_node_count == 0) {
        return 0;
    }
    const size_t hw = static_cast<size_t>(hardware_concurrency ? hardware_concurrency : 4);
    const size_t bounded_default = std::max(std::min(topo_node_count, hw), size_t{1});
    return std::max(bounded_default, queue_participants);
}

void ModulePipelineImpl::configure_dag_scheduler() {
    // Construction-time only: resolved and validated exactly once, right after topo_sort(),
    // so the pipeline's scheduler concurrency budget is a fixed property of this instance.
    const size_t queue_participants = count_concurrent_queue_participants();

    // The bounded worker pool (and the ConcurrentQueue participant floor below) only matters
    // for parallel GENERATE execution plans that actually reach execute_dag_scheduler():
    // REQUEST mode's generate() rejects outright (never reaches execute()), and a fully-serial
    // plan runs via execute_serial() without ever constructing m_dag_scheduler. Applying the
    // floor to those paths would reject pipelines that will never hit the corresponding
    // deadlock risk in the first place.
    const bool uses_dag_pool = !build_execution_plan().is_fully_serial();

    const auto& props = m_runtime_context->properties();
    auto it = props.find(kDagSchedulerMaxThreadsProp);
    size_t requested = 0;
    bool has_explicit_override = false;
    if (it != props.end()) {
        // An explicit override is always syntactically validated, even for plans that will not
        // use the pool right now: an invalid value is a real configuration mistake the user
        // should see regardless of which execution path this particular plan happens to take.
        try {
            requested = utils::any_to_positive_size_t(it->second, kDagSchedulerMaxThreadsProp);
        } catch (const ov::Exception& e) {
            throw PipelineException(std::string("Property '") + kDagSchedulerMaxThreadsProp +
                                    "' is invalid: " + e.what());
        }
        has_explicit_override = true;
    }

    if (!uses_dag_pool) {
        // The pool is never constructed for this plan; nothing else to validate or size.
        m_dag_scheduler_thread_count = has_explicit_override ? requested : 0;
        return;
    }

    if (!has_explicit_override) {
        requested = compute_default_dag_scheduler_thread_count(
            m_topo_order.size(), std::thread::hardware_concurrency(), queue_participants);
    }

    // Every ConcurrentQueue producer/consumer participant must be able to run concurrently:
    // since the pool is the only executor of parallel-plan module bodies, the required floor is
    // `queue_participants`. Failing this fast at construction time turns a would-be silent
    // stall/deadlock on the first blocking hand-off into an immediate, actionable configuration
    // error.
    if (queue_participants > requested) {
        throw PipelineException(
            "Parallel execution has " + std::to_string(queue_participants) +
            " ConcurrentQueue producer/consumer module(s) that must run concurrently, but the resolved "
            "bounded worker-pool size is only " +
            std::to_string(requested) +
            (has_explicit_override ? " (from the 'dag_scheduler_max_threads' property)" : " (auto-sized default)") +
            ". Producer/consumer pairs that cannot run at the same time would stall or deadlock waiting on "
            "each other. Set 'dag_scheduler_max_threads' to at least " +
            std::to_string(queue_participants) + ", or use execution_mode: serial.");
    }

    // hardware_concurrency() <= 1 is a host performance characteristic, not a pool-sizing
    // correctness bug (the OS can still time-slice more runnable threads than hardware
    // threads), so it is logged once instead of rejected.
    if (queue_participants > 0 && std::thread::hardware_concurrency() <= 1) {
        PIPELINE_WARN(
            "Parallel execution has %zu ConcurrentQueue producer/consumer module(s) but this host reports "
            "%u hardware thread(s); producer/consumer pairs may progress slowly.",
            queue_participants,
            std::thread::hardware_concurrency());
    }

    m_dag_scheduler_thread_count = requested;
}

bool ModulePipelineImpl::pipeline_has_concurrent_queue() const {
    for (const auto& mod : m_all_modules) {
        for (const auto& [port_name, output_port] : mod->outputs) {
            if (output_port.dt_type == DataType::TbbConcurrentBoundedQueuePtr) {
                return true;
            }
        }
    }
    return false;
}

size_t ModulePipelineImpl::count_concurrent_queue_participants() const {
    std::unordered_set<IBaseModule*> participants;
    for (const auto& mod : m_all_modules) {
        for (const auto& [port_name, output_port] : mod->outputs) {
            if (output_port.dt_type != DataType::TbbConcurrentBoundedQueuePtr) {
                continue;
            }
            // The module that only *declares* a TbbConcurrentBoundedQueuePtr output (e.g.
            // ConcurrentQueueModule) creates/exposes the queue and returns; it never itself
            // blocks on push()/pop() through it, so it is not counted as a participant.
            for (const auto& child : output_port.module_ptrs) {
                // OUTPUT_BOUNDARY sinks (e.g. ResultModule) just forward the received data
                // (including a queue pointer) to the pipeline's output map for external
                // consumption; they never block on push()/pop() themselves.
                if (child->boundary_role() == ModuleBoundaryRole::OUTPUT_BOUNDARY) {
                    continue;
                }
                participants.insert(child.get());
            }
        }
    }
    return participants.size();
}

void ModulePipelineImpl::execute_serial(ModuleExecutionContext& context, const ExecutionPlan& plan) {
    for (const auto& seg : plan.segments) {
        for (auto mod : seg.modules) {
            run_module(mod, context);
        }
    }
}

void ModulePipelineImpl::execute_dag_scheduler(ModuleExecutionContext& context, const ExecutionPlan& plan) {
    OPENVINO_ASSERT(!plan.segments.empty(), "execute_dag_scheduler called with empty ExecutionPlan");

    // Self-built dependency-driven DAG scheduler (no oneTBB flow graph).
    //
    // Each module becomes a node with an in-degree counter and a successor list. A node is
    // "ready" once all its predecessors have completed. Ready nodes are dispatched to a
    // bounded, engine-lifetime-reused worker-thread pool (BoundedThreadPool), so a module's
    // nested inference (which may itself use TBB/OpenMP) still runs to completion on one
    // worker with no interleaving/work-stealing across tasks. This removes the need for
    // this_task_arena::isolate() and eliminates the producer/consumer re-entrancy deadlock
    // class that the flow-graph implementation had to guard against.
    //
    // To keep serially-chained modules on a single worker thread (matching execution_mode:
    // serial semantics), a pool worker continues inline into the FIRST successor that becomes
    // ready — no extra pool submission — and pool submissions are used only for any ADDITIONAL
    // ready successors (genuine fan-out / parallel branches). ALL topological roots, including
    // the very first one, are submitted to the pool: the calling generate() thread never runs a
    // module body itself, it only waits for completion below. This makes the bounded pool the
    // SOLE source of module-execution concurrency, so `dag_scheduler_max_threads` means exactly
    // "max modules that can run at once" (see configure_dag_scheduler(), which validates the
    // pool is large enough for every ConcurrentQueue producer/consumer participant up front, at
    // construction time, instead of only warning here).
    //
    // Failure handling (CVS-199548): the first module exception cancels the run. Modules that have
    // not started are skipped, and every pipeline-owned TbbConcurrentBoundedQueuePtr queue is
    // aborted -- repeatedly, from the waiting generate() thread, until all running modules have
    // returned -- so a consumer blocked in push()/pop() on a producer that failed (or was skipped)
    // gets tbb::user_abort and returns instead of waiting forever. The first exception is then
    // rethrown; the user_abort exceptions it causes are never reported.

    if (!m_dag_scheduler) {
        m_dag_scheduler = std::make_unique<BoundedThreadPool>(m_dag_scheduler_thread_count);
    }

    const size_t n = m_topo_order.size();

    struct Node {
        IBaseModule::PTR mod;
        std::atomic<int> pending{0};        // remaining unmet predecessors
        std::atomic<bool> poisoned{false};  // at least one predecessor never ran (submit() failure)
        std::vector<size_t> succ;           // downstream node indices
        bool publishes_queues = false;      // see publishes_pipeline_queues()
    };
    std::vector<Node> nodes(n);
    std::unordered_map<IBaseModule*, size_t> index_of;
    index_of.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        nodes[i].mod = m_topo_order[i];
        nodes[i].publishes_queues = publishes_pipeline_queues(*m_topo_order[i]);
        index_of[m_topo_order[i].get()] = i;
    }

    // Deduplicate edges to prevent inflating in-degree on the same node pair.
    struct PtrPairHash {
        size_t operator()(const std::pair<uintptr_t, uintptr_t>& p) const noexcept {
            size_t h1 = std::hash<uintptr_t>()(p.first);
            size_t h2 = std::hash<uintptr_t>()(p.second);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };
    std::unordered_set<std::pair<uintptr_t, uintptr_t>, PtrPairHash> edge_set;
    auto add_edge = [&](IBaseModule* parent_ptr, IBaseModule* child_ptr) {
        auto itp = index_of.find(parent_ptr);
        auto itc = index_of.find(child_ptr);
        if (itp == index_of.end() || itc == index_of.end()) {
            return;
        }
        if (edge_set.emplace(reinterpret_cast<uintptr_t>(parent_ptr), reinterpret_cast<uintptr_t>(child_ptr)).second) {
            nodes[itp->second].succ.push_back(itc->second);
            nodes[itc->second].pending.fetch_add(1, std::memory_order_relaxed);
        }
    };

    // Wire real data edges.
    for (auto& module : m_topo_order) {
        for (auto& [port_name, output_port] : module->outputs) {
            for (auto& child : output_port.module_ptrs) {
                add_edge(module.get(), child.get());
            }
        }
    }

    // Wire segment control edges (serial chain within serial segments,
    // and barrier edges at segment boundaries).
    for (size_t si = 0; si < plan.segments.size(); ++si) {
        const auto& seg = plan.segments[si];

        if (seg.mode == ExecutionMode::SERIAL) {
            // Chain all modules in this segment in topo order.
            for (size_t mi = 1; mi < seg.modules.size(); ++mi) {
                add_edge(seg.modules[mi - 1].get(), seg.modules[mi].get());
            }
        }

        // Barrier between this segment and the next.
        if (si + 1 < plan.segments.size()) {
            const auto& next_seg = plan.segments[si + 1];
            if (seg.mode == ExecutionMode::PARALLEL) {
                // parallel -> serial: all sinks of this seg -> head of next seg.
                // Sinks = modules with no outgoing data edges inside this segment.
                std::unordered_set<IBaseModule*> seg_set;
                for (auto& m : seg.modules)
                    seg_set.insert(m.get());
                IBaseModule* head_ptr = next_seg.modules.front().get();
                for (auto& mod : seg.modules) {
                    bool is_sink = true;
                    for (auto& [pn, op] : mod->outputs) {
                        for (auto& child : op.module_ptrs) {
                            if (seg_set.count(child.get())) {
                                is_sink = false;
                                break;
                            }
                        }
                        if (!is_sink)
                            break;
                    }
                    if (is_sink) {
                        add_edge(mod.get(), head_ptr);
                    }
                }
            } else {
                // serial -> parallel: tail of this seg -> all sources of next seg.
                // Sources = modules with no incoming data edges from inside next seg.
                std::unordered_set<IBaseModule*> next_set;
                for (auto& m : next_seg.modules)
                    next_set.insert(m.get());
                IBaseModule* tail_ptr = seg.modules.back().get();
                for (auto& mod : next_seg.modules) {
                    bool is_source = true;
                    for (auto& [pn, ip] : mod->inputs) {
                        auto src = ip.module_ptr.lock();
                        if (src && next_set.count(src.get())) {
                            is_source = false;
                            break;
                        }
                    }
                    if (is_source) {
                        add_edge(tail_ptr, mod.get());
                    }
                }
            }
        }
    }

    // Dependency-driven execution: ready nodes are dispatched to the bounded worker
    // pool (fire-and-forget); completion is tracked purely via `remaining`/`cv` — remaining
    // reaches 0 only after every task body, including pool-submitted ones, has decremented it.
    std::mutex mtx;
    std::condition_variable cv;
    size_t remaining = n;
    std::exception_ptr first_error;
    // Set (under `mtx`) by the first failure; read lock-free by run_chain() to skip modules.
    std::atomic<bool> cancelled{false};
    // Queues published by modules that already ran (guarded by `mtx`); aborted on cancellation.
    std::vector<PipelineQueuePtr> pipeline_queues;

    // Records a failure and cancels the run. Only the first error is kept and logged; later ones
    // (typically tbb::user_abort raised by the cancellation itself) are dropped. Must not throw:
    // it runs on failure paths whose caller still has to account for the node in `remaining`, so
    // the message is built and logged only after the state is recorded, and a failure while
    // logging (e.g. std::bad_alloc) is dropped.
    const auto record_failure = [&](const std::exception_ptr& error, const char* what, const std::string& name) {
        bool is_first = false;
        {
            std::lock_guard<std::mutex> elk(mtx);
            if (!first_error) {
                first_error = error;
                is_first = true;
            }
            cancelled.store(true, std::memory_order_release);
        }
        cv.notify_all();
        if (is_first) {
            try {
                PIPELINE_ERR(
                    "%s '%s' failed: %s. Cancelling the run: modules that have not started are skipped and "
                    "pipeline queues are aborted.",
                    what,
                    name.c_str(),
                    describe_exception(error).c_str());
            } catch (...) {}
        }
    };

    // Submits node `s` to the pool. If submit() itself throws (e.g. allocation failure in the
    // pool's internal task queue), the node can never run: record the failure and account for it
    // in `remaining` right here instead of letting the exception unwind past still-pending
    // sibling submissions/tasks that reference this function's stack state. Declared as a
    // std::function (forward-declared, assigned below) because it mutually references
    // `run_chain` for the fan-out case.
    std::function<void(size_t)> submit_node;

    // Recursively accounts for node `s` never running (submit() failure) in `remaining`,
    // mirroring run_chain()'s post-execution pending-decrement cascade: marking each successor
    // `poisoned` (so a later real predecessor completion in run_chain() will not run/submit it —
    // see the poisoned check there) and decrementing its `pending` count; for any successor that
    // becomes fully unblocked as a result (i.e. this was its last outstanding predecessor),
    // recurse into it too, because that successor can now never run either. Successors that
    // still have other, still-pending real predecessors are left alone for now: they stay
    // `poisoned` and pending, so whichever predecessor completes last will observe the poisoned
    // flag (see run_chain()) and cascade the failure instead of running/submitting the node with
    // a missing/stale predecessor output. Without this cascade, a single submit() failure could
    // leave part of the DAG's `pending` counts stuck above zero forever, so `remaining` would
    // never reach 0 and the cv.wait() below would hang indefinitely. A queue participant that is
    // already blocked in push()/pop() is woken separately by the queue abort() on cancellation.
    std::function<void(size_t)> fail_unreachable_subgraph;

    // Runs node `i` and drains its ready successors. To keep serially-chained modules on a
    // single thread (matching execution_mode: serial semantics), the current thread continues
    // inline into the FIRST successor that becomes ready and only submits pool tasks for any
    // ADDITIONAL ready successors (genuine fan-out / parallel branches).
    std::function<void(size_t)> run_chain = [&](size_t i) {
        for (;;) {
            // After a failure, modules that have not started are skipped (their inputs may be
            // missing); the bookkeeping below still runs so `remaining` reaches 0.
            if (!cancelled.load(std::memory_order_acquire)) {
                try {
                    run_module(nodes[i].mod, context);
                } catch (...) {
                    record_failure(std::current_exception(), "Module", nodes[i].mod->get_name());
                }
                if (nodes[i].publishes_queues) {
                    // Collecting the queues allocates; a failure here must not skip the
                    // `remaining` bookkeeping below, so it fails the run instead of escaping.
                    try {
                        std::vector<PipelineQueuePtr> queues = output_queues(*nodes[i].mod);
                        std::lock_guard<std::mutex> qlk(mtx);
                        pipeline_queues.insert(pipeline_queues.end(), queues.begin(), queues.end());
                    } catch (...) {
                        record_failure(
                            std::current_exception(), "Collecting output queues of module", nodes[i].mod->get_name());
                    }
                }
            }

            long long inline_next = -1;
            for (size_t s : nodes[i].succ) {
                if (nodes[s].pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    // `s` just became ready (this was its last outstanding predecessor). If some
                    // *other* predecessor of `s` never ran (submit() failure elsewhere marked it
                    // poisoned via fail_unreachable_subgraph()), `s` must not run either — its
                    // input from that predecessor is missing/stale. Cascade the failure instead
                    // of running/submitting it. The poisoned load is ordered-after every
                    // predecessor's pending decrement (including the poisoning one) by the
                    // release/acquire chain on `pending`, so this always observes a poison set
                    // before `s` became ready.
                    if (nodes[s].poisoned.load(std::memory_order_acquire)) {
                        fail_unreachable_subgraph(s);
                    } else if (inline_next < 0) {
                        inline_next = static_cast<long long>(s);  // continue inline into first ready successor
                    } else {
                        submit_node(s);
                    }
                }
            }

            {
                std::lock_guard<std::mutex> dlk(mtx);
                if (--remaining == 0) {
                    cv.notify_all();
                }
            }

            if (inline_next < 0) {
                return;
            }
            i = static_cast<size_t>(inline_next);
        }
    };

    fail_unreachable_subgraph = [&](size_t s) {
        for (size_t succ : nodes[s].succ) {
            // Mark poisoned before decrementing pending: run_chain()'s successor loop above reads
            // `poisoned` only after observing its own decrement make `pending` hit zero, so this
            // store always happens-before that read for the predecessor that finishes last.
            nodes[succ].poisoned.store(true, std::memory_order_relaxed);
            if (nodes[succ].pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                fail_unreachable_subgraph(succ);
            }
        }
        std::lock_guard<std::mutex> dlk(mtx);
        if (--remaining == 0) {
            cv.notify_all();
        }
    };

    submit_node = [&](size_t s) {
        try {
            m_dag_scheduler->submit([&, s] { run_chain(s); });
        } catch (...) {
            record_failure(std::current_exception(), "Submitting to the worker pool module", nodes[s].mod->get_name());
            fail_unreachable_subgraph(s);
        }
    };

    {
        std::vector<size_t> initial;
        for (size_t i = 0; i < n; ++i) {
            if (nodes[i].pending.load(std::memory_order_relaxed) == 0) {
                initial.push_back(i);
            }
        }
        OPENVINO_ASSERT(!initial.empty() || n == 0,
                        "execute_dag_scheduler: no schedulable root module (cyclic dependency graph)");
        // Submit every root to the pool; the calling thread never runs a module body itself.
        for (const size_t s : initial) {
            submit_node(s);
        }
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&] { return remaining == 0 || cancelled.load(std::memory_order_relaxed); });
        // Cancelled with modules still running: wake any of them blocked on a pipeline queue. The
        // abort is repeated because abort() only affects calls already waiting, and a running
        // module may reach its push()/pop() later. The queues are aborted while holding `mtx`
        // (no copy, so nothing here can throw and unwind this frame under running workers):
        // abort() only bumps a counter and notifies the queue's monitors, and no worker takes
        // `mtx` while inside a queue operation, so this cannot deadlock.
        while (remaining != 0) {
            for (const auto& queue : pipeline_queues) {
                queue->abort();
            }
            cv.wait_for(lk, kCancelReabortInterval, [&] { return remaining == 0; });
        }
    }

    if (first_error) {
        std::rethrow_exception(first_error);
    }
}

void ModulePipelineImpl::run_module(const IBaseModule::PTR& mod, ModuleExecutionContext& context) {
    // Per-module profiling: record module name and type for performance reports
    const auto& mod_name = mod->get_name();
    const auto& type_name = mod->module_desc->type_name;
    PROFILE_ARGS(_prof_mod, std::string("ModulePipelineImpl::run_module ") + mod_name, {{"module_type", type_name}});
    PIPELINE_INFO("Running: " + mod->module_desc->get_module_name_and_type());

    auto t0_run = std::chrono::steady_clock::now();

    {
        // No-op unless this module resolved into per-run offload mode. The guard's scope is
        // inside the timing window on purpose, so the acquire/release cost is attributed to
        // the module that pays it.
        dynamic_weights::ScopedWeights weights_guard(*mod);
        mod->run_with_context(context);
        // Normal path: detach the module's tensor outputs and release its weights here, so a
        // detach failure fails this run instead of letting downstream modules read memory
        // owned by the released model. If run() threw, the destructor cleans up instead.
        weights_guard.finish();
    }

    auto t1_run = std::chrono::steady_clock::now();
    const double run_ms = std::chrono::duration<double, std::milli>(t1_run - t0_run).count();
    PIPELINE_PERF("module '%s' (%s) run=%.1f ms", mod_name.c_str(), type_name.c_str(), run_ms);

    // Dump after the timing window so the (potentially large) file I/O is never attributed to
    // the module's run time.
    dump_module_ports(*mod);

    // Collect per-module performance metrics keyed by module name. Every module
    // records its run time.
    {
        std::lock_guard<std::mutex> lock(m_perf_mutex);
        PipelinePerfMetrics& pm = m_perf_metrics[mod_name];
        pm.run_time = run_ms;
        pm.counters = mod->get_perf_counters();
    }
}

ov::Any ModulePipelineImpl::get_output(const std::string& output_name) const {
    auto it = m_outputs.find(output_name);
    OPENVINO_ASSERT(it != m_outputs.end(), "Output '" + output_name + "' not found in pipeline results");
    return it->second;
}

ov::Any ModulePipelineImpl::get_output() const {
    OPENVINO_ASSERT(!m_outputs.empty(), "No outputs available — did you call generate()?");
    return m_outputs.begin()->second;
}

ov::AnyMap ModulePipelineImpl::get_outputs() const {
    return m_outputs;
}

PipelinePerfMetricsMap ModulePipelineImpl::get_performance_metrics() const {
    std::lock_guard<std::mutex> lock(m_perf_mutex);
    // Return metrics in pipeline execution order (topological order), not the
    // hash/insertion order of the internal collection map.
    PipelinePerfMetricsMap ordered;
    for (const auto& mod : m_topo_order) {
        const std::string& name = mod->get_name();
        auto it = m_perf_metrics.find(name);
        if (it != m_perf_metrics.end()) {
            ordered[name] = it->second;
        }
    }
    return ordered;
}

void ModulePipelineImpl::reset_module_sessions() {
    // Held across the whole reset loop: fails fast with ConcurrentGenerateError if a generate() is in flight.
    ScopedResetSessionInvocation generate_guard(m_generate_in_progress);
    for (const auto& mod : m_topo_order) {
        mod->reset_session();
    }
}

ModulePipelineImpl::PTR init_sub_pipeline(const std::string& sub_pipeline_name,
                                          const PipelineDesc::CONST_PTR& pipeline_desc,
                                          IBaseModuleDesc::CONST_PTR module_desc,
                                          std::shared_ptr<PipelineEnvironment> env) {
    for (const auto& sub_module : pipeline_desc->sub_pipeline_descs) {
        if (sub_module.first == sub_pipeline_name) {
            auto sub_pd = PipelineDesc::create();
            sub_pd->main_pipeline_desc = sub_module.second;
            sub_pd->model_type = pipeline_desc->model_type;
            sub_pd->execution_mode = pipeline_desc->execution_mode;
            return std::make_shared<ModulePipelineImpl>(sub_pd, ov::AnyMap{}, std::move(env));
        }
    }
    OPENVINO_THROW("Module[" + module_desc->name + "]: sub_pipeline_name '" + sub_pipeline_name +
                   "' not found in pipeline_desc");
}

}  // namespace pipeline
}  // namespace ov
