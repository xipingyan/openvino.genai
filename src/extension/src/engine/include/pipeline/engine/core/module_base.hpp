// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "pipeline/engine/backend/model_backend.hpp"
#include "pipeline/engine/core/module_context.hpp"
#include "pipeline/engine/core/module_execution_context.hpp"
#include "pipeline/engine/core/pipeline_runtime_context.hpp"
#include "pipeline/engine/schema/module_desc.hpp"

#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"
#include "openvino/runtime/core.hpp"

#include <map>
#include <memory>
#include <string>

namespace ov {
namespace pipeline {

/// Assigns `src` into `dest`, correctly clearing `dest` when `src` is empty.
///
/// `ov::Any::operator=(const Any&)` is a NO-OP when the source is empty (its impl only copies a
/// non-null `_impl`), so a plain `dest = src` silently RETAINS `dest`'s previous value whenever
/// `src` is empty -- a real, previously-hit bug (model_server #19: a request/tick that carried no
/// value for a port kept serving the PRIOR request's/tick's stale tensor, e.g. a no-audio request
/// following an audio one kept scattering the old audio embeds). Move-assigning a freshly
/// default-constructed `Any` is the only way to truly reset `_impl` and clear the port. Prefer this
/// helper over hand-writing the `if (src.empty()) { Any empty; dest = std::move(empty); } else
/// { dest = src; }` idiom at every call site (`IBaseModule::prepare_inputs()`, `ParameterModule`,
/// `LoopModule`, `StreamSourceModule`, ...).
inline void assign_any(ov::Any& dest, const ov::Any& src) {
    if (src.empty()) {
        ov::Any empty;
        dest = std::move(empty);
    } else {
        dest = src;
    }
}

enum class ModuleBoundaryRole {
    NORMAL,
    INPUT_BOUNDARY,
    OUTPUT_BOUNDARY,
};

/// Reserved engine-level module param (YAML `params:`) that opts a single module into
/// per-run weight offload. Recognized for every module type, so module ModuleSpecs do
/// not have to declare it (see check_params_with_spec()).
constexpr const char* kEnableDynamicWeightsParam = "enable_dynamic_weights";

// Engine-internal owners of the dynamic-weights control plane (see the friend declarations
// in IBaseModule). Module code must never drive that lifecycle itself.
class ModulePipelineImpl;
namespace dynamic_weights {
class ScopedWeights;
}  // namespace dynamic_weights

class IBaseModule {
public:
    virtual ~IBaseModule() = default;
    using PTR = std::shared_ptr<IBaseModule>;
    using WEAK_PTR = std::weak_ptr<IBaseModule>;

    struct InputModule {
        IBaseModule::WEAK_PTR module_ptr;
        DataType dt_type = DataType::Unknown;
        ov::Any data;
        std::string parent_port_name;
    };

    struct OutputModule {
        std::vector<IBaseModule::PTR> module_ptrs;
        DataType dt_type = DataType::Unknown;
        ov::Any data;
    };

    IBaseModule() = delete;
    IBaseModule(const IBaseModuleDesc::CONST_PTR& desc,
                const PipelineDesc::CONST_PTR& pipeline_desc,
                PipelineRuntimeContext::PTR runtime_ctx,
                std::shared_ptr<ov::Core> core);

    // Pass parent node's output data to this module's input ports.
    virtual void prepare_inputs();

    // Initialize the module.
    // In order to support different initialization logic, this is separated from the constructor and can be overridden
    // by derived classes.
    virtual bool initialize() { return true; }

    // --- Dynamic weights (per-run load/offload) ------------------------------
    //
    // A module that holds a large compiled model can release it between runs so the
    // device/host memory it occupies is only resident while the module is executing.
    // The engine drives the whole lifecycle; a module only has to say that it supports
    // the contract and implement the two hooks.
    //
    // Contract for a module that returns true from supports_dynamic_weights():
    //   * initialize()      — descriptor/param/path resolution only; NO model compilation.
    //   * acquire_weights() — everything expensive (compile_model / import blob / create
    //                         infer request). Must be idempotent and safe to call again
    //                         after release_weights().
    //   * release_weights() — drop the compiled model / infer request. Must not throw.
    //   * run()             — must not publish data that aliases memory owned by the
    //                         compiled model or infer request through any channel the
    //                         engine cannot see (runtime context, queue payloads, captured
    //                         lambdas). Declared ov::Tensor output ports are handled by
    //                         the engine, which deep-copies them before release_weights().
    //
    // Default: NOT supported. Every module (including LLM and boundary IO modules) is
    // therefore opted out until it explicitly overrides supports_dynamic_weights().
    virtual bool supports_dynamic_weights() const { return false; }

    // Human-readable reason surfaced when a YAML config requests
    // `enable_dynamic_weights: true` on a module that does not support it. Override to
    // explain why (e.g. a continuous-batching module that stays resident across requests).
    virtual const char* dynamic_weights_unsupported_reason() const;

    // Load the module's weights / compiled model. Called by the engine: once during
    // pipeline construction when dynamic weights are disabled, or before every run()
    // when they are enabled. Return false to fail the pipeline. Must be idempotent.
    // On failure (returning false or throwing) the implementation must first free whatever
    // it already allocated: the engine treats a failed acquire as "the module owns nothing"
    // and will not call release_weights().
    virtual bool acquire_weights() { return true; }

    // Release the module's weights / compiled model. Called by the engine after run()
    // when dynamic weights are enabled. Must not throw.
    virtual void release_weights() {}

    // Whether the engine must deep-copy this module's declared tensor outputs before calling
    // release_weights(). Default true: the engine assumes run() may have published memory owned
    // by the infer request / compiled model, so it clones every OVTensor / VecOVTensor output
    // port to keep downstream modules off memory that is about to be freed.
    //
    // Override to false ONLY when the module guarantees that EVERY value it publishes on an
    // output port is allocated independently of the compiled model -- e.g. a plain ov::Tensor the
    // module allocated itself, or a tensor obtained from an ov::RemoteContext whose lifetime the
    // module keeps alive across release_weights(). A module that returns a tensor it got from
    // ov::InferRequest::get_output_tensor() must NOT opt out.
    //
    // Opting out matters for clip-sized outputs: the detach clone is a full extra copy taken while
    // the module's own copy is still alive, so it doubles that port's footprint at exactly the
    // moment the pipeline is at its peak.
    //
    // Returning false also relaxes the construction-time gate that rejects remote-tensor output
    // ports on an opted-in module, since such a module is no longer asked to be cloneable.
    virtual bool outputs_need_detach() const { return true; }

    // Read-only state. Both flags are written on the thread that executes the module, so
    // observe them from that thread (or while the pipeline is idle), not concurrently with a run.
    // `weights_loaded()` is true between a successful acquire and the matching release;
    // `dynamic_weights_enabled()` reports the per-run offload mode the engine resolved for
    // this module instance during pipeline construction.
    bool weights_loaded() const { return m_weights_loaded; }
    bool dynamic_weights_enabled() const { return m_dynamic_weights_enabled; }

    virtual ModuleBoundaryRole boundary_role() const;

    virtual void run_with_context(ModuleExecutionContext& context);

    // Run the module's main logic.
    virtual void run() = 0;

    // Engine-level session-boundary lifecycle hook: reset any SESSION-scoped runtime state (e.g.
    // KV caches, control flags inside stateful OpenVINO graphs, host-side buffering) back to a
    // fresh-session baseline, without reconstructing compiled models or re-running initialize().
    // Called by the engine (ModulePipelineImpl::start_chat(), which a facade's start_chat()
    // forwards to) when a caller explicitly begins a new logical session on an already-built
    // pipeline. Default is a no-op: most modules hold no session-scoped state beyond what
    // prepare_inputs()/run() already manage per call. A module that lazily initializes session
    // state on its first run() (rather than in initialize()) should make this hook re-arm that
    // lazy-initialization path too, not just clear caches.
    //
    // A composite module that owns a nested ModulePipelineImpl (e.g. LoopModule's sub-pipeline)
    // must forward this call to every module in that nested pipeline; the engine does not reach
    // into composite modules' internals on its own.
    //
    // ABI NOTE: `IBaseModule` is a Stable Extension API consumed by dynamically-loaded plugin
    // modules (see doc/custom-module-guide.md's SharedModuleLoader section) that may be compiled
    // against an older copy of this header and loaded into a newer engine binary (or vice versa).
    // A NEW virtual method must always be APPENDED after the last existing virtual method, never
    // inserted between two existing ones -- doing so shifts every subsequent method's vtable slot
    // index, so an out-of-tree plugin's already-compiled vtable would no longer agree with the
    // engine's view of this class, and every virtual call after the insertion point would land on
    // the wrong function. reset_session() was appended last for this reason; get_perf_counters()
    // below was appended after it. Keep appending any future new virtual after the LAST one.
    //
    // Appending only protects the direction "new plugin, older engine". It does NOT make an already-compiled
    // plugin usable with a newer engine: the engine calls the appended slot (get_perf_counters()) through the
    // plugin's old vtable, which does not have it, so that call is undefined behavior. Existing binary plugins
    // must be recompiled against this header (see CHANGELOG.md and doc/api-versioning.md).
    virtual void reset_session() {}

    // Optional per-run event counters (e.g. {"items": 3, "computed": 1, "cache_hits": 2}) describing
    // what the last run() did. The engine calls it right after run() and copies the result into
    // PipelinePerfMetrics::counters (DirectFacade::get_performance_metrics()). Default: none. Counter
    // names are module-defined; keep them stable and document them. Must not throw. Appended after
    // reset_session() per the ABI NOTE above.
    //
    // The counters describe ONE generate() call: a module resets them at the start of run() and keeps them as
    // per-instance state. generate() is not re-entrant on one pipeline instance (a concurrent call is rejected,
    // see doc/concurrency.md), so there is a single flight per module and nothing to interleave.
    virtual std::map<std::string, int64_t> get_perf_counters() const { return {}; }

    const std::string& get_module_name() const;
    const ModuleContext& context() const { return m_context; }
    const ModuleConfigView& config() const { return m_context.config(); }

    // Port maps
    std::map<std::string, InputModule> inputs;
    std::map<std::string, OutputModule> outputs;
    IBaseModuleDesc::CONST_PTR module_desc = nullptr;
    PipelineDesc::CONST_PTR pipeline_desc = nullptr;

    bool is_input() const { return is_input_module; }
    bool is_output() const { return is_output_module; }
    const std::string& get_name() const { return module_desc->name; }

    // Model access
    std::shared_ptr<ov::Model> m_ov_model = nullptr;
    std::shared_ptr<ov::Model> get_ov_model_from_cfg_models_map(const std::string& param_name, bool required = false);

    // Backend support (Task 1.3.2)
    /// Set an IModelBackend and use it to load/build the model.
    /// Replaces m_ov_model with the model from the backend.
    void set_backend(std::shared_ptr<IModelBackend> backend);
    std::shared_ptr<IModelBackend> get_backend() const { return m_backend; }

    bool exists_input(const std::string& input_name);

    // Get required input, throw if not found
    ov::Any& get_input(const std::string& input_name);

    std::string get_param(const std::string& param_item);
    std::string get_optional_param(const std::string& param_item);

    ov::Core* get_core() const { return m_core.get(); }
    const PipelineRuntimeContext* get_runtime_ctx() const { return m_runtime_ctx.get(); }

private:
    // Dynamic-weights control plane. Deliberately not part of the module-author surface:
    // enabling the mode requires validation the engine performs during construction, and
    // driving acquire/release outside the engine's run scope would either leak the compiled
    // model or free it while downstream modules still alias its memory.
    friend class ModulePipelineImpl;
    friend class dynamic_weights::ScopedWeights;

    // Non-virtual lifecycle wrappers. They make acquire/release idempotent so a module
    // implementation never has to track load state itself.
    void ensure_weights_acquired();
    void release_weights_if_loaded();

    // Set once during pipeline construction, after the engine validated the module and the
    // YAML param.
    void set_dynamic_weights_enabled(bool enabled) { m_dynamic_weights_enabled = enabled; }

protected:
    bool is_input_module = false;
    bool is_output_module = false;
    std::shared_ptr<IModelBackend> m_backend;
    std::shared_ptr<ov::Core> m_core;
    ModuleContext m_context;
    PipelineRuntimeContext::PTR m_runtime_ctx;
    /// True between a successful acquire_weights() and the matching release_weights().
    bool m_weights_loaded = false;
    /// True when the engine resolved this module into per-run acquire/release mode.
    bool m_dynamic_weights_enabled = false;

    void init_ov_model();
};

// Module constructor macro — generates constructor, create(), and run() override
// clang-format off
#ifndef DeclareModuleConstructorImpl
#define DeclareModuleConstructorImpl(class_name, dummy_impl, dummy_base_impl)                                              \
protected:                                                                                                                 \
    class_name() = delete;                                                                                                 \
class_name(const IBaseModuleDesc::CONST_PTR& desc, const PipelineDesc::CONST_PTR& pipeline_desc,                          \
        PipelineRuntimeContext::PTR runtime_ctx, std::shared_ptr<ov::Core> core)                                        \
    dummy_base_impl dummy_impl                                                                                             \
                                                                                                                           \
    public : ~class_name() dummy_impl                                                                                      \
                                                                                                                           \
             using PTR = std::shared_ptr<class_name>;                                                                      \
    static PTR create(                                                                                                     \
        const IBaseModuleDesc::CONST_PTR& desc, const PipelineDesc::CONST_PTR& pipeline_desc,                              \
        PipelineRuntimeContext::PTR runtime_ctx, std::shared_ptr<ov::Core> core) {                                         \
        return PTR(new class_name(desc, pipeline_desc, runtime_ctx, std::move(core)));                                     \
    }
#endif

#ifndef DeclareModuleConstructor
#define DeclareModuleConstructor(class_name) \
public:                                      \
    void run() override;                     \
    DeclareModuleConstructorImpl(class_name, ;, )
#endif
// clang-format on

#ifndef DeclareModuleConstructorDummy
#define DeclareModuleConstructorDummy(class_name) \
    DeclareModuleConstructorImpl(class_name, {}, : IBaseModule(desc, pipeline_desc, runtime_ctx, std::move(core)))
#endif

}  // namespace pipeline
}  // namespace ov
