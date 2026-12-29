// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// PipelineRuntimeContext — owns pipeline-scoped runtime state.
//
// This is the "RuntimeContext" leg of the architecture's three-way split:
//   PipelineDesc   (spec)    — immutable pipeline description / topology
//   PipelineRuntimeContext   — mutable runtime state (resource cache, …)
//   PipelineExecutionPlan    — execution order, parallelism hints  (future)
//
// PipelineRuntimeContext wraps PipelineResourceCache and will later hold
// execution-scoped state such as profiling counters, chat history, etc.

#pragma once

#include "pipeline/engine/core/resource_cache.hpp"
#include "pipeline/engine/schema/module_desc.hpp"

#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"

#include <chrono>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>

namespace ov {
namespace pipeline {

class PipelineEnvironment;

using ModelResourceStore = std::map<std::string, std::map<std::string, std::shared_ptr<ov::Model>>>;

class PipelineRuntimeContext {
public:
    using PTR = std::shared_ptr<PipelineRuntimeContext>;
    using CachePTR = std::shared_ptr<PipelineResourceCache>;

    ~PipelineRuntimeContext() = default;

    PipelineRuntimeContext(const PipelineRuntimeContext&) = delete;
    PipelineRuntimeContext& operator=(const PipelineRuntimeContext&) = delete;

    static PTR create() { return PTR(new PipelineRuntimeContext()); }

    /// Access the pipeline-scoped resource cache (models, compiled objects, …).
    PipelineResourceCache& resource_cache() { return *m_resource_cache; }
    const PipelineResourceCache& resource_cache() const { return *m_resource_cache; }

    /// Reset all runtime state. Modules must hold contracts by value
    /// (std::optional<ModelRuntimeContract>, H5): raw pointers into the
    /// context's contract cache are forbidden — they would dangle after reset().
    void reset() {
        m_resource_cache->clear();
        m_properties.clear();
        m_model_resource_store.clear();
    }

    /// Set pipeline-scoped runtime properties (passed from facade).
    void set_properties(const ov::AnyMap& properties) { m_properties = properties; }

    /// Access pipeline-scoped runtime properties.
    const ov::AnyMap& properties() const { return m_properties; }

    // Runtime-owned model objects injected for tests or advanced internal flows.
    void set_model_resource_store(const ModelResourceStore& model_resource_store) {
        m_model_resource_store = model_resource_store;
    }
    const ModelResourceStore& model_resource_store() const { return m_model_resource_store; }

    /// Environment (module factory + core) this pipeline runs against; composite modules build sub-pipelines with it.
    void set_environment(std::shared_ptr<PipelineEnvironment> env) { m_environment = std::move(env); }
    const std::shared_ptr<PipelineEnvironment>& environment() const { return m_environment; }

    /// Wall-clock instant the current generate()/execute() call started. Set once by the
    /// pipeline engine before running any module; modules read it (read-only) to compute
    /// wall-clock-relative metrics (e.g. time to first token/chunk) in their own debug logs.
    void reset_generate_start_time() { m_generate_start_time = std::chrono::steady_clock::now(); }
    std::chrono::steady_clock::time_point generate_start_time() const { return m_generate_start_time; }

private:
    PipelineRuntimeContext();

    CachePTR m_resource_cache;
    ov::AnyMap m_properties;
    ModelResourceStore m_model_resource_store;
    std::shared_ptr<PipelineEnvironment> m_environment;
    std::chrono::steady_clock::time_point m_generate_start_time;
};

}  // namespace pipeline
}  // namespace ov
