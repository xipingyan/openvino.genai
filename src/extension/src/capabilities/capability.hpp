// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Capability layer. A capability is a YAML module type whose lifecycle, port contract and spec composition are owned
// by core (CapabilityModule). The model dependent behavior is a CapabilityStrategy that a family registers for its
// `model_type`; a strategy never derives from IBaseModule and reaches the engine only through ModuleHost.

#pragma once

#include <map>
#include <memory>
#include <string>

#include "engine/core/module_base.hpp"
#include "openvino/core/any.hpp"
#include "openvino/runtime/core.hpp"

namespace ov {
namespace pipeline {

/// The part of the owning module a strategy may use. Outlives the strategy (the shell owns both).
class ModuleHost final {
public:
    ModuleHost(IBaseModule& module, std::shared_ptr<ov::Core> core);
    ModuleHost(const ModuleHost&) = delete;
    ModuleHost& operator=(const ModuleHost&) = delete;

    const IBaseModuleDesc& desc() const {
        return *m_module.module_desc;
    }
    const std::string& name() const {
        return m_module.module_desc->name;
    }
    const std::shared_ptr<ov::Core>& core() const {
        return m_core;
    }

    /// Copies the parent modules' outputs into this module's inputs (see IBaseModule::prepare_inputs()).
    void prepare_inputs() {
        m_module.prepare_inputs();
    }
    bool has_input(const std::string& port) {
        return m_module.exists_input(port);
    }
    /// Throws when `port` is not declared.
    ov::Any& input(const std::string& port) {
        return m_module.get_input(port);
    }
    bool has_output(const std::string& port) const {
        return m_module.outputs.find(port) != m_module.outputs.end();
    }
    ov::Any& output(const std::string& port) {
        return m_module.outputs[port].data;
    }
    /// Empty string when the YAML does not set `name`.
    std::string optional_param(const std::string& name) {
        return m_module.get_optional_param(name);
    }

private:
    IBaseModule& m_module;
    std::shared_ptr<ov::Core> m_core;
};

/// Model dependent behavior of one capability. The hooks mirror the IBaseModule lifecycle they are called from, see
/// there for the contracts (dynamic weights in particular).
class CapabilityStrategy {
public:
    virtual ~CapabilityStrategy() = default;

    /// Descriptor/param resolution only; compile models in acquire_weights().
    virtual bool initialize() = 0;
    virtual bool supports_dynamic_weights() const {
        return false;
    }
    virtual const char* dynamic_weights_unsupported_reason() const;
    virtual bool acquire_weights() {
        return true;
    }
    virtual void release_weights() {}
    virtual bool outputs_need_detach() const {
        return true;
    }
    virtual void run() = 0;
    virtual void reset_session() {}
    virtual std::map<std::string, int64_t> get_perf_counters() const {
        return {};
    }
};

}  // namespace pipeline
}  // namespace ov
