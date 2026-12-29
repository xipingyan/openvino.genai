// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// PipelineEnvironment — the explicit objects one pipeline instance runs against: the module factory (registry of
// module creators) and the ov::Core owned by the host. There are no process-wide defaults in the extension.

#pragma once

#include "pipeline/engine/registry/module_factory.hpp"

#include "openvino/runtime/core.hpp"

#include <memory>

namespace ov {
namespace pipeline {

class PipelineEnvironment {
public:
    PipelineEnvironment(std::shared_ptr<ModuleFactory> module_factory, std::shared_ptr<ov::Core> core);

    std::shared_ptr<ModuleFactory> module_factory_ptr() const {
        return m_module_factory;
    }
    ModuleFactory& module_factory() const {
        return *m_module_factory;
    }
    std::shared_ptr<ov::Core> core() const {
        return m_core;
    }

    /// Wraps a host owned core without taking ownership (the host core is process wide and outlives the pipeline).
    static std::shared_ptr<ov::Core> borrow_core(ov::Core& core);

private:
    std::shared_ptr<ModuleFactory> m_module_factory;
    std::shared_ptr<ov::Core> m_core;
};

}  // namespace pipeline
}  // namespace ov
