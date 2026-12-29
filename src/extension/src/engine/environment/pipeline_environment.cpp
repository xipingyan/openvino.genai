// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "engine/environment/pipeline_environment.hpp"

#include "openvino/core/except.hpp"

namespace ov {
namespace pipeline {

PipelineEnvironment::PipelineEnvironment(std::shared_ptr<ModuleFactory> module_factory, std::shared_ptr<ov::Core> core)
    : m_module_factory(std::move(module_factory)),
      m_core(std::move(core)) {
    OPENVINO_ASSERT(m_module_factory != nullptr, "PipelineEnvironment requires a module factory");
    OPENVINO_ASSERT(m_core != nullptr, "PipelineEnvironment requires an ov::Core");
}

std::shared_ptr<ov::Core> PipelineEnvironment::borrow_core(ov::Core& core) {
    return std::shared_ptr<ov::Core>(&core, [](ov::Core*) {});
}

}  // namespace pipeline
}  // namespace ov
