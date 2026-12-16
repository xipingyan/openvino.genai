// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/module_registrar.hpp"

namespace ov {
namespace pipeline {

ModuleRegistrar::ModuleRegistrar(ModuleFactory& factory)
    : m_factory(factory),
      m_capabilities(std::make_shared<CapabilityRegistry>()) {}

void ModuleRegistrar::declare_capability(ModuleSpec common) {
    const std::string type = common.module_type_string();
    m_capabilities->declare(std::move(common));
    // The creator owns the registry, so it stays valid for as long as the factory does.
    m_factory.register_creator(
        type,
        [registry = m_capabilities, type](const IBaseModuleDesc::CONST_PTR& desc,
                                          const PipelineDesc::CONST_PTR& pipeline_desc,
                                          PipelineRuntimeContext::PTR runtime_ctx,
                                          std::shared_ptr<ov::Core> core) {
            return registry->create_module(type, desc, pipeline_desc, std::move(runtime_ctx), std::move(core));
        });
}

}  // namespace pipeline
}  // namespace ov
