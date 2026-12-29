// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/capability_module.hpp"

#include "openvino/core/except.hpp"

namespace ov {
namespace pipeline {

CapabilityModule::CapabilityModule(const IBaseModuleDesc::CONST_PTR& desc,
                                   const PipelineDesc::CONST_PTR& pipeline_desc,
                                   PipelineRuntimeContext::PTR runtime_ctx,
                                   std::shared_ptr<ov::Core> core,
                                   const StrategyFactory& make_strategy)
    : IBaseModule(desc, pipeline_desc, runtime_ctx, core),
      m_host(*this, std::move(core)),
      m_strategy(make_strategy(m_host)) {
    OPENVINO_ASSERT(m_strategy != nullptr, "CapabilityModule[", desc->name, "]: the strategy factory returned null");
}

CapabilityModule::~CapabilityModule() = default;

bool CapabilityModule::initialize() {
    return m_strategy->initialize();
}

bool CapabilityModule::supports_dynamic_weights() const {
    return m_strategy->supports_dynamic_weights();
}

const char* CapabilityModule::dynamic_weights_unsupported_reason() const {
    return m_strategy->dynamic_weights_unsupported_reason();
}

bool CapabilityModule::acquire_weights() {
    return m_strategy->acquire_weights();
}

void CapabilityModule::release_weights() {
    m_strategy->release_weights();
}

bool CapabilityModule::outputs_need_detach() const {
    return m_strategy->outputs_need_detach();
}

void CapabilityModule::run() {
    m_strategy->run();
}

void CapabilityModule::reset_session() {
    m_strategy->reset_session();
}

std::map<std::string, int64_t> CapabilityModule::get_perf_counters() const {
    return m_strategy->get_perf_counters();
}

}  // namespace pipeline
}  // namespace ov
