// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// CapabilityModule: the one module class behind every capability type. It owns the IBaseModule contract and forwards
// the model dependent hooks to the strategy the registry picked for the descriptor's `model_type`.

#pragma once

#include <functional>
#include <memory>

#include "capabilities/capability.hpp"

namespace ov {
namespace pipeline {

class CapabilityModule final : public IBaseModule {
public:
    using StrategyFactory = std::function<std::unique_ptr<CapabilityStrategy>(ModuleHost&)>;

    CapabilityModule(const IBaseModuleDesc::CONST_PTR& desc,
                     const PipelineDesc::CONST_PTR& pipeline_desc,
                     PipelineRuntimeContext::PTR runtime_ctx,
                     std::shared_ptr<ov::Core> core,
                     const StrategyFactory& make_strategy);
    ~CapabilityModule() override;

    bool initialize() override;
    bool supports_dynamic_weights() const override;
    const char* dynamic_weights_unsupported_reason() const override;
    bool acquire_weights() override;
    void release_weights() override;
    bool outputs_need_detach() const override;
    void run() override;
    void reset_session() override;
    std::map<std::string, int64_t> get_perf_counters() const override;

private:
    // Declared in this order: the strategy keeps a reference to the host.
    ModuleHost m_host;
    std::unique_ptr<CapabilityStrategy> m_strategy;
};

}  // namespace pipeline
}  // namespace ov
