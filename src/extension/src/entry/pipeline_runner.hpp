// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "engine/core/pipeline_impl.hpp"
#include "openvino/genai/extension_sdk/extension_sdk.hpp"
#include "openvino/genai/extension_sdk/generic_pipeline_provider.hpp"
#include "openvino/genai/extension_sdk/model_exporter.hpp"
#include "pipeline/engine/registry/module_factory.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// Builds a JSON pipeline from a model directory and serves it as an IGenericRunner. `task` is the task the host routed
/// the request on; an explicitly selected `pipeline_config` file must declare the same task (GA-14).
class PipelineRunner final : public extension_sdk::IGenericRunner {
public:
    PipelineRunner(const std::filesystem::path& models_path,
                   const std::string& task,
                   const std::string& device,
                   const ov::AnyMap& properties,
                   extension_sdk::IHostServices& host,
                   std::shared_ptr<ov::pipeline::ModuleFactory> factory);

    ov::AnyMap generate(const ov::AnyMap& canonical_inputs) override;

private:
    std::shared_ptr<ov::pipeline::ModulePipelineImpl> m_impl;
    std::shared_ptr<const ov::pipeline::PipelineDesc> m_desc;
};

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
