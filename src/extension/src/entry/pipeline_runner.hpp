// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <memory>
#include <string>

#include "engine/core/pipeline_impl.hpp"
#include "openvino/genai/extension/extension_spi.hpp"
#include "pipeline/engine/registry/module_factory.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// Builds a YAML pipeline from a model directory and serves it as an IGenericRunner.
class PipelineRunner final : public spi::IGenericRunner {
public:
    PipelineRunner(const std::filesystem::path& models_path,
                   const std::string& device,
                   const ov::AnyMap& properties,
                   spi::IHostServices& host,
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
