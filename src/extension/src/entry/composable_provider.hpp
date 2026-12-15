// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <set>
#include <string>
#include <vector>

#include "families/family_registry.hpp"
#include "openvino/genai/extension/extension_spi.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// Serves every task declared by the compiled-in families through the YAML pipeline engine.
class ComposablePipelineProvider final : public spi::IGenericPipelineProvider {
public:
    ComposablePipelineProvider(spi::IHostServices* host, const std::vector<FamilyDescriptor>& families);

    std::vector<std::string> declared_tasks() const override;

    std::string probe(const std::filesystem::path& models_path, const std::string& requested_task) const override;

    std::unique_ptr<spi::IGenericRunner> create_runner(const std::string& task,
                                                       const std::filesystem::path& models_path,
                                                       const std::string& device,
                                                       const ov::AnyMap& canonical_props) override;

private:
    spi::IHostServices* m_host;
    std::vector<FamilyDescriptor> m_families;
    std::set<std::string> m_tasks;
};

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
