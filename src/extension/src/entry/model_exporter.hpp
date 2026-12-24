// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string>
#include <vector>

#include "families/family_registry.hpp"
#include "openvino/genai/extension_sdk/extension_sdk.hpp"
#include "openvino/genai/extension_sdk/generic_pipeline_provider.hpp"
#include "openvino/genai/extension_sdk/model_exporter.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// Serves the converters of the compiled-in families (those with an export_model) through extension_sdk::IModelExporter.
class ComposableModelExporter final : public extension_sdk::IModelExporter {
public:
    /// `host` provides the ov::Core with the OpenVINO runtime extensions that were loaded, which the converters use.
    ComposableModelExporter(const std::vector<FamilyDescriptor>& families, extension_sdk::IHostServices* host);

    /// False when no family has a converter: the extension then does not offer the capability.
    bool empty() const;

    std::vector<std::string> declared_model_types() const override;

    ov::AnyMap export_model(const ov::AnyMap& request) override;

private:
    extension_sdk::IHostServices* m_host;
    std::vector<FamilyDescriptor> m_families;  // only the ones with an export_model
};

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
