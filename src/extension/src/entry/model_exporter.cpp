// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "entry/model_exporter.hpp"

#include <algorithm>

#include "openvino/core/except.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

ComposableModelExporter::ComposableModelExporter(const std::vector<FamilyDescriptor>& families, extension_sdk::IHostServices* host)
    : m_host(host) {
    for (const auto& family : families) {
        if (family.export_model == nullptr) {
            continue;
        }
        OPENVINO_ASSERT(!family.model_types.empty(), "family '", family.name, "' has a converter but no model types");
        for (const auto& other : m_families) {
            for (const auto& model_type : family.model_types) {
                OPENVINO_ASSERT(std::find(other.model_types.begin(), other.model_types.end(), model_type) ==
                                    other.model_types.end(),
                                "families '",
                                other.name,
                                "' and '",
                                family.name,
                                "' both convert model type '",
                                model_type,
                                "'");
            }
        }
        m_families.push_back(family);
    }
}

bool ComposableModelExporter::empty() const {
    return m_families.empty();
}

std::vector<std::string> ComposableModelExporter::declared_model_types() const {
    std::vector<std::string> types;
    for (const auto& family : m_families) {
        types.insert(types.end(), family.model_types.begin(), family.model_types.end());
    }
    return types;
}

ov::AnyMap ComposableModelExporter::export_model(const ov::AnyMap& request) {
    const auto it = request.find("model_type");
    OPENVINO_ASSERT(it != request.end(), "export request has no 'model_type'");
    const auto model_type = it->second.as<std::string>();
    for (const auto& family : m_families) {
        if (std::find(family.model_types.begin(), family.model_types.end(), model_type) != family.model_types.end()) {
            return family.export_model(m_host->core(), request);
        }
    }
    OPENVINO_THROW("no family of this extension converts model type '", model_type, "'");
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
