// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>

#include "entry/composable_provider.hpp"
#include "entry/model_exporter.hpp"
#include "families/family_registry.hpp"
#include "openvino/genai/extension_sdk/extension_sdk.hpp"
#include "openvino/genai/extension_sdk/generic_pipeline_provider.hpp"
#include "openvino/genai/extension_sdk/model_exporter.hpp"

namespace {

using namespace ov::genai;

class GenAIExtensionModule final : public extension_sdk::IExtensionModule {
public:
    explicit GenAIExtensionModule(extension_sdk::IHostServices* host)
        : m_provider(host, pipeline::ext::builtin_families()),
          m_exporter(pipeline::ext::builtin_families(), host) {}

    const char* name() const noexcept override {
        return "openvino_genai_extension";
    }

    void* query_capability(extension_sdk::CapabilityId id) noexcept override {
        switch (id) {
        case extension_sdk::CapabilityId::GenericPipelineProvider:
            return static_cast<extension_sdk::IGenericPipelineProvider*>(&m_provider);
        case extension_sdk::CapabilityId::ModelExporter:
            return m_exporter.empty() ? nullptr : static_cast<extension_sdk::IModelExporter*>(&m_exporter);
        default:
            return nullptr;
        }
    }

private:
    pipeline::ext::ComposablePipelineProvider m_provider;
    pipeline::ext::ComposableModelExporter m_exporter;
};

}  // namespace

extern "C" OV_GENAI_EXTENSION_EXPORT int ov_genai_query_extension(const OvGenaiExtensionHostInfo* host,
                                                                  OvGenaiExtensionManifest* out) noexcept {
    if (!host || !out || host->struct_size < sizeof(OvGenaiExtensionHostInfo) || !host->services) {
        return OV_GENAI_EXT_ERR_BAD_ARGS;
    }
    out->struct_size = sizeof(OvGenaiExtensionManifest);
    out->spi_major = OV_GENAI_EXTENSION_SDK_SPI_MAJOR;
    out->spi_minor = OV_GENAI_EXTENSION_SDK_SPI_MINOR;
    out->abi_tag = extension_sdk::abi_tag();
    out->name = "openvino_genai_extension";
    out->version = "1";
#ifdef GENAI_EXT_RUNTIME_EXTENSION_SONAME
    static const char* const kRuntimeExtensionSonames[] = {GENAI_EXT_RUNTIME_EXTENSION_SONAME};
    out->runtime_extension_sonames = kRuntimeExtensionSonames;
    out->runtime_extension_count = 1;
#else
    out->runtime_extension_sonames = nullptr;
    out->runtime_extension_count = 0;
#endif
    try {
        out->module = new GenAIExtensionModule(host->services);
    } catch (...) {
        return OV_GENAI_EXT_ERR_INTERNAL;
    }
    out->destroy = [](extension_sdk::IExtensionModule* module) {
        delete static_cast<GenAIExtensionModule*>(module);
    };
    return OV_GENAI_EXT_OK;
}
