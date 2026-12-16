// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>

#include "entry/composable_provider.hpp"
#include "entry/model_exporter.hpp"
#include "families/family_registry.hpp"
#include "openvino/genai/extension/extension_spi.hpp"

namespace {

using namespace ov::genai;

class GenAIExtensionModule final : public spi::IExtensionModule {
public:
    explicit GenAIExtensionModule(spi::IHostServices* host)
        : m_provider(host, pipeline::ext::builtin_families()),
          m_exporter(pipeline::ext::builtin_families(), host) {}

    const char* name() const noexcept override {
        return "openvino_genai_extension";
    }

    void* query_capability(spi::CapabilityId id) noexcept override {
        switch (id) {
        case spi::CapabilityId::GenericPipelineProvider:
            return static_cast<spi::IGenericPipelineProvider*>(&m_provider);
        case spi::CapabilityId::ModelExporter:
            return m_exporter.empty() ? nullptr : static_cast<spi::IModelExporter*>(&m_exporter);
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
    out->spi_major = OV_GENAI_EXTENSION_SPI_MAJOR;
    out->spi_minor = OV_GENAI_EXTENSION_SPI_MINOR;
    out->toolchain_abi_flags = ov_runtime_extension_current_toolchain_flags();
    out->name = "openvino_genai_extension";
    out->version = "1";
    try {
        out->module = new GenAIExtensionModule(host->services);
    } catch (...) {
        return OV_GENAI_EXT_ERR_INTERNAL;
    }
    out->destroy = [](spi::IExtensionModule* module) {
        delete static_cast<GenAIExtensionModule*>(module);
    };
    return OV_GENAI_EXT_OK;
}
