// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstring>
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

    // The capability objects live as long as the module: the host keeps the pointers it gets here for the whole
    // lifetime of the library. A family set without any converter leaves `m_exporter` empty, and an empty exporter
    // declares no model type, so it is not submitted at all.
    void register_capabilities(extension_sdk::IRegistrar& registrar) override {
        if (!m_provider.empty()) {
            registrar.add_generic_pipeline_provider(&m_provider);
        }
        if (!m_exporter.empty()) {
            registrar.add_model_exporter(&m_exporter);
        }
    }

private:
    pipeline::ext::ComposablePipelineProvider m_provider;
    pipeline::ext::ComposableModelExporter m_exporter;
};

}  // namespace

extern "C" OV_GENAI_EXTENSION_EXPORT int ov_genai_query_extension(const OvGenaiExtensionHostInfo* host,
                                                                  OvGenaiExtensionManifest* out) noexcept {
    if (!host || !out || !host->services) {
        return OV_GENAI_EXT_ERR_BAD_ARGS;
    }
    // GA-12: reject an incompatible host before any C++ object is built from its services pointer. A mismatched host
    // (other SPI major, a host older than this extension's SPI minor, or another compile configuration) has a different
    // IHostServices vtable layout and a different std::string/container ABI, so constructing the module first would
    // cross an incompatible boundary and could corrupt memory instead of failing the handshake.
    if (host->spi_major != OV_GENAI_EXTENSION_SDK_SPI_MAJOR || host->spi_minor < OV_GENAI_EXTENSION_SDK_SPI_MINOR ||
        host->abi_tag == nullptr || std::strcmp(host->abi_tag, extension_sdk::abi_tag()) != 0) {
        return OV_GENAI_EXT_ERR_UNSUPPORTED;
    }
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
