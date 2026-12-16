// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @file extension_spi.hpp
 * @brief Service provider interface between the OpenVINO GenAI host (libopenvino_genai) and GenAI extension libraries.
 *
 * A GenAI extension library exports exactly one C symbol, `ov_genai_query_extension`. The host calls it right after
 * `dlopen`, validates the returned manifest and then talks to the extension only through the pure virtual interfaces
 * below. The extension must not link against libopenvino_genai; it only includes this header and OpenVINO.
 *
 * Only the canonical value set (see generic_pipeline.hpp) may cross this boundary through ov::AnyMap.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/extension_abi.h"
#include "openvino/runtime/core.hpp"

#define OV_GENAI_EXTENSION_SPI_MAJOR 1u
#define OV_GENAI_EXTENSION_SPI_MINOR 1u

/** @brief Name of the entry point every GenAI extension library must export. */
#define OV_GENAI_EXTENSION_ENTRY_NAME "ov_genai_query_extension"

#if defined(_WIN32)
#    define OV_GENAI_EXTENSION_EXPORT __declspec(dllexport)
#elif defined(__GNUC__) || defined(__clang__)
#    define OV_GENAI_EXTENSION_EXPORT __attribute__((visibility("default")))
#else
#    define OV_GENAI_EXTENSION_EXPORT
#endif

namespace ov {
namespace genai {
namespace spi {

/** @brief Capability slots an extension module may implement. */
enum class CapabilityId : uint32_t {
    GenericPipelineProvider = 1,
    PipelineProvider = 2,  // reserved, not implemented by the host yet
    ModelExporter = 3,     // optional, SPI 1.1: how the extension converts the checkpoints of its models
};

/** @brief Services the host injects into the extension (host -> extension, one way). */
class IHostServices {
public:
    virtual ~IHostServices() = default;

    /** @brief Process wide ov::Core of the host. Extensions must not call set_property on it. */
    virtual ov::Core& core() = 0;

    /** @brief Reserved for versioned optional services. Always returns nullptr in SPI 1.0. */
    virtual const void* query_service(const char* id, uint32_t version) = 0;
};

/** @brief A constructed pipeline instance owned by the host adapter. */
class IGenericRunner {
public:
    virtual ~IGenericRunner() = default;

    /**
     * @brief Runs the pipeline. Inputs and outputs are restricted to the canonical value set. Returned tensors must own
     * their memory. Input tensors and callbacks must not be retained after the call returns.
     */
    virtual ov::AnyMap generate(const ov::AnyMap& canonical_inputs) = 0;
};

/** @brief Creates GenericPipeline runners for the tasks it declares. */
class IGenericPipelineProvider {
public:
    virtual ~IGenericPipelineProvider() = default;

    /** @brief Tasks this provider can serve. Must be non-empty and stable. */
    virtual std::vector<std::string> declared_tasks() const = 0;

    /**
     * @brief Read-only claim check. Returns the matched task name or an empty string if `models_path` is not served.
     * Must not read models or allocate device resources.
     * @param requested_task Empty when the caller did not specify a task.
     */
    virtual std::string probe(const std::filesystem::path& models_path, const std::string& requested_task) const = 0;

    virtual std::unique_ptr<IGenericRunner> create_runner(const std::string& task,
                                                          const std::filesystem::path& models_path,
                                                          const std::string& device,
                                                          const ov::AnyMap& canonical_props) = 0;
};

/**
 * @brief Optional capability: converts the original checkpoints of the model types the extension serves into the model
 * bundle its pipelines load, with the modeling code of the extension, in the calling process (genai-cli export).
 * Models the extension does not declare are converted by the caller itself.
 */
class IModelExporter {
public:
    virtual ~IModelExporter() = default;

    /** @brief `model_type` values (top level key of the checkpoint's config.json) this exporter converts. Non-empty. */
    virtual std::vector<std::string> declared_model_types() const = 0;

    /**
     * @brief Converts `request["model_dir"]` (original checkpoint) into `request["output_dir"]` (complete bundle:
     * IR, assets, pipeline yaml) and returns a report.
     *
     * Request keys (canonical value set): `model_type`, `model_dir`, `output_dir` (std::string paths), `dry_run`
     * (bool, present only when true: validate the options and describe the result without reading weights or
     * writing anything) and the genai-cli export options the user set, keyed by their long names with '_' (e.g.
     * `weight_format`). Options are validated before any weight is read; an option the extension does not support
     * throws: the caller does not fall back to another converter for a model the extension declared.
     *
     * Report (canonical value set): `submodels` (std::vector<ov::AnyMap>), one entry per written IR with `name`,
     * `file` (relative to the output directory) and, when the IR must be weight compressed by the caller, `compression`
     * (ov::AnyMap with the nncf.compress_weights parameters of genai-cli's WeightCompressionConfig: `mode`, `ratio`,
     * `group_size`, ...). The extension resolves the user's compression options against its policy per IR; the caller
     * only executes the result. May be called from any thread; blocks until the conversion is done.
     */
    virtual ov::AnyMap export_model(const ov::AnyMap& request) = 0;
};

/** @brief Root object of an extension library. */
class IExtensionModule {
public:
    virtual ~IExtensionModule() = default;

    virtual const char* name() const noexcept = 0;

    /**
     * @brief Returns the interface for `id` or nullptr. For GenericPipelineProvider the returned pointer must be an
     * `IGenericPipelineProvider*` converted to `void*`, for ModelExporter an `IModelExporter*`.
     */
    virtual void* query_capability(CapabilityId id) noexcept = 0;
};

}  // namespace spi
}  // namespace genai
}  // namespace ov

extern "C" {

typedef enum OvGenaiExtensionStatus {
    OV_GENAI_EXT_OK = 0,
    OV_GENAI_EXT_ERR_BAD_ARGS = -1,
    OV_GENAI_EXT_ERR_INTERNAL = -2,
    OV_GENAI_EXT_ERR_UNSUPPORTED = -3
} OvGenaiExtensionStatus;

/** @brief Host description passed to the extension entry point. */
typedef struct OvGenaiExtensionHostInfo {
    uint32_t struct_size;
    uint32_t spi_major;
    uint32_t spi_minor;
    uint32_t toolchain_abi_flags;  // ov_runtime_extension_current_toolchain_flags() of the host
    const char* genai_version;
    ov::genai::spi::IHostServices* services;
} OvGenaiExtensionHostInfo;

/** @brief Manifest filled by the extension. */
typedef struct OvGenaiExtensionManifest {
    uint32_t struct_size;
    uint32_t spi_major;
    uint32_t spi_minor;
    uint32_t toolchain_abi_flags;
    const char* name;
    const char* version;
    ov::genai::spi::IExtensionModule* module;                  // allocated by the extension
    void (*destroy)(ov::genai::spi::IExtensionModule* module);  // releases `module` inside the extension
} OvGenaiExtensionManifest;

/** @brief Signature of the single symbol exported by an extension. Must not throw. */
typedef int (*ov_genai_query_extension_fn)(const OvGenaiExtensionHostInfo* host,
                                           OvGenaiExtensionManifest* out) noexcept;

}  // extern "C"
