// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "openvino/genai/extension/extension_spi.hpp"

namespace ov {
namespace genai {
namespace detail {

/** A GenAI extension that passed the handshake. Owns the library handle and the module created by the extension. */
struct LoadedExtension {
    LoadedExtension() = default;
    LoadedExtension(const LoadedExtension&) = delete;
    LoadedExtension& operator=(const LoadedExtension&) = delete;
    ~LoadedExtension();

    std::filesystem::path path;
    std::shared_ptr<void> library;  // declared first: destroyed last, after the module
    std::string name;
    std::string version;
    spi::IExtensionModule* module = nullptr;
    void (*destroy)(spi::IExtensionModule*) = nullptr;
    spi::IGenericPipelineProvider* provider = nullptr;
    std::vector<std::string> tasks;
    spi::IModelExporter* exporter = nullptr;  // optional capability (SPI 1.1)
    std::vector<std::string> model_types;     // declared by `exporter`
};

struct RouteMatch {
    std::shared_ptr<LoadedExtension> extension;
    std::string task;
};

/**
 * Process wide registry of explicitly loaded extension libraries.
 * It is intentionally never destroyed: loaded libraries are pinned for the process lifetime.
 */
class ExtensionRegistry {
public:
    static ExtensionRegistry& instance();

    /** Loads a library, runs the GenAI handshake and / or hands it to the OpenVINO Core. Atomic. */
    void add_library(const std::filesystem::path& library_path);

    /** Picks exactly one provider for the request or throws. `requested_task` may be empty. */
    RouteMatch resolve(const std::string& requested_task, const std::filesystem::path& models_path);

    /**
     * Converts a checkpoint with the extension that declares `model_type`, or returns nullopt if no loaded extension
     * does. `options` are the user's genai-cli export options (canonical values). Throws if the extension rejects them
     * or the conversion fails. The returned report gets the key `ov_extensions` (loaded OpenVINO runtime extensions).
     */
    std::optional<ov::AnyMap> export_model(const std::string& model_type,
                                           const std::filesystem::path& model_dir,
                                           const std::filesystem::path& output_dir,
                                           const ov::AnyMap& options,
                                           bool dry_run);

private:
    ExtensionRegistry() = default;

    std::mutex m_mutex;
    std::set<std::filesystem::path> m_paths;
    std::vector<std::filesystem::path> m_ov_extension_paths;  // loaded libraries with an OpenVINO entry point
    std::vector<std::shared_ptr<LoadedExtension>> m_extensions;
};

}  // namespace detail
}  // namespace genai
}  // namespace ov
