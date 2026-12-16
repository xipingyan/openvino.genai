// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "extension_host/extension_registry.hpp"

#include <algorithm>
#include <sstream>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

#include "openvino/core/except.hpp"
#include "openvino/genai/version.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {
namespace detail {

namespace {

#ifdef _WIN32
std::shared_ptr<void> open_library(const std::filesystem::path& path) {
    HMODULE handle = LoadLibraryW(path.wstring().c_str());
    OPENVINO_ASSERT(handle != nullptr, "Cannot load extension library '", path.string(), "'");
    return {reinterpret_cast<void*>(handle), [](void* h) {
                FreeLibrary(reinterpret_cast<HMODULE>(h));
            }};
}

void* find_symbol(const std::shared_ptr<void>& library, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(library.get()), name));
}
#else
std::shared_ptr<void> open_library(const std::filesystem::path& path) {
    void* handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* reason = dlerror();
        OPENVINO_THROW("Cannot load extension library '", path.string(), "': ", reason ? reason : "unknown error");
    }
    return {handle, [](void* h) {
                dlclose(h);
            }};
}

void* find_symbol(const std::shared_ptr<void>& library, const char* name) {
    return dlsym(library.get(), name);
}
#endif

class HostServices final : public spi::IHostServices {
public:
    ov::Core& core() override {
        return utils::singleton_core();
    }
    const void* query_service(const char*, uint32_t) override {
        return nullptr;
    }
};

HostServices& host_services() {
    static HostServices services;
    return services;
}

std::string hex(uint32_t value) {
    std::ostringstream ss;
    ss << "0x" << std::hex << value;
    return ss.str();
}

// Runs the handshake. Throws ov::Exception, never leaves a half initialized module behind.
std::shared_ptr<LoadedExtension> handshake(const std::filesystem::path& path,
                                           const std::shared_ptr<void>& library,
                                           void* entry_symbol) {
    static const std::string genai_version = ov::genai::get_version().buildNumber;
    const uint32_t host_flags = ov_runtime_extension_current_toolchain_flags();

    OvGenaiExtensionHostInfo host{};
    host.struct_size = sizeof(host);
    host.spi_major = OV_GENAI_EXTENSION_SPI_MAJOR;
    host.spi_minor = OV_GENAI_EXTENSION_SPI_MINOR;
    host.toolchain_abi_flags = host_flags;
    host.genai_version = genai_version.c_str();
    host.services = &host_services();

    OvGenaiExtensionManifest manifest{};
    manifest.struct_size = sizeof(manifest);
    const int status = reinterpret_cast<ov_genai_query_extension_fn>(entry_symbol)(&host, &manifest);

    auto result = std::make_shared<LoadedExtension>();
    result->library = library;
    result->module = manifest.module;
    result->destroy = manifest.destroy;  // ~LoadedExtension releases the module on any failure below

    const std::string where = "GenAI extension '" + path.string() + "'";
    OPENVINO_ASSERT(status == OV_GENAI_EXT_OK, where, ": entry point failed with status ", status);
    OPENVINO_ASSERT(manifest.struct_size >= sizeof(OvGenaiExtensionManifest),
                    where,
                    ": manifest is too small (",
                    manifest.struct_size,
                    " < ",
                    sizeof(OvGenaiExtensionManifest),
                    ")");
    OPENVINO_ASSERT(manifest.spi_major == OV_GENAI_EXTENSION_SPI_MAJOR &&
                        manifest.spi_minor <= OV_GENAI_EXTENSION_SPI_MINOR,
                    where,
                    ": SPI version mismatch, extension ",
                    manifest.spi_major,
                    ".",
                    manifest.spi_minor,
                    " vs host ",
                    OV_GENAI_EXTENSION_SPI_MAJOR,
                    ".",
                    OV_GENAI_EXTENSION_SPI_MINOR);
    OPENVINO_ASSERT(manifest.toolchain_abi_flags == host_flags,
                    where,
                    ": toolchain ABI mismatch, extension flags ",
                    hex(manifest.toolchain_abi_flags),
                    " vs host flags ",
                    hex(host_flags));
    OPENVINO_ASSERT(manifest.module != nullptr && manifest.destroy != nullptr,
                    where,
                    ": manifest has no module or no destroy function");

    result->name = manifest.name ? manifest.name : "<unnamed>";
    result->version = manifest.version ? manifest.version : "";
    result->path = path;
    try {
        result->provider = static_cast<spi::IGenericPipelineProvider*>(
            manifest.module->query_capability(spi::CapabilityId::GenericPipelineProvider));
        OPENVINO_ASSERT(result->provider != nullptr, where, ": does not provide GenericPipelineProvider");
        result->tasks = result->provider->declared_tasks();
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception& e) {
        OPENVINO_THROW(where, ": ", e.what());
    }
    OPENVINO_ASSERT(!result->tasks.empty(), where, ": declares no tasks");
    for (const auto& task : result->tasks) {
        OPENVINO_ASSERT(!task.empty(), where, ": declares an empty task name");
    }
    std::set<std::string> unique(result->tasks.begin(), result->tasks.end());
    OPENVINO_ASSERT(unique.size() == result->tasks.size(), where, ": declares a task more than once");

    // Optional capability of SPI >= 1.1: converting the checkpoints of the declared model types.
    if (manifest.spi_minor >= 1) {
        try {
            result->exporter =
                static_cast<spi::IModelExporter*>(manifest.module->query_capability(spi::CapabilityId::ModelExporter));
            if (result->exporter != nullptr) {
                result->model_types = result->exporter->declared_model_types();
            }
        } catch (const ov::Exception&) {
            throw;
        } catch (const std::exception& e) {
            OPENVINO_THROW(where, ": ", e.what());
        }
        if (result->exporter != nullptr) {
            OPENVINO_ASSERT(!result->model_types.empty(), where, ": ModelExporter declares no model types");
            for (const auto& model_type : result->model_types) {
                OPENVINO_ASSERT(!model_type.empty(), where, ": declares an empty model type");
            }
            std::set<std::string> unique_types(result->model_types.begin(), result->model_types.end());
            OPENVINO_ASSERT(unique_types.size() == result->model_types.size(),
                            where,
                            ": declares a model type more than once");
        }
    }
    return result;
}

bool has_ov_entry(const std::shared_ptr<void>& library) {
    return find_symbol(library, OV_RUNTIME_EXTENSION_ENTRY_NAME) != nullptr ||
           find_symbol(library, "create_extensions") != nullptr;
}

}  // namespace

LoadedExtension::~LoadedExtension() {
    if (module != nullptr && destroy != nullptr) {
        destroy(module);
    }
}

ExtensionRegistry& ExtensionRegistry::instance() {
    static ExtensionRegistry* registry = new ExtensionRegistry();
    return *registry;
}

void ExtensionRegistry::add_library(const std::filesystem::path& library_path) {
    std::error_code ec;
    std::filesystem::path path = std::filesystem::weakly_canonical(library_path, ec);
    if (ec) {
        path = library_path;
    }

    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_paths.count(path)) {
        return;
    }

    auto library = open_library(path);
    void* genai_entry = find_symbol(library, OV_GENAI_EXTENSION_ENTRY_NAME);
    const bool ov_entry = has_ov_entry(library);
    OPENVINO_ASSERT(genai_entry != nullptr || ov_entry,
                    "not an OpenVINO / GenAI extension: '",
                    path.string(),
                    "' exports neither '",
                    OV_GENAI_EXTENSION_ENTRY_NAME,
                    "' nor an OpenVINO extension entry point");

    std::shared_ptr<LoadedExtension> loaded;
    if (genai_entry != nullptr) {
        loaded = handshake(path, library, genai_entry);
        for (const auto& existing : m_extensions) {
            for (const auto& task : loaded->tasks) {
                OPENVINO_ASSERT(std::find(existing->tasks.begin(), existing->tasks.end(), task) ==
                                    existing->tasks.end(),
                                "GenAI extension '",
                                path.string(),
                                "' declares task '",
                                task,
                                "' which is already declared by '",
                                existing->path.string(),
                                "'");
            }
            for (const auto& model_type : loaded->model_types) {
                OPENVINO_ASSERT(std::find(existing->model_types.begin(), existing->model_types.end(), model_type) ==
                                    existing->model_types.end(),
                                "GenAI extension '",
                                path.string(),
                                "' declares model type '",
                                model_type,
                                "' which is already declared by '",
                                existing->path.string(),
                                "'");
            }
        }
    }
    if (ov_entry) {
        utils::singleton_core().add_extension(path);  // OpenVINO runs its own handshake and pins the library
        m_ov_extension_paths.push_back(path);
    }

    if (loaded) {
        m_extensions.push_back(std::move(loaded));
    }
    m_paths.insert(path);
}

RouteMatch ExtensionRegistry::resolve(const std::string& requested_task, const std::filesystem::path& models_path) {
    std::vector<std::shared_ptr<LoadedExtension>> snapshot;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        snapshot = m_extensions;
    }

    std::vector<RouteMatch> matches;
    bool task_declared = requested_task.empty();
    for (const auto& extension : snapshot) {
        if (!requested_task.empty()) {
            if (std::find(extension->tasks.begin(), extension->tasks.end(), requested_task) ==
                extension->tasks.end()) {
                continue;
            }
            task_declared = true;
        }
        std::string task;
        try {
            task = extension->provider->probe(models_path, requested_task);
        } catch (const std::exception& e) {
            OPENVINO_THROW("GenAI extension '", extension->path.string(), "': probe failed: ", e.what());
        }
        if (task.empty()) {
            continue;
        }
        OPENVINO_ASSERT(std::find(extension->tasks.begin(), extension->tasks.end(), task) != extension->tasks.end(),
                        "GenAI extension '",
                        extension->path.string(),
                        "' returned undeclared task '",
                        task,
                        "' from probe()");
        matches.push_back({extension, task});
    }

    OPENVINO_ASSERT(task_declared,
                    "no registered extension declares task '",
                    requested_task,
                    "'. Call ov::genai::add_extension(...) first.");
    OPENVINO_ASSERT(!matches.empty(),
                    "no registered extension handles '",
                    models_path.string(),
                    "' (task='",
                    requested_task,
                    "'). Call ov::genai::add_extension(...) first.");
    if (matches.size() > 1) {
        std::ostringstream ss;
        for (const auto& match : matches) {
            ss << " [" << match.extension->path.string() << " -> " << match.task << "]";
        }
        OPENVINO_THROW("ambiguous GenericPipeline route for '", models_path.string(), "':", ss.str());
    }
    return matches.front();
}

std::optional<ov::AnyMap> ExtensionRegistry::export_model(const std::string& model_type,
                                                          const std::filesystem::path& model_dir,
                                                          const std::filesystem::path& output_dir,
                                                          const ov::AnyMap& options,
                                                          bool dry_run) {
    std::shared_ptr<LoadedExtension> owner;
    std::vector<std::string> ov_extensions;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto& extension : m_extensions) {
            if (std::find(extension->model_types.begin(), extension->model_types.end(), model_type) !=
                extension->model_types.end()) {
                owner = extension;  // at most one: add_library rejects duplicate model types
                break;
            }
        }
        for (const auto& path : m_ov_extension_paths) {
            ov_extensions.push_back(path.string());
        }
    }
    if (!owner) {
        return std::nullopt;
    }

    ov::AnyMap request = options;
    request["model_type"] = model_type;
    request["model_dir"] = model_dir.string();
    request["output_dir"] = output_dir.string();
    if (dry_run) {
        request["dry_run"] = true;
    }
    try {
        ov::AnyMap report = owner->exporter->export_model(request);
        report["ov_extensions"] = ov_extensions;
        return report;
    } catch (const std::exception& e) {
        OPENVINO_THROW("GenAI extension '", owner->path.string(), "': ", e.what());
    }
}

}  // namespace detail
}  // namespace genai
}  // namespace ov
