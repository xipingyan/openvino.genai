// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "extension_host/extension_registry.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <dlfcn.h>
#endif

#include <nlohmann/json.hpp>

#include "openvino/core/except.hpp"
#include "openvino/genai/version.hpp"
#include "utils.hpp"

namespace ov {
namespace genai {
namespace detail {

namespace {

constexpr const char* kPipelineConfigName = "openvino_genai_pipeline.json";
constexpr std::uintmax_t kMaxPipelineConfigBytes = 1u << 20;
constexpr const char* kOvQueryEntryName = "ov_query_runtime_extension";
constexpr const char* kOvEntryName = "ov_create_runtime_extensions";
constexpr const char* kOvLegacyEntryName = "create_extensions";

// Libraries are pinned for the process lifetime: the handle is never released.
#ifdef _WIN32
void* open_library(const std::filesystem::path& path) {
    HMODULE handle = LoadLibraryW(path.wstring().c_str());
    OPENVINO_ASSERT(handle != nullptr, "Cannot load extension library '", path.string(), "'");
    return reinterpret_cast<void*>(handle);
}

void* find_symbol(void* library, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(library), name));
}

// Path of an already loaded library given by its module name; empty if it is not loaded.
std::filesystem::path loaded_library_path(const std::string& name) {
    HMODULE handle = GetModuleHandleA(name.c_str());
    if (handle == nullptr) {
        return {};
    }
    std::wstring buffer(32768, L'\0');
    const DWORD size = GetModuleFileNameW(handle, buffer.data(), static_cast<DWORD>(buffer.size()));
    buffer.resize(size);
    return std::filesystem::path(buffer);
}

// Canonical path of the library `library` was loaded from; empty if Windows cannot tell.
std::filesystem::path module_path(void* library) {
    std::wstring buffer(32768, L'\0');
    const DWORD size = GetModuleFileNameW(reinterpret_cast<HMODULE>(library),
                                          buffer.data(),
                                          static_cast<DWORD>(buffer.size()));
    if (size == 0 || size >= buffer.size()) {
        return {};
    }
    buffer.resize(size);
    return std::filesystem::path(buffer);
}
#else
void* open_library(const std::filesystem::path& path) {
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* reason = dlerror();
        OPENVINO_THROW("Cannot load extension library '", path.string(), "': ", reason ? reason : "unknown error");
    }
    return handle;
}

void* find_symbol(void* library, const char* name) {
    return dlsym(library, name);
}

// Path of an already loaded library given by its soname; empty if it is not loaded. Never loads anything.
std::filesystem::path loaded_library_path(const std::string& soname) {
    void* handle = dlopen(soname.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (handle == nullptr) {
        return {};
    }
    void* symbol = nullptr;
    for (const char* name : {kOvQueryEntryName, kOvEntryName, kOvLegacyEntryName}) {
        symbol = dlsym(handle, name);
        if (symbol != nullptr) {
            break;
        }
    }
    std::filesystem::path result;
    Dl_info info{};
    if (symbol != nullptr && dladdr(symbol, &info) != 0 && info.dli_fname != nullptr) {
        result = info.dli_fname;
    }
    dlclose(handle);  // only drops the reference taken by dlopen above
    return result;
}

// Canonical path of the file `library` was loaded from. The address of a symbol this library defines maps to that file
// through dladdr, which is the only POSIX way to learn where a bare name resolved by the loader really lives.
std::filesystem::path module_path(void* library) {
    void* symbol = nullptr;
    for (const char* name : {OV_GENAI_EXTENSION_ENTRY_NAME, kOvQueryEntryName, kOvEntryName, kOvLegacyEntryName}) {
        symbol = dlsym(library, name);
        if (symbol != nullptr) {
            break;
        }
    }
    if (symbol == nullptr) {
        // No entry point at all: dlopen() returned a link_map* (not a code address inside the library), which dladdr()
        // cannot resolve, so the path stays the one the caller gave.
        symbol = library;
    }
    Dl_info info{};
    if (dladdr(symbol, &info) == 0 || info.dli_fname == nullptr) {
        return {};
    }
    return std::filesystem::path(info.dli_fname);
}
#endif

std::filesystem::path canonical_path(const std::filesystem::path& path) {
    std::error_code ec;
    auto result = std::filesystem::weakly_canonical(path, ec);
    return ec ? std::filesystem::absolute(path) : result;
}

bool path_exists(const std::filesystem::path& path) {
    std::error_code ec;
    return std::filesystem::exists(path, ec) && !ec;
}

// A library named by a bare file name only ("libfoo.so"): no directory part, so the loader has to look it up.
bool is_bare_name(const std::filesystem::path& path) {
    return !path.has_parent_path();
}

// The path handed to dlopen / LoadLibraryW: the canonical file when it exists, else the input as is. A bare library
// name that names no file in the current directory (e.g. "libfoo.so") must reach the loader unchanged so that the
// loader's own search (LD_LIBRARY_PATH, DYLD_LIBRARY_PATH, %PATH%) finds it, as ov::detail::resolve_extension_path
// does. weak_canonical() would otherwise turn it into a CWD anchored absolute path the loader never searches.
std::filesystem::path resolve_library_path(const std::filesystem::path& path) {
    if (is_bare_name(path) && !path_exists(path)) {
        return path;
    }
    const std::filesystem::path absolute = canonical_path(path);
    return path_exists(absolute) ? absolute : path;
}

// "libfoo.so.2700" -> "libfoo", "foo.dll" -> "foo"
std::string library_stem(const std::filesystem::path& path) {
    const std::string name = path.filename().string();
    for (const char* suffix : {".so", ".dll", ".dylib"}) {
        const auto pos = name.find(suffix);
        if (pos != std::string::npos) {
            return name.substr(0, pos);
        }
    }
    return name;
}

class HostServices final : public extension_sdk::IHostServices {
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

// Runs the handshake. Throws ov::Exception, never leaves a half initialized module behind.
std::shared_ptr<LoadedExtension> handshake(const std::filesystem::path& path, void* library, void* entry_symbol) {
    static const std::string genai_version = ov::genai::get_version().buildNumber;
    const char* host_tag = extension_sdk::abi_tag();

    OvGenaiExtensionHostInfo host{};
    host.struct_size = sizeof(host);
    host.spi_major = OV_GENAI_EXTENSION_SDK_SPI_MAJOR;
    host.spi_minor = OV_GENAI_EXTENSION_SDK_SPI_MINOR;
    host.abi_tag = host_tag;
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
    OPENVINO_ASSERT(manifest.spi_major == OV_GENAI_EXTENSION_SDK_SPI_MAJOR &&
                        manifest.spi_minor <= OV_GENAI_EXTENSION_SDK_SPI_MINOR,
                    where,
                    ": SPI version mismatch, extension ",
                    manifest.spi_major,
                    ".",
                    manifest.spi_minor,
                    " vs host ",
                    OV_GENAI_EXTENSION_SDK_SPI_MAJOR,
                    ".",
                    OV_GENAI_EXTENSION_SDK_SPI_MINOR);
    OPENVINO_ASSERT(manifest.abi_tag != nullptr && std::strcmp(manifest.abi_tag, host_tag) == 0,
                    where,
                    ": ABI mismatch, extension '",
                    manifest.abi_tag ? manifest.abi_tag : "<null>",
                    "' vs host '",
                    host_tag,
                    "'");
    OPENVINO_ASSERT(manifest.module != nullptr && manifest.destroy != nullptr,
                    where,
                    ": manifest has no module or no destroy function");

    result->name = manifest.name ? manifest.name : "<unnamed>";
    result->version = manifest.version ? manifest.version : "";
    result->path = path;
    if (manifest.runtime_extension_count > 0) {
        OPENVINO_ASSERT(manifest.runtime_extension_sonames != nullptr,
                        where,
                        ": runtime_extension_count > 0 but no sonames");
        for (uint32_t i = 0; i < manifest.runtime_extension_count; ++i) {
            OPENVINO_ASSERT(manifest.runtime_extension_sonames[i] != nullptr &&
                                manifest.runtime_extension_sonames[i][0] != '\0',
                            where,
                            ": empty runtime extension soname");
            result->runtime_extension_sonames.emplace_back(manifest.runtime_extension_sonames[i]);
        }
    }
    try {
        result->provider = static_cast<extension_sdk::IGenericPipelineProvider*>(
            manifest.module->query_capability(extension_sdk::CapabilityId::GenericPipelineProvider));
        if (result->provider != nullptr) {
            result->tasks = result->provider->declared_tasks();
        }
        result->exporter = static_cast<extension_sdk::IModelExporter*>(
            manifest.module->query_capability(extension_sdk::CapabilityId::ModelExporter));
        if (result->exporter != nullptr) {
            result->model_types = result->exporter->declared_model_types();
        }
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception& e) {
        OPENVINO_THROW(where, ": ", e.what());
    }
    OPENVINO_ASSERT(result->provider != nullptr || result->exporter != nullptr,
                    where,
                    ": provides none of the capabilities of this host (GenericPipelineProvider, ModelExporter)");
    if (result->provider != nullptr) {
        OPENVINO_ASSERT(!result->tasks.empty(), where, ": declares no tasks");
        for (const auto& task : result->tasks) {
            OPENVINO_ASSERT(!task.empty(), where, ": declares an empty task name");
        }
        std::set<std::string> unique(result->tasks.begin(), result->tasks.end());
        OPENVINO_ASSERT(unique.size() == result->tasks.size(), where, ": declares a task more than once");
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
    return result;
}

bool has_ov_entry(void* library) {
    return find_symbol(library, kOvQueryEntryName) != nullptr || find_symbol(library, kOvEntryName) != nullptr ||
           find_symbol(library, kOvLegacyEntryName) != nullptr;
}

// Top level `task` of <models_path>/openvino_genai_pipeline.json; empty if the file does not exist.
std::string read_pipeline_task(const std::filesystem::path& models_path) {
    const auto config = models_path / kPipelineConfigName;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(config, ec)) {
        return {};
    }
    const auto size = std::filesystem::file_size(config, ec);
    OPENVINO_ASSERT(!ec && size <= kMaxPipelineConfigBytes,
                    "'",
                    config.string(),
                    "' is unreadable or larger than ",
                    kMaxPipelineConfigBytes,
                    " bytes");
    std::ifstream stream(config, std::ios::binary);
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(stream);
    } catch (const nlohmann::json::exception& e) {
        OPENVINO_THROW("'", config.string(), "' is not valid JSON: ", e.what());
    }
    OPENVINO_ASSERT(json.is_object() && json.contains("task") && json["task"].is_string() &&
                        !json["task"].get<std::string>().empty(),
                    "'",
                    config.string(),
                    "' must be a JSON object with a non-empty string field 'task'");
    return json["task"].get<std::string>();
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
    // A path that exists on disk is canonicalized; a bare library name ("libfoo.so" found through LD_LIBRARY_PATH) is
    // handed to the loader as is and its real location is learned from the loaded module below.
    const std::filesystem::path requested = resolve_library_path(library_path);

    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_paths.count(requested) || m_paths.count(canonical_path(requested))) {
        return;
    }

    void* library = open_library(requested);
    // Dedup key: the file the loader actually opened, not the string the caller passed. Loading "libfoo.so" through
    // the system search and the same file by its full path must register the extension once.
    const std::filesystem::path path = [&] {
        const std::filesystem::path resolved = module_path(library);
        return resolved.empty() ? canonical_path(requested) : canonical_path(resolved);
    }();
    if (m_paths.count(path)) {
        return;  // the same file was registered under its canonical path already
    }
    void* genai_entry = find_symbol(library, OV_GENAI_EXTENSION_ENTRY_NAME);
    const bool ov_entry = has_ov_entry(library);
    OPENVINO_ASSERT(genai_entry != nullptr || ov_entry,
                    "not an OpenVINO / GenAI extension: '",
                    path.string(),
                    "' exports neither '",
                    OV_GENAI_EXTENSION_ENTRY_NAME,
                    "' nor an OpenVINO extension entry point");

    // Everything that can be rejected is checked before the first registration with the OpenVINO Core.
    std::shared_ptr<LoadedExtension> loaded;
    std::vector<std::filesystem::path> ov_paths;  // libraries to register with the Core, in order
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
        for (const auto& soname : loaded->runtime_extension_sonames) {
            const auto dependency = loaded_library_path(soname);
            OPENVINO_ASSERT(!dependency.empty(),
                            "GenAI extension '",
                            path.string(),
                            "' depends on '",
                            soname,
                            "' which is not loaded: the DT_NEEDED entry of the extension does not match its manifest "
                            "or the installation layout");
            ov_paths.push_back(canonical_path(dependency));
        }
    }
    if (ov_entry) {
        ov_paths.push_back(path);
    }

    for (const auto& ov_path : ov_paths) {
        const auto found = m_ov_stems.find(library_stem(ov_path));
        OPENVINO_ASSERT(found == m_ov_stems.end() || found->second == ov_path,
                        "OpenVINO extension '",
                        ov_path.string(),
                        "' is a second copy of '",
                        found == m_ov_stems.end() ? "" : found->second.string(),
                        "' that is already registered. Load only one copy: the one the GenAI extension links against.");
    }

    for (const auto& ov_path : ov_paths) {
        if (m_paths.count(ov_path)) {
            continue;  // loaded explicitly before: one registration per file
        }
        utils::singleton_core().add_extension(ov_path);  // OpenVINO runs its own handshake and pins the library
        m_ov_extension_paths.push_back(ov_path);
        m_ov_stems[library_stem(ov_path)] = ov_path;
        m_paths.insert(ov_path);
    }

    if (loaded) {
        m_extensions.push_back(std::move(loaded));
    }
    m_paths.insert(path);
}

RouteMatch ExtensionRegistry::resolve(const std::string& requested_task, const std::filesystem::path& models_path) {
    const std::string config_task = read_pipeline_task(models_path);
    std::string task = requested_task;
    if (task.empty()) {
        OPENVINO_ASSERT(!config_task.empty(),
                        "GenericPipeline needs a task_type or '",
                        kPipelineConfigName,
                        "' in '",
                        models_path.string(),
                        "'");
        task = config_task;
    } else {
        OPENVINO_ASSERT(config_task.empty() || config_task == task,
                        "task_type '",
                        task,
                        "' does not match the task '",
                        config_task,
                        "' of '",
                        (models_path / kPipelineConfigName).string(),
                        "'");
    }

    std::vector<std::shared_ptr<LoadedExtension>> snapshot;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        snapshot = m_extensions;
    }
    for (const auto& extension : snapshot) {
        if (std::find(extension->tasks.begin(), extension->tasks.end(), task) != extension->tasks.end()) {
            return {extension, task};  // tasks are unique across extensions (checked in add_library)
        }
    }
    OPENVINO_THROW("no registered extension declares task '",
                   task,
                   "'. Call ov::genai::dev::add_extension(...) first.");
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

std::vector<std::string> ExtensionRegistry::declared_model_types() {
    std::set<std::string> types;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto& extension : m_extensions) {
            types.insert(extension->model_types.begin(), extension->model_types.end());
        }
    }
    return {types.begin(), types.end()};
}

}  // namespace detail
}  // namespace genai
}  // namespace ov
