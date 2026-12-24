// Copyright (C) 2026 Intel Corporation
//
// ModuleFactory — thread-safe factory with self-registration.
// Supports both a process-wide default instance and isolated per-environment instances.
// Modules are identified by a plain string name; there is no separate enum registry.

#pragma once

#include "pipeline/engine/core/pipeline_runtime_context.hpp"

#include "openvino/core/except.hpp"
#include "openvino/runtime/core.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {

class IBaseModule;
class IBaseModuleDesc;
class PipelineDesc;

class ModuleFactory {
public:
    ModuleFactory() = default;

    // Copy-construct: clone the creator map from `other` under its lock.
    // The new instance gets its own independent mutex.
    ModuleFactory(const ModuleFactory& other) {
        std::lock_guard<std::mutex> lock(other.m_mutex);
        m_creators = other.m_creators;
    }

    using Creator = std::function<std::shared_ptr<IBaseModule>(const std::shared_ptr<const IBaseModuleDesc>&,
                                                               const std::shared_ptr<const PipelineDesc>&,
                                                               PipelineRuntimeContext::PTR,
                                                               std::shared_ptr<ov::Core>)>;

    void register_creator(const std::string& name, Creator creator) {
        OPENVINO_ASSERT(!name.empty(), "ModuleFactory::register_creator: module type name must not be empty");
        OPENVINO_ASSERT(creator, "ModuleFactory::register_creator: creator for '", name, "' must not be empty");
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_creators.find(name) != m_creators.end()) {
            OPENVINO_THROW("Duplicate module registration for type: ", name);
        }
        m_creators.emplace(name, std::move(creator));
    }

    // Look up `name` and, if found, invoke its creator — a single locked lookup so
    // callers get an unambiguous nullptr meaning "no creator registered for this name".
    // A registered creator returning nullptr is a contract violation and throws rather
    // than being conflated with "unregistered".
    std::shared_ptr<IBaseModule> create(const std::string& name,
                                        const std::shared_ptr<const IBaseModuleDesc>& module_desc,
                                        const std::shared_ptr<const PipelineDesc>& pipeline_desc,
                                        PipelineRuntimeContext::PTR runtime_ctx,
                                        std::shared_ptr<ov::Core> core) const {
        Creator creator;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            auto it = m_creators.find(name);
            if (it == m_creators.end()) {
                return nullptr;
            }
            creator = it->second;
        }
        auto module = creator(module_desc, pipeline_desc, runtime_ctx, std::move(core));
        OPENVINO_ASSERT(module, "ModuleFactory: creator registered for '", name, "' returned nullptr");
        return module;
    }

    // Query: check if a type name is registered
    bool has_creator(const std::string& name) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_creators.find(name) != m_creators.end();
    }

    // Query: list all registered module type names
    std::vector<std::string> list_registered_names() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        std::vector<std::string> names;
        names.reserve(m_creators.size());
        for (const auto& pair : m_creators) {
            names.push_back(pair.first);
        }
        return names;
    }

    // Replace an existing creator or add a new one (no duplicate-registration check).
    // Used by register_python_module() for overwrite-friendly Python module (re-)registration,
    // and by tests that need to swap in a mock creator.
    void register_or_replace_creator(const std::string& name, Creator creator) {
        OPENVINO_ASSERT(!name.empty(),
                        "ModuleFactory::register_or_replace_creator: module type name must not be empty");
        OPENVINO_ASSERT(
            creator, "ModuleFactory::register_or_replace_creator: creator for '", name, "' must not be empty");
        std::lock_guard<std::mutex> lock(m_mutex);
        m_creators[name] = std::move(creator);
    }

    // For testing: clear all registrations
    void clear() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_creators.clear();
    }

    // Unregister a creator by name.
    void unregister_creator(const std::string& name) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_creators.erase(name);
    }

    // Merge creators from `other` into this factory.
    // Entries already present here are kept (local registration wins).
    // Entries present in `other` but absent here are added.
    // Two-step locking (snapshot other, then lock self) avoids lock-order deadlock.
    void merge_from(const ModuleFactory& other) {
        decltype(m_creators) other_creators;
        {
            std::lock_guard<std::mutex> lock(other.m_mutex);
            other_creators = other.m_creators;
        }
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto& pair : other_creators) {
            m_creators.emplace(pair.first, pair.second);
        }
    }

    // For testing: snapshot/restore creator map to isolate tests from each other.
    struct Snapshot {
        std::unordered_map<std::string, Creator> creators;
    };

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return {m_creators};
    }

    void restore(Snapshot s) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_creators = std::move(s.creators);
    }

private:
    mutable std::mutex m_mutex;
    std::unordered_map<std::string, Creator> m_creators;
};

/// Registers `ModuleClass` (which provides `static create(desc, pipeline_desc, ctx, core)`) under `name`.
template <class ModuleClass>
void register_module(ModuleFactory& factory, const std::string& name) {
    factory.register_creator(name,
                             [](const std::shared_ptr<const IBaseModuleDesc>& desc,
                                const std::shared_ptr<const PipelineDesc>& pipeline_desc,
                                PipelineRuntimeContext::PTR runtime_ctx,
                                std::shared_ptr<ov::Core> core) -> std::shared_ptr<IBaseModule> {
                                 return ModuleClass::create(desc, pipeline_desc, runtime_ctx, std::move(core));
                             });
}

}  // namespace pipeline
}  // namespace ov
