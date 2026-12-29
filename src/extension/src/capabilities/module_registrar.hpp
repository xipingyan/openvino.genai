// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// ModuleRegistrar: what a family's `register_<name>()` receives. It fills one ModuleFactory (and the CapabilityRegistry
// behind it) for one pipeline runner, so nothing here is process wide.
//
//   core:    declare_capability(common_spec)                 -> a YAML module type whose models are plugged in
//   family:  add_specialization<Strategy>(capability_type)   -> serves Strategy::kModelType of that capability
//            add_module<Module>(type_name)                   -> a module type that only this family uses
//
// A capability strategy `S` derives from CapabilityStrategy and provides
//   static constexpr const char* kModelType;                  // canonical model_type, the row name
//   explicit S(ModuleHost&);
//   static void extend_spec(ModuleSpec&);                     // optional: ports/params only this model implements
//   static bool serves(const std::string& model_type);        // optional: family / substring predicate

#pragma once

#include <memory>
#include <string>
#include <type_traits>

#include "capabilities/capability_registry.hpp"
#include "pipeline/engine/registry/module_factory.hpp"

namespace ov {
namespace pipeline {

namespace registrar_detail {

template <class T, class = void>
struct has_extend_spec : std::false_type {};
template <class T>
struct has_extend_spec<T, std::void_t<decltype(T::extend_spec(std::declval<ModuleSpec&>()))>> : std::true_type {};

template <class T, class = void>
struct has_serves : std::false_type {};
template <class T>
struct has_serves<
    T,
    std::enable_if_t<std::is_convertible_v<decltype(T::serves(std::declval<const std::string&>())), bool>>>
    : std::true_type {};

}  // namespace registrar_detail

class ModuleRegistrar {
public:
    explicit ModuleRegistrar(ModuleFactory& factory);

    /// Core only. Registers `common.module_type_string()` in the factory; it creates the module of the strategy
    /// registered for the descriptor's `model_type`.
    void declare_capability(ModuleSpec common);

    template <class S>
    void add_specialization(const std::string& capability_type) {
        static_assert(std::is_base_of_v<CapabilityStrategy, S>, "a specialization must derive from CapabilityStrategy");
        static_assert(std::is_convertible_v<decltype(S::kModelType), const char*>,
                      "a specialization needs `static constexpr const char* kModelType`");
        CapabilityRegistry::Specialization row;
        row.model_type = S::kModelType;
        row.create = [](ModuleHost& host) -> std::unique_ptr<CapabilityStrategy> {
            return std::make_unique<S>(host);
        };
        if constexpr (registrar_detail::has_serves<S>::value) {
            row.serves = [](const std::string& model_type) -> bool {
                return S::serves(model_type);
            };
        }
        if constexpr (registrar_detail::has_extend_spec<S>::value) {
            row.extend_spec = [](ModuleSpec& spec) {
                S::extend_spec(spec);
            };
        }
        m_capabilities->add_specialization(capability_type, std::move(row));
    }

    /// `Module` provides `static create(desc, pipeline_desc, ctx, core)`. The type name must be unique in the factory.
    template <class Module>
    void add_module(const std::string& type_name) {
        register_module<Module>(m_factory, type_name);
    }

private:
    ModuleFactory& m_factory;
    std::shared_ptr<CapabilityRegistry> m_capabilities;
};

}  // namespace pipeline
}  // namespace ov
