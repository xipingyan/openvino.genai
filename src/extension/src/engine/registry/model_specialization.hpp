// Copyright (C) 2026 Intel Corporation
//
// ModelSpecializations<Base> — one explicit, ordered table that drives both object creation and spec composition
// for a multi-model module (base class + `models/<model>.{hpp,cpp}` specializations).
//
// Private header (not installed, not public API): used by built-in modules only.
//
// A module declares one table; the same row selects the class to instantiate and the spec that class is validated
// against, so the two cannot drift apart:
//
//   using Specs = ModelSpecializations<MyModule>;
//   const Specs& specs() {
//       static const Specs s(build_common_spec(),
//                            {Specs::entry<MyModule_Family>(), Specs::entry<MyModule_A>()},
//                            Specs::UnknownPolicy::FALLBACK_TO_BASE,
//                            Specs::creator<MyModule>());
//       return s;
//   }
//
// Every specialization S declares `static constexpr const char* kModelType`, the canonical model_type it serves; it
// is the row name. Model literals thus live only in the specialization's models/ header (scripts/check_literals.py
// `family` gate), never in the module's table. Rows match in one of two ways:
//   - default: `model_type == S::kModelType` (exact).
//   - S also declares `static bool serves(const std::string& model_type)` (a family / substring predicate).
// Optionally, `static void extend_spec(ModuleSpec& spec)` adds the ports/params only this model implements on top
// of the common spec; it is detected automatically. Without it the row's spec is the common spec. A model whose spec
// differs from the common one beyond additions declares `static ModuleSpec make_spec()` instead: the row's spec is
// exactly that (same module type as the common spec); a row declares at most one of the two.
// `entry<S>(creator)` keeps S's name/predicate/spec but builds the module with a custom creator, for a row that picks
// a concrete class from more than the key (e.g. by device).
//
// The table also owns the dispatch key (KeyFn): the module's own `model_type` (module_model_type, default), the
// pipeline-level `model_type` (pipeline_model_type), or any function of the descriptors (e.g. a `mode` param). create()
// picks the row by that key and validates the module descriptor against THAT row's spec before constructing the
// module, so the object and the spec it is checked against always come from the same row; modules must not validate
// their params in the constructor again.
//
// Rows are tried in table order and the first match wins, so a more specific row must precede a broader one. A row's
// name must be a model_type that the row itself serves, and the table is checked at construction so that every
// row's own name dispatches to that row: a row shadowed by an earlier, broader row (or one that inherited a broader
// serves() from its parent class) fails at construction instead of silently never being selected. Declare the table
// in a function-local static and touch it from a test (tests/cpp/unit/modules/test_model_specialization_tables.cpp)
// so a broken table fails in CI rather than at the first use of the module.

#pragma once

#include "engine/core/logger.hpp"
#include "engine/core/module_base.hpp"
#include "engine/schema/module_spec.hpp"

#include "openvino/core/except.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {

namespace model_specialization_detail {

template <class T, class = void>
struct has_serves : std::false_type {};
template <class T>
struct has_serves<
    T,
    std::enable_if_t<std::is_convertible_v<decltype(T::serves(std::declval<const std::string&>())), bool>>>
    : std::true_type {};

template <class T, class = void>
struct has_extend_spec : std::false_type {};
template <class T>
struct has_extend_spec<T, std::void_t<decltype(T::extend_spec(std::declval<ModuleSpec&>()))>> : std::true_type {};

template <class T, class = void>
struct has_make_spec : std::false_type {};
template <class T>
struct has_make_spec<T, std::enable_if_t<std::is_convertible_v<decltype(T::make_spec()), ModuleSpec>>>
    : std::true_type {};

template <class T, class = void>
struct has_model_type_name : std::false_type {};
template <class T>
struct has_model_type_name<T, std::enable_if_t<std::is_convertible_v<decltype(T::kModelType), const char*>>>
    : std::true_type {};

// Throws if `spec` declares the same input, output or param name twice. ModuleSpec::add_* only appends, so a
// specialization re-declaring a common port/param would otherwise be silently accepted.
inline void assert_no_duplicate_names(const ModuleSpec& spec, const std::string& where) {
    const auto check = [&](std::vector<std::string> names, const char* kind) {
        std::sort(names.begin(), names.end());
        const auto dup = std::adjacent_find(names.begin(), names.end());
        OPENVINO_ASSERT(dup == names.end(),
                        "ModelSpecializations[",
                        spec.module_type_string(),
                        "]: duplicate ",
                        kind,
                        " '",
                        *dup,
                        "' in ",
                        where);
    };
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<std::string> params;
    for (const auto& p : spec.inputs()) {
        inputs.push_back(p.name);
    }
    for (const auto& p : spec.outputs()) {
        outputs.push_back(p.name);
    }
    for (const auto& p : spec.params()) {
        params.push_back(p.name);
    }
    check(std::move(inputs), "input");
    check(std::move(outputs), "output");
    check(std::move(params), "param");
}

}  // namespace model_specialization_detail

template <class Base>
class ModelSpecializations {
public:
    // What create() does for a model_type that no row serves.
    enum class UnknownPolicy {
        FALLBACK_TO_BASE,  // instantiate the base class (it has a meaningful generic behavior)
        THROW              // the base is abstract / has no generic behavior
    };

    // Which value selects the row: reads the descriptors of the module being created.
    using KeyFn = std::string (*)(const IBaseModuleDesc&, const PipelineDesc::CONST_PTR&);

    // The module descriptor's own `model_type` (default).
    static std::string module_model_type(const IBaseModuleDesc& desc, const PipelineDesc::CONST_PTR&) {
        return desc.model_type;
    }

    // The pipeline-level `model_type` (global_context); empty for a null pipeline_desc (micro-model unit tests), which
    // selects no row, i.e. the unknown-model_type path.
    static std::string pipeline_model_type(const IBaseModuleDesc&, const PipelineDesc::CONST_PTR& pipeline_desc) {
        return pipeline_desc ? pipeline_desc->model_type : std::string();
    }

    using CreateFn = std::shared_ptr<Base> (*)(const IBaseModuleDesc::CONST_PTR&,
                                               const PipelineDesc::CONST_PTR&,
                                               PipelineRuntimeContext::PTR,
                                               std::shared_ptr<ov::Core>);

    struct Entry {
        const char* name = nullptr;                    // S::kModelType: help text and exact-match key
        bool (*serves)(const std::string&) = nullptr;  // nullptr: match `model_type == name`
        CreateFn create = nullptr;                     // instantiates the specialization
        void (*extend_spec)(ModuleSpec&) = nullptr;    // nullptr: the row adds no port/param of its own
        ModuleSpec (*make_spec)() = nullptr;           // nullptr: the row's spec is common (+ extend_spec)
    };

    // `std::make_shared<S>(...)` as a CreateFn. S needs a public constructor with the module-factory signature.
    template <class S>
    static CreateFn creator() {
        static_assert(std::is_base_of_v<Base, S>, "ModelSpecializations: the creator's class must derive from Base");
        return [](const IBaseModuleDesc::CONST_PTR& desc,
                  const PipelineDesc::CONST_PTR& pipeline_desc,
                  PipelineRuntimeContext::PTR runtime_ctx,
                  std::shared_ptr<ov::Core> core) -> std::shared_ptr<Base> {
            return std::make_shared<S>(desc, pipeline_desc, runtime_ctx, std::move(core));
        };
    }

    // Row for specialization S. The row name is `S::kModelType`; the row matches `model_type == kModelType`, or
    // `S::serves(model_type)` when S declares one (checked at construction to accept its own kModelType).
    template <class S>
    static Entry entry() {
        static_assert(std::is_base_of_v<Base, S>, "ModelSpecializations: the specialization must derive from Base");
        static_assert(model_specialization_detail::has_model_type_name<S>::value,
                      "ModelSpecializations: entry<S>() needs `static constexpr const char* kModelType` on S (the "
                      "canonical model_type it serves)");
        // Detection finds an inherited static as well. If Base itself declared one, every row would "have" it and
        // pick up the wrong one, so Base must not declare any of them.
        static_assert(!model_specialization_detail::has_extend_spec<Base>::value,
                      "ModelSpecializations: Base must not declare extend_spec(); it belongs to the specializations");
        static_assert(!model_specialization_detail::has_serves<Base>::value,
                      "ModelSpecializations: Base must not declare serves(); it belongs to the specializations");
        static_assert(!model_specialization_detail::has_make_spec<Base>::value,
                      "ModelSpecializations: Base must not declare make_spec(); it belongs to the specializations");
        static_assert(!(model_specialization_detail::has_make_spec<S>::value &&
                        model_specialization_detail::has_extend_spec<S>::value),
                      "ModelSpecializations: S declares both make_spec() (replaces the common spec) and "
                      "extend_spec() (adds to it); pick one");
        Entry e;
        e.name = S::kModelType;
        e.create = creator<S>();
        if constexpr (model_specialization_detail::has_serves<S>::value) {
            e.serves = [](const std::string& model_type) -> bool { return S::serves(model_type); };
        }
        if constexpr (model_specialization_detail::has_extend_spec<S>::value) {
            e.extend_spec = [](ModuleSpec& spec) { S::extend_spec(spec); };
        }
        if constexpr (model_specialization_detail::has_make_spec<S>::value) {
            e.make_spec = []() -> ModuleSpec { return S::make_spec(); };
        }
        return e;
    }

    // Same row as entry<S>() but the module is built by `create` (e.g. a creator that picks a concrete class by
    // device). The row's spec is S's, and create() validates the descriptor against it before calling `create`, so
    // EVERY class the creator can return must have the same spec semantics as S (same ports/params, no more, no
    // fewer). The type system cannot check this: CreateFn returns any shared_ptr<Base>. If a returned class needs
    // a different spec (e.g. it does not implement what S::extend_spec() declares), give it its own row instead.
    template <class S>
    static Entry entry(CreateFn create) {
        Entry e = entry<S>();
        e.create = create;
        return e;
    }

    // Composes every row's spec (common + extend_spec) once, asserting that no port/param name is declared twice
    // and that row names are unique. `base_create` is required for FALLBACK_TO_BASE.
    ModelSpecializations(ModuleSpec common,
                         std::vector<Entry> ordered,
                         UnknownPolicy policy,
                         CreateFn base_create = nullptr,
                         KeyFn key = &module_model_type)
        : m_common(std::move(common)),
          m_entries(std::move(ordered)),
          m_policy(policy),
          m_base_create(base_create),
          m_key(key) {
        const std::string& module_type = m_common.module_type_string();
        OPENVINO_ASSERT(policy != UnknownPolicy::FALLBACK_TO_BASE || base_create != nullptr,
                        "ModelSpecializations[",
                        module_type,
                        "]: FALLBACK_TO_BASE needs a base creator");
        OPENVINO_ASSERT(m_key != nullptr, "ModelSpecializations[", module_type, "]: needs a key function");
        model_specialization_detail::assert_no_duplicate_names(m_common, "common spec");

        m_extended.reserve(m_entries.size());
        for (size_t i = 0; i < m_entries.size(); ++i) {
            const Entry& e = m_entries[i];
            OPENVINO_ASSERT(e.name != nullptr && *e.name != '\0' && e.create != nullptr,
                            "ModelSpecializations[",
                            module_type,
                            "]: row ",
                            i,
                            " needs a name and a creator");
            for (size_t j = 0; j < i; ++j) {
                OPENVINO_ASSERT(std::string(m_entries[j].name) != e.name,
                                "ModelSpecializations[",
                                module_type,
                                "]: duplicate row '",
                                e.name,
                                "'");
            }
            if (e.extend_spec == nullptr && e.make_spec == nullptr) {
                m_extended.emplace_back(std::nullopt);
                continue;
            }
            ModuleSpec composed = e.make_spec != nullptr ? e.make_spec() : m_common;
            OPENVINO_ASSERT(composed.module_type_string() == module_type,
                            "ModelSpecializations[",
                            module_type,
                            "]: make_spec() of row '",
                            e.name,
                            "' declares module type '",
                            composed.module_type_string(),
                            "'");
            if (e.extend_spec != nullptr) {
                e.extend_spec(composed);
            }
            model_specialization_detail::assert_no_duplicate_names(composed,
                                                                   std::string("model_type '") + e.name + "'");
            m_extended.emplace_back(std::move(composed));
        }

        // Every row must be reachable through its own name: catches a narrow row placed after a broader one, a
        // serves() that rejects the row's own name, and a serves() inherited from a sibling specialization.
        for (const Entry& e : m_entries) {
            const Entry* hit = find(e.name);
            OPENVINO_ASSERT(hit == &e,
                            "ModelSpecializations[",
                            module_type,
                            "]: row '",
                            e.name,
                            "' is unreachable: model_type '",
                            e.name,
                            "' dispatches to ",
                            hit != nullptr ? std::string("row '") + hit->name + "'" : std::string("no row"),
                            ". Put a more specific row before a broader one, and make the row's serves() accept "
                            "its own kModelType.");
        }
    }

    ModelSpecializations(const ModelSpecializations&) = delete;
    ModelSpecializations& operator=(const ModelSpecializations&) = delete;

    // Name (the specialization's kModelType) of the first row in table order that serves `model_type`, or nullptr.
    // Row metadata only: instantiation goes through create(), which validates the descriptor first.
    const char* row_name(const std::string& model_type) const {
        const Entry* e = find(model_type);
        return e == nullptr ? nullptr : e->name;
    }

    // Spec of the row serving `model_type`; the common spec for a row without extras and for an unknown
    // `model_type` (a spec lookup never throws, whatever the UnknownPolicy). Read-only after construction.
    const ModuleSpec& spec(const std::string& model_type = {}) const {
        const Entry* e = find(model_type);
        return e == nullptr ? m_common : row_spec(*e);
    }

    // Picks the row by the table's key function, validates `desc` against that row's spec (the common spec for the
    // generic fallback), then constructs the module. A foreign port/param is thus rejected before any module
    // object exists, and the validated spec is by construction the one of the row that creates the object.
    std::shared_ptr<Base> create(const IBaseModuleDesc::CONST_PTR& desc,
                                 const PipelineDesc::CONST_PTR& pipeline_desc,
                                 PipelineRuntimeContext::PTR runtime_ctx,
                                 std::shared_ptr<ov::Core> core) const {
        const std::string& module_type = m_common.module_type_string();
        const std::string model_type = m_key(*desc, pipeline_desc);
        if (const Entry* e = find(model_type)) {
            PIPELINE_DEBUG(
                "%s: model_type '%s' -> '%s' specialization", module_type.c_str(), model_type.c_str(), e->name);
            check_params_with_spec(*desc, row_spec(*e));
            return e->create(desc, pipeline_desc, runtime_ctx, std::move(core));
        }
        if (m_policy == UnknownPolicy::THROW) {
            OPENVINO_THROW(module_type, ": no specialization for '", model_type, "'. Supported: ", names());
        }
        PIPELINE_DEBUG("%s: model_type '%s' -> generic implementation", module_type.c_str(), model_type.c_str());
        check_params_with_spec(*desc, m_common);
        return m_base_create(desc, pipeline_desc, runtime_ctx, std::move(core));
    }

    // YAML template for print_static_config(): the common spec first, then one complete module template per row
    // that has extras (common + that model's additions), each under its own `model_type` comment. Every printed
    // block is a valid, self-contained module that can be copied on its own.
    std::string help_text() const {
        std::ostringstream os;
        os << m_common.to_yaml_template_string();
        for (size_t i = 0; i < m_entries.size(); ++i) {
            if (!m_extended[i].has_value()) {
                continue;
            }
            os << "\n  # --- complete module for model_type: " << m_entries[i].name << " ---";
            os << m_extended[i]->to_yaml_template_string();
        }
        return os.str();
    }

    // Row names in table order, comma separated.
    std::string names() const {
        std::string out;
        for (const Entry& e : m_entries) {
            out += out.empty() ? "" : ", ";
            out += e.name;
        }
        return out;
    }

private:
    // First row (in table order) that serves `model_type`, or nullptr. Private so that `Entry::create` cannot be
    // reached without the descriptor validation in create().
    const Entry* find(const std::string& model_type) const {
        for (const Entry& e : m_entries) {
            if (e.serves != nullptr ? e.serves(model_type) : model_type == e.name) {
                return &e;
            }
        }
        return nullptr;
    }

    const ModuleSpec& row_spec(const Entry& e) const {
        const auto& extended = m_extended[static_cast<size_t>(&e - m_entries.data())];
        return extended.has_value() ? *extended : m_common;
    }

    ModuleSpec m_common;
    std::vector<Entry> m_entries;
    std::vector<std::optional<ModuleSpec>> m_extended;  // parallel to m_entries; nullopt = no extras
    UnknownPolicy m_policy;
    CreateFn m_base_create;
    KeyFn m_key;
};

}  // namespace pipeline
}  // namespace ov
