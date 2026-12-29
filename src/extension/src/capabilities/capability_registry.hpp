// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// CapabilityRegistry: for every capability (YAML module type) the common spec and an ordered list of specializations,
// one per `model_type`. Core declares the capability; families add their specializations at registration time, so a
// capability never includes a model. The registry is built per pipeline runner and read-only afterwards.
//
// A specialization row matches `model_type == name`, or `serves(model_type)` when it declares one; the first matching
// row wins, so a narrow row must precede a broad one. A row's spec is the common spec plus its `extend_spec()`, and the
// descriptor is validated against that spec before any module object exists.

#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "capabilities/capability_module.hpp"
#include "engine/schema/module_spec.hpp"

namespace ov {
namespace pipeline {

class CapabilityRegistry {
public:
    struct Specialization {
        std::string model_type;
        bool (*serves)(const std::string&) = nullptr;  // nullptr: exact match on `model_type`
        void (*extend_spec)(ModuleSpec&) = nullptr;    // nullptr: the row adds no port/param of its own
        CapabilityModule::StrategyFactory create;
    };

    /// `common.module_type_string()` becomes the capability's type name. Throws on a duplicate.
    void declare(ModuleSpec common);

    /// Throws when the capability is undeclared, when a row with this `model_type` exists, when the extension
    /// re-declares a common port/param, or when an earlier row already serves `model_type`.
    void add_specialization(const std::string& capability_type, Specialization row);

    bool declared(const std::string& capability_type) const;

    /// Spec of the row serving `model_type`; the common spec when no row does.
    const ModuleSpec& spec(const std::string& capability_type, const std::string& model_type = {}) const;

    /// Row names in registration order, comma separated.
    std::string supported_model_types(const std::string& capability_type) const;

    /// YAML template of the common spec followed by one complete template per row that extends it.
    std::string help_text(const std::string& capability_type) const;

    /// Picks the row for `desc->model_type`, validates `desc` against its spec, then builds the module.
    IBaseModule::PTR create_module(const std::string& capability_type,
                                   const IBaseModuleDesc::CONST_PTR& desc,
                                   const PipelineDesc::CONST_PTR& pipeline_desc,
                                   PipelineRuntimeContext::PTR runtime_ctx,
                                   std::shared_ptr<ov::Core> core) const;

private:
    struct Row {
        Specialization specialization;
        ModuleSpec spec;
    };
    struct Capability {
        explicit Capability(ModuleSpec common_spec) : common(std::move(common_spec)) {}
        ModuleSpec common;
        std::vector<Row> rows;
        const Row* find(const std::string& model_type) const;
    };

    const Capability& capability(const std::string& capability_type) const;

    std::map<std::string, Capability> m_capabilities;
};

}  // namespace pipeline
}  // namespace ov
