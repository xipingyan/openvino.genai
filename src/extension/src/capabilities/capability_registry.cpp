// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/capability_registry.hpp"

#include <algorithm>
#include <sstream>

#include "engine/core/logger.hpp"
#include "openvino/core/except.hpp"

namespace ov {
namespace pipeline {

namespace {

// ModuleSpec::add_* only appends, so a re-declared name would otherwise be accepted silently.
void assert_no_duplicate_names(const ModuleSpec& spec, const std::string& where) {
    const auto check = [&](std::vector<std::string> names, const char* kind) {
        std::sort(names.begin(), names.end());
        const auto dup = std::adjacent_find(names.begin(), names.end());
        OPENVINO_ASSERT(dup == names.end(),
                        "CapabilityRegistry[",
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

}  // namespace

const CapabilityRegistry::Row* CapabilityRegistry::Capability::find(const std::string& model_type) const {
    for (const Row& row : rows) {
        const auto& s = row.specialization;
        if (s.serves != nullptr ? s.serves(model_type) : model_type == s.model_type) {
            return &row;
        }
    }
    return nullptr;
}

void CapabilityRegistry::declare(ModuleSpec common) {
    const std::string type = common.module_type_string();
    OPENVINO_ASSERT(m_capabilities.find(type) == m_capabilities.end(),
                    "CapabilityRegistry: capability '",
                    type,
                    "' is declared twice");
    assert_no_duplicate_names(common, "common spec");
    m_capabilities.emplace(type, Capability(std::move(common)));
}

const CapabilityRegistry::Capability& CapabilityRegistry::capability(const std::string& capability_type) const {
    const auto it = m_capabilities.find(capability_type);
    OPENVINO_ASSERT(it != m_capabilities.end(),
                    "CapabilityRegistry: capability '",
                    capability_type,
                    "' is not declared");
    return it->second;
}

bool CapabilityRegistry::declared(const std::string& capability_type) const {
    return m_capabilities.find(capability_type) != m_capabilities.end();
}

void CapabilityRegistry::add_specialization(const std::string& capability_type, Specialization row) {
    const auto it = m_capabilities.find(capability_type);
    OPENVINO_ASSERT(it != m_capabilities.end(),
                    "CapabilityRegistry: cannot specialize undeclared capability '",
                    capability_type,
                    "'");
    Capability& cap = it->second;
    OPENVINO_ASSERT(!row.model_type.empty() && row.create != nullptr,
                    "CapabilityRegistry[",
                    capability_type,
                    "]: a specialization needs a model_type and a strategy factory");
    for (const Row& existing : cap.rows) {
        OPENVINO_ASSERT(existing.specialization.model_type != row.model_type,
                        "CapabilityRegistry[",
                        capability_type,
                        "]: model_type '",
                        row.model_type,
                        "' is registered twice");
    }
    // An earlier, broader row would make this one unreachable.
    const Row* shadow = cap.find(row.model_type);
    OPENVINO_ASSERT(shadow == nullptr,
                    "CapabilityRegistry[",
                    capability_type,
                    "]: model_type '",
                    row.model_type,
                    "' is already served by row '",
                    shadow == nullptr ? "" : shadow->specialization.model_type,
                    "'");

    ModuleSpec composed = cap.common;
    if (row.extend_spec != nullptr) {
        row.extend_spec(composed);
    }
    assert_no_duplicate_names(composed, "model_type '" + row.model_type + "'");
    cap.rows.push_back(Row{std::move(row), std::move(composed)});

    const Row& added = cap.rows.back();
    OPENVINO_ASSERT(cap.find(added.specialization.model_type) == &added,
                    "CapabilityRegistry[",
                    capability_type,
                    "]: the row's serves() must accept its own model_type '",
                    added.specialization.model_type,
                    "'");
}

const ModuleSpec& CapabilityRegistry::spec(const std::string& capability_type, const std::string& model_type) const {
    const Capability& cap = capability(capability_type);
    const Row* row = cap.find(model_type);
    return row == nullptr ? cap.common : row->spec;
}

std::string CapabilityRegistry::supported_model_types(const std::string& capability_type) const {
    std::string out;
    for (const Row& row : capability(capability_type).rows) {
        out += out.empty() ? "" : ", ";
        out += row.specialization.model_type;
    }
    return out;
}

std::string CapabilityRegistry::help_text(const std::string& capability_type) const {
    const Capability& cap = capability(capability_type);
    std::ostringstream os;
    os << cap.common.to_yaml_template_string();
    for (const Row& row : cap.rows) {
        if (row.specialization.extend_spec == nullptr) {
            continue;
        }
        os << "\n  # --- complete module for model_type: " << row.specialization.model_type << " ---";
        os << row.spec.to_yaml_template_string();
    }
    return os.str();
}

IBaseModule::PTR CapabilityRegistry::create_module(const std::string& capability_type,
                                                   const IBaseModuleDesc::CONST_PTR& desc,
                                                   const PipelineDesc::CONST_PTR& pipeline_desc,
                                                   PipelineRuntimeContext::PTR runtime_ctx,
                                                   std::shared_ptr<ov::Core> core) const {
    const Capability& cap = capability(capability_type);
    const Row* row = cap.find(desc->model_type);
    if (row == nullptr) {
        const std::string supported = supported_model_types(capability_type);
        OPENVINO_THROW(capability_type,
                       "[",
                       desc->name,
                       "]: no specialization for model_type '",
                       desc->model_type,
                       "'. Supported: ",
                       supported.empty() ? "(none registered for this task)" : supported);
    }
    PIPELINE_DEBUG("%s: model_type '%s' -> '%s' specialization",
                   capability_type.c_str(),
                   desc->model_type.c_str(),
                   row->specialization.model_type.c_str());
    // A foreign port/param is rejected before any module object exists.
    check_module_spec(*desc, row->spec, /*allow_undeclared_ports=*/false);
    return std::make_shared<CapabilityModule>(desc,
                                              pipeline_desc,
                                              std::move(runtime_ctx),
                                              std::move(core),
                                              row->specialization.create);
}

}  // namespace pipeline
}  // namespace ov
