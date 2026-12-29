// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"

#include <mutex>
#include <string>

namespace ov {
namespace pipeline {

class ModuleExecutionContext {
public:
    ModuleExecutionContext(const ov::AnyMap& request_inputs, ov::AnyMap& pipeline_outputs, std::mutex& output_mutex)
        : m_request_inputs(request_inputs), m_pipeline_outputs(pipeline_outputs), m_output_mutex(output_mutex) {}

    bool has_request_input(const std::string& name) const {
        return m_request_inputs.find(name) != m_request_inputs.end();
    }

    const ov::Any& get_request_input(const std::string& name) const {
        auto it = m_request_inputs.find(name);
        OPENVINO_ASSERT(it != m_request_inputs.end(), "Request input not found: ", name);
        return it->second;
    }

    void set_pipeline_output(const std::string& name, const ov::Any& value) {
        std::lock_guard<std::mutex> lock(m_output_mutex);
        m_pipeline_outputs.insert_or_assign(name, value);
    }

    void set_pipeline_output(const std::string& name, ov::Any&& value) {
        std::lock_guard<std::mutex> lock(m_output_mutex);
        m_pipeline_outputs.insert_or_assign(name, std::move(value));
    }

private:
    const ov::AnyMap& m_request_inputs;
    ov::AnyMap& m_pipeline_outputs;
    std::mutex& m_output_mutex;
};

}  // namespace pipeline
}  // namespace ov
