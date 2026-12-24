// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/utils/json_cfg_auto_padding.hpp"

#include "engine/core/logger.hpp"

#include "openvino/core/except.hpp"

#include <cstdio>
#include <fstream>
#include <map>
#include <string>

namespace ov::pipeline::utils {

namespace {

/// Reads a scalar string member, "" when the member is missing or not a scalar.
std::string scalar_member(const ordered_json& node, const char* key) {
    if (!node.is_object()) {
        return {};
    }
    const auto it = node.find(key);
    if (it == node.end() || it->is_structured() || it->is_null()) {
        return {};
    }
    return scalar_to_param_string(key, *it);
}

void json_cfg_auto_padding_io_module(ordered_json& modules) {
    std::map<std::string, std::string> extracted_params;
    std::map<std::string, std::string> extracted_results;

    // When only one module is specified, the ParameterModule and ResultModule will be automatically inferred and added.
    std::string auto_padding_param_name = "pipeline_params";
    std::string auto_padding_result_name = "pipeline_results";

    // only one node recursive
    std::string test_module_name;
    for (auto it = modules.begin(); it != modules.end(); ++it) {
        if (it.key() == "name") {
            // skip the 'name' key of a sub_modules entry
            continue;
        }
        // Only a real module names the ResultModule sources: assigning test_module_name before the 'name' guard (the
        // previous order) made a padded sub-pipeline wire its results to a module called "name".
        test_module_name = it.key();

        // get inputs
        auto inputs_it = it.value().find("inputs");
        if (inputs_it != it.value().end() && inputs_it->is_array()) {
            ordered_json& inputs = *inputs_it;
            for (std::size_t index = 0; index < inputs.size(); ++index) {
                ordered_json& input = inputs[index];
                const std::string input_name = scalar_member(input, "name");
                const std::string source = scalar_member(input, "source");
                if (source.empty()) {
                    extracted_params[input_name] = scalar_member(input, "type");
                    input["source"] = auto_padding_param_name + "." + input_name;
                } else if (source.find(auto_padding_param_name + ".") == 0) {
                    extracted_params[source.substr(auto_padding_param_name.size() + 1)] = scalar_member(input, "type");
                } else {
                    const std::string message = "Error: Input[" + input_name + "] source format error in module '" +
                                                test_module_name + "': " + source + ". Expected format: '" +
                                                auto_padding_param_name + ".<param_name>'";
                    PIPELINE_WARN(message);
                    return;
                }
            }
        }

        // get outputs
        auto outputs_it = it.value().find("outputs");
        if (outputs_it != it.value().end() && outputs_it->is_array()) {
            for (const auto& output : *outputs_it) {
                extracted_results[scalar_member(output, "name")] = scalar_member(output, "type");
            }
        }
    }

    // pipeline_params
    ordered_json params_node = ordered_json::object();
    params_node["type"] = "ParameterModule";
    ordered_json outputs_seq = ordered_json::array();
    for (const auto& param : extracted_params) {
        ordered_json item = ordered_json::object();
        item["name"] = param.first;
        item["type"] = param.second;
        outputs_seq.push_back(std::move(item));
    }
    if (!outputs_seq.empty()) {
        params_node["outputs"] = std::move(outputs_seq);
    }
    modules[auto_padding_param_name] = std::move(params_node);

    // pipeline_results
    ordered_json results_node = ordered_json::object();
    results_node["type"] = "ResultModule";
    ordered_json inputs_seq = ordered_json::array();
    for (const auto& result : extracted_results) {
        ordered_json item = ordered_json::object();
        item["name"] = result.first;
        item["type"] = result.second;
        item["source"] = test_module_name + "." + result.first;
        inputs_seq.push_back(std::move(item));
    }
    if (!inputs_seq.empty()) {
        results_node["inputs"] = std::move(inputs_seq);
    }
    modules[auto_padding_result_name] = std::move(results_node);
}

}  // namespace

void json_cfg_auto_padding(ordered_json& config_node) {
    if (!config_node.is_object()) {
        return;
    }

    auto modules_it = config_node.find("pipeline_modules");
    if (modules_it == config_node.end() || !modules_it->is_object()) {
        return;
    }

    if (modules_it->size() == 1) {
        // only one module, auto padding ParameterModule and ResultModule
        json_cfg_auto_padding_io_module(*modules_it);
    }

    auto sub_modules_it = config_node.find("sub_modules");
    if (sub_modules_it != config_node.end() && sub_modules_it->is_array()) {
        for (auto& sub_module_entry : *sub_modules_it) {
            if (!sub_module_entry.is_object()) {
                continue;
            }
            OPENVINO_ASSERT(sub_module_entry.contains("name"), "Each sub_module entry must have a 'name' key.");
            if (sub_module_entry.size() == 2) {
                // only one module except for "name", auto padding ParameterModule and ResultModule
                json_cfg_auto_padding_io_module(sub_module_entry);
            }
        }
    }
}

}  // namespace ov::pipeline::utils
