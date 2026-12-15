// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "loop_module.hpp"

#include "engine/utils/type_conversion.hpp"

#include "engine/core/exceptions.hpp"
#include "engine/core/logger.hpp"
#include "engine/core/percentile_utils.hpp"
#include "engine/core/performance_logger.hpp"
#include "pipeline/engine/registry/module_factory.hpp"

#include <algorithm>
#include <chrono>
#include <sstream>

namespace ov {
namespace pipeline {

namespace {

constexpr const char* kSubModuleNameParam = "sub_module_name";
constexpr const char* kContinueOutputParam = "continue_output";
constexpr const char* kMaxIterationsParam = "max_iterations";
constexpr const char* kLoopCarriedParam = "loop_carried";
constexpr const char* kResetBetweenCallsParam = "reset_between_calls";

/// Reads an Int/Int64/bool inner output as a loop-continuation flag: non-zero/true keeps going.
bool any_is_truthy(const ov::Any& value, const std::string& module_name, const std::string& output_name) {
    if (value.empty()) {
        return false;
    }
    if (value.is<int>()) {
        return value.as<int>() != 0;
    }
    if (value.is<int64_t>()) {
        return value.as<int64_t>() != 0;
    }
    if (value.is<bool>()) {
        return value.as<bool>();
    }
    throw PipelineException("Module [" + module_name + ", type LoopModule] continue_output '" + output_name +
                            "' must carry an Int/Int64/bool value.");
}

/// Parses "out1:in1,out2:in2" into [(out1,in1), (out2,in2)] -- the loop_carried param.
std::vector<std::pair<std::string, std::string>> parse_loop_carried(const std::string& spec,
                                                                    const std::string& module_name) {
    std::vector<std::pair<std::string, std::string>> pairs;
    std::stringstream ss(spec);
    std::string entry;
    while (std::getline(ss, entry, ',')) {
        if (entry.empty()) {
            continue;
        }
        const size_t colon = entry.find(':');
        if (colon == std::string::npos || colon == 0 || colon == entry.size() - 1) {
            throw PipelineException("Module [" + module_name + ", type LoopModule] param 'loop_carried' entry '" +
                                    entry + "' must be 'inner_output:inner_input'.");
        }
        pairs.emplace_back(entry.substr(0, colon), entry.substr(colon + 1));
    }
    return pairs;
}

/// Every loop-carried destination is a request key for the inner pipeline, so it must be exposed
/// by a ParameterModule output. Otherwise ParameterModule silently ignores the key and feedback
/// is lost across iterations.
void validate_loop_carried_destinations(const std::vector<std::pair<std::string, std::string>>& loop_carried,
                                        const PipelineModulesDesc& body,
                                        const std::string& sub_module_name,
                                        const std::string& module_name) {
    for (const auto& [out_name, in_name] : loop_carried) {
        const bool declared = std::any_of(body.begin(), body.end(), [&](const auto& entry) {
            return entry.second->type_name == kParameterModuleTypeName && entry.second->has_output(in_name);
        });
        OPENVINO_ASSERT(declared,
                        "Module[" + module_name + ", type LoopModule]: loop_carried destination '" + in_name +
                            "' must be an output declared by a ParameterModule in loop body '" + sub_module_name +
                            "'.");
    }
}

}  // namespace

std::shared_ptr<IBaseModule> LoopModule::create(const IBaseModuleDesc::CONST_PTR& desc,
                                                const PipelineDesc::CONST_PTR& pipeline_desc,
                                                PipelineRuntimeContext::PTR runtime_ctx,
                                                std::shared_ptr<ov::Core> core) {
    return std::make_shared<LoopModule>(desc, pipeline_desc, runtime_ctx, std::move(core));
}

const ModuleSpec& LoopModule::get_spec() {
    static const ModuleSpec spec = []() {
        ModuleSpec s("LoopModule", "loop");
        s.add_param(kSubModuleNameParam,
                    "loop_body",
                    false,
                    "name of the 'sub_modules:' block holding the loop body; built and re-run as its own "
                    "ModulePipelineImpl instance (same mechanism as VAEDecoderTilingModule's tiling sub-pipeline)");
        s.add_param(kContinueOutputParam,
                    "",
                    true,
                    "[Optional] Int/Int64/bool output name on the inner sub-pipeline; 0 ends the loop after the "
                    "current iteration. Empty (default) means only max_iterations bounds the loop.");
        s.add_param(kMaxIterationsParam, "0", true, "[Optional] upper bound on iterations, 0 = unlimited");
        s.add_param(kLoopCarriedParam,
                    "",
                    true,
                    "[Optional] comma-separated 'inner_output:inner_input' pairs. After each iteration, "
                    "inner_output's value feeds inner_input for the NEXT iteration -- the explicit loop-carried "
                    "(phi-node) feedback edge.");
        s.add_param(kResetBetweenCallsParam,
                    "false",
                    true,
                    "[Optional] default false. Set true to rebuild the inner sub-pipeline with fresh module state "
                    "at the start of every run(); false preserves state ACROSS separate outer generate() calls.");
        return s;
    }();
    return spec;
}

void LoopModule::print_static_config() {
    // CONSOLE-ALLOWLIST: user-facing module help output
    printf("%s\n", get_spec().to_yaml_template_string().c_str());
}

LoopModule::LoopModule(const IBaseModuleDesc::CONST_PTR& desc,
                       const PipelineDesc::CONST_PTR& pipeline_desc,
                       PipelineRuntimeContext::PTR runtime_ctx,
                       std::shared_ptr<ov::Core> core)
    : IBaseModule(desc, pipeline_desc, runtime_ctx, std::move(core)) {
    // Undeclared ports are allowed: the port surface is the loop body's own boundary (inner
    // ParameterModule/ResultModule names), not a fixed spec.
    check_module_spec(*module_desc, get_spec(), /*allow_undeclared_ports=*/true);
}

LoopModule::~LoopModule() = default;

bool LoopModule::initialize() {
    m_sub_module_name = get_param(kSubModuleNameParam);
    m_continue_output = get_optional_param(kContinueOutputParam);

    const std::string max_iterations = get_optional_param(kMaxIterationsParam);
    if (!max_iterations.empty()) {
        m_max_iterations = utils::str_to_size_t(max_iterations, kMaxIterationsParam);
    }
    if (m_continue_output.empty() && m_max_iterations == 0) {
        throw PipelineException(module_desc->get_module_name_and_type() +
                                "needs 'continue_output' and/or a non-zero 'max_iterations'; otherwise the loop "
                                "would never terminate.");
    }

    m_loop_carried = parse_loop_carried(get_optional_param(kLoopCarriedParam), get_name());
    const PipelineModulesDesc& body = find_loop_body();
    validate_loop_carried_destinations(m_loop_carried, body, m_sub_module_name, get_name());
    m_reset_between_calls = utils::str_to_bool(get_optional_param(kResetBetweenCallsParam), false);

    // A reset-on-run body is built lazily in run(). Constructing it here would compile every
    // inner model once only to immediately discard it on the first run().
    if (!m_reset_between_calls) {
        build_sub_pipeline();
    }
    return true;
}

const PipelineModulesDesc& LoopModule::find_loop_body() const {
    const auto sub_pipeline = std::find_if(pipeline_desc->sub_pipeline_descs.begin(),
                                           pipeline_desc->sub_pipeline_descs.end(),
                                           [&](const auto& entry) { return entry.first == m_sub_module_name; });
    OPENVINO_ASSERT(sub_pipeline != pipeline_desc->sub_pipeline_descs.end(),
                    "Module[" + get_name() + ", type LoopModule]: sub_module_name '" + m_sub_module_name +
                        "' was not found.");
    return sub_pipeline->second;
}

void LoopModule::build_sub_pipeline() {
    m_sub_pipeline_impl = init_sub_pipeline(m_sub_module_name, pipeline_desc, module_desc, m_runtime_ctx->environment());
}

void LoopModule::reset_session() {
    // Nothing to reset if reset_between_calls=true and no run() has built a sub-pipeline yet --
    // the next run() will build a fresh one anyway.
    if (m_sub_pipeline_impl) {
        m_sub_pipeline_impl->reset_module_sessions();
    }
}

void LoopModule::run() {
    if (m_reset_between_calls || !m_sub_pipeline_impl) {
        // Fresh inner module state for every top-level generate() call: no module inside the loop
        // body (e.g. a StreamDecoder's KV cache) silently carries state across separate sessions --
        // the exact bug the old index-interval loop design had no lifecycle hook to prevent.
        //
        // Released BEFORE the replacement is built, not by the assignment inside
        // build_sub_pipeline(): that assignment destroys the old body only AFTER the new one is
        // fully constructed, so both bodies' compiled models would be resident at once and the peak
        // would be ~2x the body's weights (several GB for a video body). This is purely a peak-memory
        // ordering change -- the old body is destroyed inside this same run() either way, and the
        // previous run's published outputs never alias module-owned buffers (the engine detaches
        // them unless a module opts out via outputs_need_detach(), which it may only do for freshly
        // allocated host data).
        m_sub_pipeline_impl.reset();
        build_sub_pipeline();
    }

    ov::AnyMap iter_inputs;
    for (auto& [port_name, input_port] : inputs) {
        // ParameterModule requires every declared boundary input to have a map entry. Preserve
        // empty values too, so optional outer inputs reach the body as an explicit empty Any.
        iter_inputs[port_name] = input_port.data;
    }
    // Seed every loop_carried destination with an explicit (possibly empty) entry, so the inner
    // sub-pipeline's ParameterModule for it sees the key present even before the first iteration
    // has produced a real value to feed forward. An outer-supplied value (inserted above) wins.
    for (const auto& [out_name, in_name] : m_loop_carried) {
        if (iter_inputs.find(in_name) == iter_inputs.end()) {
            iter_inputs[in_name] = ov::Any{};
        }
    }

    m_last_tick_duration_ms.clear();

    std::size_t iteration = 0;
    for (;;) {
        const auto tick_start = std::chrono::steady_clock::now();
        m_sub_pipeline_impl->generate(iter_inputs);
        const double tick_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tick_start).count();
        m_last_tick_duration_ms.push_back(tick_ms);
        ++iteration;

        if (is_performance_dump_enabled()) {
            PIPELINE_PERF("loop '%s' tick=%zu duration_ms=%.1f", get_name().c_str(), iteration, tick_ms);
        }

        const ov::AnyMap inner_outputs = m_sub_pipeline_impl->get_outputs();

        for (const auto& [out_name, in_name] : m_loop_carried) {
            auto it = inner_outputs.find(out_name);
            OPENVINO_ASSERT(it != inner_outputs.end(),
                            "Module[" + get_name() + ", type LoopModule]: loop_carried source output '" + out_name +
                                "' was not produced by the loop body ('" + m_sub_module_name + "').");
            // assign_any() correctly clears the feedback slot when `it->second` is empty, instead
            // of a plain copy-assign retaining the previous iteration's value.
            assign_any(iter_inputs[in_name], it->second);
        }

        const bool budget_left = (m_max_iterations == 0) || (iteration < m_max_iterations);
        bool continue_flag = true;
        if (!m_continue_output.empty()) {
            auto it = inner_outputs.find(m_continue_output);
            OPENVINO_ASSERT(it != inner_outputs.end(),
                            "Module[" + get_name() + ", type LoopModule]: continue_output '" + m_continue_output +
                                "' was not produced by the loop body ('" + m_sub_module_name + "').");
            continue_flag = any_is_truthy(it->second, get_name(), m_continue_output);
        }

        if (!budget_left || !continue_flag) {
            for (auto& [port_name, output_port] : outputs) {
                auto found = inner_outputs.find(port_name);
                OPENVINO_ASSERT(found != inner_outputs.end(),
                                "Module[" + get_name() + ", type LoopModule]: output '" + port_name +
                                    "' was not produced by the loop body ('" + m_sub_module_name + "').");
                assign_any(output_port.data, found->second);
            }
            PIPELINE_DEBUG("LoopModule '%s': ran %zu iteration(s)", get_name().c_str(), iteration);
            if (is_performance_dump_enabled() && iteration > 1) {
                PIPELINE_PERF("loop '%s' tick_summary ticks=%zu(excl. warmup) avg_ms=%.2f p95_ms=%.2f p99_ms=%.2f",
                              get_name().c_str(),
                              iteration - 1,
                              last_run_average_duration_ms(),
                              last_run_percentile_duration_ms(95.0),
                              last_run_percentile_duration_ms(99.0));
            }
            return;
        }
    }
}

std::vector<double> LoopModule::duration_samples_ms(bool exclude_warmup_tick) const {
    if (m_last_tick_duration_ms.empty()) {
        return {};
    }
    const std::size_t start_index = (exclude_warmup_tick && m_last_tick_duration_ms.size() > 1) ? 1 : 0;
    return std::vector<double>(m_last_tick_duration_ms.begin() + static_cast<std::ptrdiff_t>(start_index),
                               m_last_tick_duration_ms.end());
}

double LoopModule::last_run_average_duration_ms(bool exclude_warmup_tick) const {
    return stats::average(duration_samples_ms(exclude_warmup_tick));
}

double LoopModule::last_run_percentile_duration_ms(double percentile, bool exclude_warmup_tick) const {
    return stats::percentile(duration_samples_ms(exclude_warmup_tick), percentile);
}

}  // namespace pipeline
}  // namespace ov
