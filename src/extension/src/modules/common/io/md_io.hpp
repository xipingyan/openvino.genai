// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// I/O modules: ParameterModule (pipeline input) and ResultModule (pipeline output).
// Ported from openvino.genai/module_genai/modules/md_io.hpp

#pragma once

#include "engine/core/module_base.hpp"
#include "pipeline/engine/registry/module_factory.hpp"

namespace ov {
namespace pipeline {

/// ParameterModule — distributes user-provided inputs to output ports.
/// Acts as the pipeline's entry point (is_input_module = true).
class ParameterModule : public IBaseModule {
    DeclareModuleConstructor(ParameterModule);

public:
    ModuleBoundaryRole boundary_role() const override;
    void run_with_context(ModuleExecutionContext& context) override;
};

/// ResultModule — collects outputs from input ports into a results map.
/// Acts as the pipeline's exit point (is_output_module = true).
class ResultModule : public IBaseModule {
    DeclareModuleConstructor(ResultModule);

public:
    ModuleBoundaryRole boundary_role() const override;
    void run_with_context(ModuleExecutionContext& context) override;
};

}  // namespace pipeline
}  // namespace ov
