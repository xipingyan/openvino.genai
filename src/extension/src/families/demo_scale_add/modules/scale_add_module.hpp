// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Toy module used to prove that a new family needs no engine / host changes: y = x * scale + bias on f32 tensors.

#pragma once

#include "engine/core/module_base.hpp"
#include "pipeline/engine/schema/module_spec.hpp"

namespace ov {
namespace pipeline {
namespace demo {

class ScaleAddModule : public IBaseModule {
    DeclareModuleConstructor(ScaleAddModule);

public:
    static const ModuleSpec& get_spec();
    bool initialize() override;

private:
    float m_scale = 1.0f;
    float m_bias = 0.0f;
};

}  // namespace demo
}  // namespace pipeline
}  // namespace ov
