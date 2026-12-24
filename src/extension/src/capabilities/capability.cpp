// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "capabilities/capability.hpp"

#include "openvino/core/except.hpp"

namespace ov {
namespace pipeline {

ModuleHost::ModuleHost(IBaseModule& module, std::shared_ptr<ov::Core> core)
    : m_module(module),
      m_core(std::move(core)) {
    OPENVINO_ASSERT(m_core != nullptr, "ModuleHost requires a non-null ov::Core");
}

const char* CapabilityStrategy::dynamic_weights_unsupported_reason() const {
    return "module does not implement the dynamic-weight (per-run acquire/release) contract";
}

}  // namespace pipeline
}  // namespace ov
