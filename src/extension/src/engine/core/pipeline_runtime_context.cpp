// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// PipelineRuntimeContext — pipeline-scoped runtime state (resource cache, runtime properties, model resource store).

#include "pipeline/engine/core/pipeline_runtime_context.hpp"

#include <memory>

namespace ov {
namespace pipeline {

PipelineRuntimeContext::PipelineRuntimeContext() : m_resource_cache(std::make_shared<PipelineResourceCache>()) {}

}  // namespace pipeline
}  // namespace ov
