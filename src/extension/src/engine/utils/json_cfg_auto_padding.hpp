// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "engine/utils/json_config_utils.hpp"

#include <filesystem>

namespace ov::pipeline::utils {

/// Pads the pipeline config AST with 'pipeline_params' / 'pipeline_results' modules when a pipeline (main or a
/// sub-pipeline) declares exactly one real module, so such a config stays runnable.
void json_cfg_auto_padding(ordered_json& config_node);

}  // namespace ov::pipeline::utils
