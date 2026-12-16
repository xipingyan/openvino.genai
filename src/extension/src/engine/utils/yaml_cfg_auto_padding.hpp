// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <yaml-cpp/yaml.h>

#include <filesystem>

namespace ov::pipeline::utils {

void yaml_cfg_auto_padding(YAML::Node& config_node);

}  // namespace ov::pipeline::utils