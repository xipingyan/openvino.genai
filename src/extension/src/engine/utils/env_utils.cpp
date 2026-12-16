// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/utils/env_utils.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace ov::pipeline {
namespace env_utils {

bool value_equals_none_ci(const char* value) {
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    std::string lowered(value);
    std::transform(lowered.begin(), lowered.end(), lowered.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return lowered == "none";
}

}  // namespace env_utils
}  // namespace ov::pipeline
