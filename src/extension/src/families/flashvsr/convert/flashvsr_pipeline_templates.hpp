// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <string_view>
#include <utility>
#include <vector>

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// The openvino_genai_pipeline*.json files of the family (file name, content) written next to the IRs of a converted model. They are
/// embedded into the library at build time from families/flashvsr/pipeline_templates/ (see family.cmake).
const std::vector<std::pair<std::string_view, std::string_view>>& flashvsr_pipeline_templates();

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
