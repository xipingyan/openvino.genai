// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <filesystem>
#include <string>

#include "families/flashvsr/convert/flashvsr_converter.hpp"
#include "families/flashvsr/convert/flashvsr_export_plan.hpp"
#include "openvino/core/except.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// extension_sdk::IModelExporter::export_model of the flashvsr family (see families.yaml `converter:`).
ov::AnyMap export_model_flashvsr(ov::Core& /*core*/, const ov::AnyMap& request) {
    // Everything that can be rejected is rejected before a weight is read.
    const FlashvsrExportPlan plan = plan_flashvsr_export(request);
    ov::AnyMap report = flashvsr_export_report(plan);
    if (request.count("dry_run")) {
        return report;
    }

    const std::filesystem::path model_dir = request.at("model_dir").as<std::string>();
    const std::filesystem::path output_dir = request.at("output_dir").as<std::string>();
    OPENVINO_ASSERT(std::filesystem::is_directory(model_dir),
                    "FlashVSR models are converted from a local directory with the original FlashVSR v1.1 checkpoint, '",
                    model_dir.string(),
                    "' is not a directory");
    run_flashvsr_conversion(plan, model_dir, output_dir);
    return report;
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
