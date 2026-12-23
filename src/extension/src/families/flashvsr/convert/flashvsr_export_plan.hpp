// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <optional>
#include <string>
#include <vector>

#include "openvino/core/any.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

/// Export options of the FlashVSR converter. The defaults are the defaults of the FlashVSR exporter of ovmx_model_convert
/// in openvino.pipeline.mx (src/cpp/tools/ovmx_model_convert/exporters/flashvsr_exporter.cpp); genai-cli has no
/// argument for them, so a `genai-cli export` always exports with these.
struct FlashvsrExportConfig {
    std::string attention_mode = "block_sparse";      // block_sparse | dense
    std::string block_mask_backend = "cm_kernel";     // cm_kernel | host_f32
    std::string cache_precision = "int8";             // KV cache of the DiT: int8 | fp16
    std::string key_cache_quant_mode = "by_channel";  // by_channel | by_token
    int ffn_token_splits = 4;                         // 1 | 2 | 4 | 8
    std::string weight_precision = "fp16";            // storage of the IR weights: fp16 | fp32
};

struct FlashvsrSubmodelPlan {
    std::string name;  // IR stem, see families/flashvsr/runtime/ir_stems.hpp
    std::string file;  // <stem>.xml
    /// Weight compression the caller applies after the export (genai-cli WeightCompressionConfig fields).
    std::optional<ov::AnyMap> compression;
};

struct FlashvsrExportPlan {
    FlashvsrExportConfig config;
    std::vector<FlashvsrSubmodelPlan> submodels;
};

/// Validates the genai-cli export options of `request` and resolves the weight format into the export config and the
/// per IR compression (policy of this family). Reads no file. Throws ov::Exception for options FlashVSR does not
/// support.
FlashvsrExportPlan plan_flashvsr_export(const ov::AnyMap& request);

/// The conversion report (see extension_sdk::IModelExporter::export_model) of a plan.
ov::AnyMap flashvsr_export_report(const FlashvsrExportPlan& plan);

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
