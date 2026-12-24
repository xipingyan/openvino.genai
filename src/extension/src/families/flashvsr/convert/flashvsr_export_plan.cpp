// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/flashvsr_export_plan.hpp"

#include <set>

#include "families/flashvsr/runtime/ir_stems.hpp"
#include "openvino/core/except.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

namespace {

// Keys of the export request that are not genai-cli options.
const std::set<std::string> kRequestKeys = {"model_type", "model_dir", "output_dir", "dry_run"};

// genai-cli options that do not change what is exported.
const std::set<std::string> kIgnoredOptions = {"cache_dir", "trust_remote_code", "disable_convert_tokenizer"};

// Data aware compression runs the model on the CPU; the GPU-only operations of FlashVSR (ve1) have no CPU evaluate().
const std::set<std::string> kDataAwareOptions = {"quant_mode",
                                                 "awq",
                                                 "scale_estimation",
                                                 "gptq",
                                                 "lora_correction",
                                                 "dataset",
                                                 "num_samples",
                                                 "sensitivity_metric",
                                                 "quantization_statistics_path",
                                                 "smooth_quant_alpha"};

// Compression parameters of the int8 policy of this family: only the default int8 config is offered.
const std::set<std::string> kCompressionParameters = {"ratio",
                                                      "group_size",
                                                      "group_size_fallback",
                                                      "backup_precision",
                                                      "all_layers"};

std::string option_name(const std::string& key) {
    std::string name = "--";
    for (char c : key) {
        name += (c == '_') ? '-' : c;
    }
    return name;
}

}  // namespace

FlashvsrExportPlan plan_flashvsr_export(const ov::AnyMap& request) {
    FlashvsrExportPlan plan;
    std::string weight_format = "fp16";  // not the genai-cli default (int8 for large models): FlashVSR is exported
                                         // uncompressed unless a supported compression is asked for
    bool sym = false;
    // The option users get wrong most often is checked first.
    if (const auto it = request.find("weight_format"); it != request.end()) {
        weight_format = it->second.as<std::string>();
        OPENVINO_ASSERT(weight_format == "fp16" || weight_format == "fp32" || weight_format == "int8",
                        "FlashVSR models do not support --weight-format ",
                        weight_format,
                        ": use --weight-format fp16 (recommended, also the default when the option is omitted), fp32 "
                        "or int8 (compresses the DiT only)");
    }
    for (const auto& [key, value] : request) {
        if (kRequestKeys.count(key) || kIgnoredOptions.count(key) || key == "weight_format") {
            continue;
        }
        if (key == "sym") {
            sym = value.as<bool>();
            OPENVINO_ASSERT(weight_format == "int8", "--sym needs --weight-format int8 for FlashVSR models");
        } else if (key == "task") {
            const auto task = value.as<std::string>();
            OPENVINO_ASSERT(task == "auto" || task == "video-super-resolution",
                            "task '",
                            task,
                            "' is not supported for FlashVSR models, supported: video-super-resolution");
        } else if (key == "framework") {
            OPENVINO_ASSERT(value.as<std::string>() == "pt", "FlashVSR models are exported from PyTorch checkpoints");
        } else if (key == "library") {
            const auto library = value.as<std::string>();
            OPENVINO_ASSERT(library == "transformers", option_name(key), " ", library, " is not supported for FlashVSR models");
        } else if (kDataAwareOptions.count(key)) {
            OPENVINO_THROW(option_name(key),
                           " is not supported for FlashVSR models: data aware weight compression runs the model on the "
                           "CPU, the GPU-only FlashVSR operations cannot");
        } else if (kCompressionParameters.count(key)) {
            OPENVINO_THROW(option_name(key),
                           " is not supported for FlashVSR models: --weight-format int8 compresses the DiT with the "
                           "default int8 settings (--sym selects the symmetric variant)");
        } else {
            OPENVINO_THROW(option_name(key), " is not supported for FlashVSR models (the export uses fixed defaults)");
        }
    }

    // fp16 is the storage precision unless fp32 is asked for; int8 compresses the fp16 IR of the DiT.
    plan.config.weight_precision = weight_format == "fp32" ? "fp32" : "fp16";

    namespace models = ov::pipeline::modeling::models;
    auto add = [&](std::string_view stem, bool compressible) {
        FlashvsrSubmodelPlan submodel;
        submodel.name = std::string(stem);
        submodel.file = submodel.name + ".xml";
        if (compressible && weight_format == "int8") {
            submodel.compression = ov::AnyMap{{"mode", std::string(sym ? "int8_sym" : "int8_asym")},
                                              {"ratio", 1.0},
                                              {"group_size", int64_t{-1}}};
        }
        plan.submodels.push_back(std::move(submodel));
    };
    add(models::kFlashvsrIrStemLqProjIn, false);
    add(models::kFlashvsrIrStemDit, true);  // the weights (about 5.7 GB); the other IRs are convolutions
    add(models::kFlashvsrIrStemTcDecoder, false);
    return plan;
}

ov::AnyMap flashvsr_export_report(const FlashvsrExportPlan& plan) {
    std::vector<ov::AnyMap> submodels;
    for (const auto& submodel : plan.submodels) {
        ov::AnyMap entry = {{"name", submodel.name}, {"file", submodel.file}};
        if (submodel.compression) {
            entry["compression"] = *submodel.compression;
        }
        submodels.push_back(std::move(entry));
    }
    return ov::AnyMap{{"submodels", std::move(submodels)}};
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
