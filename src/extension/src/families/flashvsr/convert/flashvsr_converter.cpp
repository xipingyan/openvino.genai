// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/flashvsr_converter.hpp"

#include <fstream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <openvino/core/except.hpp>
#include <openvino/core/model.hpp>
#include <openvino/core/version.hpp>
#include <openvino/pass/manager.hpp>
#include <openvino/pass/serialize.hpp>
#include <openvino/runtime/core.hpp>
#include <transformations/common_optimizations/compress_float_constants.hpp>
#include <transformations/common_optimizations/fused_names_cleanup.hpp>

#include "engine/core/logger.hpp"
#include "families/flashvsr/convert/flashvsr_pipeline_templates.hpp"
#include "families/flashvsr/convert/graph/flashvsr_original_checkpoint.hpp"
#include "families/flashvsr/convert/graph/modeling_flashvsr_dit.hpp"
#include "families/flashvsr/convert/graph/modeling_flashvsr_lq_proj_in.hpp"
#include "families/flashvsr/convert/graph/modeling_flashvsr_tcdecoder.hpp"
#include "families/flashvsr/runtime/ir_stems.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_legal_shape.hpp"
#include "modeling/weights/dense_weight_finalizer.hpp"
#include "modeling/weights/weight_source.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

namespace {

namespace fs = std::filesystem;
namespace models = ov::pipeline::modeling::models;
namespace weights = ov::pipeline::modeling::weights;

// The tc_decoder is exported for a chunk of one latent frame, so one bundle serves any video length and the decoder
// memory stays minimal.
constexpr int64_t kTcLatentFrames = 1;
// Nominal geometry only: the produced graphs are resolution-agnostic. It keeps validate_flashvsr_legal_shape() on a real
// call path and resolves `kv_len`, the one structurally baked value, before the validation.
constexpr int64_t kNominalHeight = 128;
constexpr int64_t kNominalWidth = 128;

/// A WeightSource over tensors that are already in memory: the weights of the original checkpoint are derived on the
/// fly (frozen cross-attention K/V, AdaLN constants), so they never exist as a safetensors file.
class MapWeightSource : public weights::WeightSource {
public:
    explicit MapWeightSource(std::map<std::string, ov::Tensor> tensors) : m_tensors(std::move(tensors)) {}

    std::vector<std::string> keys() const override {
        std::vector<std::string> all;
        all.reserve(m_tensors.size());
        for (const auto& entry : m_tensors) {
            all.push_back(entry.first);
        }
        return all;
    }
    bool has(const std::string& name) const override {
        return m_tensors.count(name) != 0;
    }
    const ov::Tensor& get_tensor(const std::string& name) const override {
        const auto it = m_tensors.find(name);
        OPENVINO_ASSERT(it != m_tensors.end(), "missing weight tensor: ", name);
        return it->second;
    }

private:
    std::map<std::string, ov::Tensor> m_tensors;
};

void write_text_file(const fs::path& path, std::string_view text) {
    std::ofstream out(path, std::ios::binary);
    OPENVINO_ASSERT(out.is_open(), "cannot create '", path.string(), "'");
    out << text;
    OPENVINO_ASSERT(out.good(), "failed writing '", path.string(), "'");
}

void write_json_file(const fs::path& path, const nlohmann::json& data) {
    write_text_file(path, data.dump(2) + "\n");
}

void require_input_file(const fs::path& model_dir, const char* file_name, std::string_view submodel) {
    const fs::path path = model_dir / file_name;
    OPENVINO_ASSERT(fs::exists(path),
                    "FlashVSR: '",
                    path.string(),
                    "' is required to convert '",
                    submodel,
                    "' but does not exist. Download the complete JunhaoZhuang/FlashVSR-v1.1 release into the model "
                    "directory.");
}

/// Writes `model` as IR. fp16 weights: the same passes as ov::save_model(compress_to_fp16=true), but without cloning the
/// multi-GB constants (the model is discarded after the save), and with the compression postponed so no second copy of
/// the weights is materialized in host memory.
void save_ir(const std::shared_ptr<ov::Model>& model, const fs::path& xml_path, bool fp16_weights) {
    const fs::path bin_path = fs::path(xml_path).replace_extension(".bin");
    if (fp16_weights) {
        const auto& version = ov::get_openvino_version();
        model->set_rt_info(version.buildNumber, version.description);
        ov::pass::compress_model_to_f16(model, /*postponed=*/true);
        ov::pass::Manager manager("SaveModel");
        manager.register_pass<ov::pass::FusedNamesCleanup>();
        manager.run_passes(model);
    }
    ov::serialize(model, xml_path.string(), bin_path.string());
}

}  // namespace

void run_flashvsr_conversion(const FlashvsrExportPlan& plan,
                             ov::Core& core,
                             const fs::path& model_dir,
                             const fs::path& output_dir) {
    OPENVINO_ASSERT(models::is_original_checkpoint_layout(model_dir),
                    "FlashVSR: '",
                    model_dir.string(),
                    "' is not an original FlashVSR v1.1 release directory (expected "
                    "diffusion_pytorch_model_streaming_dmd.safetensors + LQ_proj_in.ckpt + TCDecoder.ckpt)");

    // The config and the tc_decoder schedule are compiled in; the export options come from the plan.
    auto metadata = models::build_flashvsr_original_metadata();
    auto cfg = std::make_shared<models::FlashvsrConfig>(std::move(metadata.config));
    const FlashvsrExportConfig& options = plan.config;
    cfg->window_attention.attention_mode = options.attention_mode;
    cfg->window_attention.block_mask_backend = options.block_mask_backend;
    cfg->window_attention.cache_precision = options.cache_precision;
    cfg->window_attention.key_cache_quant_mode = options.key_cache_quant_mode;
    cfg->dit.ffn_token_splits = options.ffn_token_splits;
    cfg->dit.validate();
    cfg->window_attention.validate();

    // The effective export options are recorded in the config.json of the model. The runtime ignores these keys: the
    // denoiser reads sparse_ratio/local_range/kv_ratio and introspects the rest from the compiled graph.
    nlohmann::json config_json = std::move(metadata.config_json);
    auto& window_attention_json = config_json["window_attention"];
    window_attention_json["attention_mode"] = cfg->window_attention.attention_mode;
    window_attention_json["block_mask_backend"] = cfg->window_attention.block_mask_backend;
    window_attention_json["cache_precision"] = cfg->window_attention.cache_precision;
    window_attention_json["key_cache_quant_mode"] = cfg->window_attention.key_cache_quant_mode;
    config_json["dit"]["ffn_token_splits"] = cfg->dit.ffn_token_splits;

    const auto hparams = models::resolve_flashvsr_dit_hparams(*cfg, kNominalHeight, kNominalWidth);
    models::validate_flashvsr_legal_shape(*cfg,
                                          models::FlashvsrLegalShapeInputs{/*batch=*/1,
                                                                           kNominalHeight,
                                                                           kNominalWidth,
                                                                           /*num_frames=*/0,
                                                                           /*latent_frames=*/0,
                                                                           hparams.kv_len});

    // Everything that can be missing is checked before the first weight is read.
    require_input_file(model_dir, "LQ_proj_in.ckpt", models::kFlashvsrIrStemLqProjIn);
    require_input_file(model_dir, "TCDecoder.ckpt", models::kFlashvsrIrStemTcDecoder);
    const fs::path prompt_path = models::resolve_flashvsr_original_prompt_tensor(model_dir, {});

    fs::create_directories(output_dir);
    const bool fp16_weights = options.weight_precision == "fp16";

    // The ve1 operations (BlockSparseAttention, DraftBlockMask) are created from the extensions of `core`, i.e. the
    // OpenVINO runtime extension libraries that were loaded with --extension.

    const auto convert = [&](std::string_view stem, const auto& build) {
        PIPELINE_INFO("FlashVSR conversion: building %s", std::string(stem).c_str());
        // A fresh finalizer per IR: its cache (and every Constant only it holds) is released with this scope.
        weights::DenseWeightFinalizer finalizer;
        const std::shared_ptr<ov::Model> model = build(finalizer);
        OPENVINO_ASSERT(model, "FlashVSR conversion: building '", stem, "' returned no model");
        save_ir(model, output_dir / (std::string(stem) + ".xml"), fp16_weights);
    };

    convert(models::kFlashvsrIrStemLqProjIn, [&](weights::WeightFinalizer& finalizer) {
        MapWeightSource source(models::load_flashvsr_original_lq_proj_in_weights(model_dir));
        // ONE graph serves the warm-up and the steady-state calls: the conv2 cache is ReadValue/Assign state.
        return models::create_flashvsr_lq_proj_in_model(*cfg, source, finalizer, kNominalHeight, kNominalWidth);
    });
    convert(models::kFlashvsrIrStemDit, [&](weights::WeightFinalizer& finalizer) {
        MapWeightSource source(models::load_flashvsr_original_dit_weights(model_dir, prompt_path));
        // ONE graph serves the first-chunk (f=6) and the steady-state (f=2) shapes: `f` is a dynamic axis and the
        // per-layer windowed KV cache is a parameter bound by the runtime.
        return models::create_flashvsr_dit_model(
            *cfg, source, finalizer, core, hparams, kNominalHeight, kNominalWidth);
    });
    convert(models::kFlashvsrIrStemTcDecoder, [&](weights::WeightFinalizer& finalizer) {
        MapWeightSource source(models::load_flashvsr_original_tc_decoder_weights(model_dir));
        // The steady-state variant only: with all-zero initial mem state it equals the first-call graph. The latent
        // height/width are nominal (those axes are dynamic), they only fix the per-slot mem-state channel counts.
        return models::create_flashvsr_tc_decoder_model(*cfg,
                                                        source,
                                                        finalizer,
                                                        kTcLatentFrames,
                                                        /*latent_height=*/16,
                                                        /*latent_width=*/16);
    });

    write_json_file(output_dir / std::string(models::kFlashvsrBundleConfigJson), config_json);
    write_json_file(output_dir / std::string(models::kFlashvsrBundleTcDecoderLayersJson), metadata.schedule_json);
    models::write_safetensors(models::build_flashvsr_original_rope_tables(),
                              output_dir / std::string(models::kFlashvsrBundleRopeFreqs));
    for (const auto& [name, content] : flashvsr_pipeline_templates()) {
        write_text_file(output_dir / std::string(name), content);
    }
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
