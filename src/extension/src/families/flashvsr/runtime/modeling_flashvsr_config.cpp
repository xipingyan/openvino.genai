// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_config.hpp"

#include "modeling/utils/json_utils.hpp"

#include <fstream>
#include <openvino/core/except.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

void FlashvsrDitConfig::validate() const {
    OPENVINO_ASSERT(
        patch_size.size() == 3, "flashvsr dit.patch_size must have exactly 3 entries, got ", patch_size.size());
    OPENVINO_ASSERT(num_heads > 0, "flashvsr dit.num_heads must be > 0");
    OPENVINO_ASSERT(dim > 0 && dim % num_heads == 0,
                    "flashvsr dit.dim must be a positive multiple of num_heads (dim=",
                    dim,
                    ", num_heads=",
                    num_heads,
                    ")");
    OPENVINO_ASSERT(num_layers > 0, "flashvsr dit.num_layers must be > 0");
    OPENVINO_ASSERT(freq_dim > 0, "flashvsr dit.freq_dim must be > 0");
    OPENVINO_ASSERT(ffn_token_splits >= 1, "flashvsr dit.ffn_token_splits must be >= 1, got ", ffn_token_splits);
}

void FlashvsrLqProjInConfig::validate() const {
    OPENVINO_ASSERT(in_dim > 0, "flashvsr lq_proj_in.in_dim must be > 0");
    OPENVINO_ASSERT(out_dim > 0, "flashvsr lq_proj_in.out_dim must be > 0");
    OPENVINO_ASSERT(layer_num > 0, "flashvsr lq_proj_in.layer_num must be > 0");
}

void FlashvsrWindowAttentionConfig::validate() const {
    OPENVINO_ASSERT(win.size() == 3, "flashvsr window_attention.win must have exactly 3 entries, got ", win.size());
    OPENVINO_ASSERT(block_tokens > 0, "flashvsr window_attention.block_tokens must be > 0");
    OPENVINO_ASSERT(local_range >= 0, "flashvsr window_attention.local_range must be >= 0");
    OPENVINO_ASSERT(attention_mode == "dense" || attention_mode == "block_sparse",
                    "flashvsr window_attention.attention_mode must be 'dense' or 'block_sparse', got '",
                    attention_mode,
                    "'");
    OPENVINO_ASSERT(block_mask_backend == "cm_kernel" || block_mask_backend == "host_f32",
                    "flashvsr window_attention.block_mask_backend must be 'cm_kernel' or 'host_f32', got '",
                    block_mask_backend,
                    "'");
    OPENVINO_ASSERT(cache_precision == "fp16" || cache_precision == "int8",
                    "flashvsr window_attention.cache_precision must be 'fp16' or 'int8', got '",
                    cache_precision,
                    "'");
    OPENVINO_ASSERT(key_cache_quant_mode == "by_token" || key_cache_quant_mode == "by_channel",
                    "flashvsr window_attention.key_cache_quant_mode must be 'by_token' or 'by_channel', got '",
                    key_cache_quant_mode,
                    "'");
    OPENVINO_ASSERT(value_cache_quant_mode == "by_token" || value_cache_quant_mode == "by_channel",
                    "flashvsr window_attention.value_cache_quant_mode must be 'by_token' or 'by_channel', got '",
                    value_cache_quant_mode,
                    "'");
    // Only the key cache has a BY_CHANNEL mode at the kernel level (mirrors PagedAttention's own
    // K-only by-channel convention, see ov::op::internal::BlockSparseAttention::
    // get_key_cache_by_channel()'s doc comment) -- the value cache is always BY_TOKEN.
    OPENVINO_ASSERT(value_cache_quant_mode == "by_token",
                    "flashvsr window_attention.value_cache_quant_mode='by_channel' is not implemented by the "
                    "BlockSparseAttention/DraftBlockMask CM kernels (the value cache is always BY_TOKEN) -- use "
                    "'by_token'");
    OPENVINO_ASSERT(cache_precision != "int8" ||
                        (attention_mode == "block_sparse" && block_mask_backend == "cm_kernel"),
                    "flashvsr window_attention.cache_precision='int8' requires attention_mode='block_sparse' and "
                    "block_mask_backend='cm_kernel' (the Dense/HostF32 attention paths have no packed-u8-cache "
                    "support); got attention_mode='",
                    attention_mode,
                    "', block_mask_backend='",
                    block_mask_backend,
                    "'");
}

void FlashvsrTcDecoderConfig::validate() const {
    OPENVINO_ASSERT(num_layers > 0, "flashvsr tc_decoder.num_layers must be > 0");
    OPENVINO_ASSERT(!schedule_json_str.empty(), "flashvsr tc_decoder schedule was not parsed (empty)");

    auto schedule = nlohmann::json::parse(schedule_json_str);
    OPENVINO_ASSERT(schedule.is_array(), "flashvsr tc_decoder schedule must be a JSON array");
    OPENVINO_ASSERT(static_cast<int32_t>(schedule.size()) == num_layers,
                    "flashvsr tc_decoder schedule length (",
                    schedule.size(),
                    ") does not match num_layers (",
                    num_layers,
                    ")");

    size_t mem_ops_in_schedule = 0;
    for (const auto& op : schedule) {
        if (op.value("carries_mem_state", false)) {
            ++mem_ops_in_schedule;
        }
    }
    OPENVINO_ASSERT(mem_ops_in_schedule == mem_state_indices.size(),
                    "flashvsr tc_decoder: number of schedule ops with carries_mem_state=true (",
                    mem_ops_in_schedule,
                    ") does not match mem_state_indices.size() (",
                    mem_state_indices.size(),
                    ")");
}

void FlashvsrConfig::validate() const {
    OPENVINO_ASSERT(model_type == "flashvsr", "unexpected flashvsr model_type '", model_type, "'");
    dit.validate();
    lq_proj_in.validate();
    tc_decoder.validate();
    window_attention.validate();
}

FlashvsrConfig parse_flashvsr_config(const nlohmann::json& data) {
    using utils::read_json_param;

    FlashvsrConfig cfg;
    read_json_param(data, "model_type", cfg.model_type);
    if (cfg.model_type.empty()) {
        cfg.model_type = "flashvsr";
    }

    if (data.contains("dit") && data.at("dit").is_object()) {
        const auto& d = data.at("dit");
        read_json_param(d, "has_image_input", cfg.dit.has_image_input);
        read_json_param(d, "patch_size", cfg.dit.patch_size);
        read_json_param(d, "in_dim", cfg.dit.in_dim);
        read_json_param(d, "dim", cfg.dit.dim);
        read_json_param(d, "ffn_dim", cfg.dit.ffn_dim);
        read_json_param(d, "freq_dim", cfg.dit.freq_dim);
        read_json_param(d, "text_dim", cfg.dit.text_dim);
        read_json_param(d, "out_dim", cfg.dit.out_dim);
        read_json_param(d, "num_heads", cfg.dit.num_heads);
        read_json_param(d, "num_layers", cfg.dit.num_layers);
        read_json_param(d, "eps", cfg.dit.eps);
        read_json_param(d, "ffn_token_splits", cfg.dit.ffn_token_splits);
    }

    if (data.contains("lq_proj_in") && data.at("lq_proj_in").is_object()) {
        const auto& l = data.at("lq_proj_in");
        read_json_param(l, "in_dim", cfg.lq_proj_in.in_dim);
        read_json_param(l, "out_dim", cfg.lq_proj_in.out_dim);
        read_json_param(l, "layer_num", cfg.lq_proj_in.layer_num);
    }

    if (data.contains("window_attention") && data.at("window_attention").is_object()) {
        const auto& w = data.at("window_attention");
        read_json_param(w, "win", cfg.window_attention.win);
        read_json_param(w, "block_tokens", cfg.window_attention.block_tokens);
        read_json_param(w, "local_range", cfg.window_attention.local_range);
        read_json_param(w, "kv_ratio", cfg.window_attention.kv_ratio);
        read_json_param(w, "sparse_ratio", cfg.window_attention.sparse_ratio);
        read_json_param(w, "attention_mode", cfg.window_attention.attention_mode);
        read_json_param(w, "block_mask_backend", cfg.window_attention.block_mask_backend);
        read_json_param(w, "cache_precision", cfg.window_attention.cache_precision);
        read_json_param(w, "key_cache_quant_mode", cfg.window_attention.key_cache_quant_mode);
        read_json_param(w, "value_cache_quant_mode", cfg.window_attention.value_cache_quant_mode);
    }

    if (data.contains("run") && data.at("run").is_object()) {
        const auto& r = data.at("run");
        read_json_param(r, "seed", cfg.run.seed);
        read_json_param(r, "scale", cfg.run.scale);
        read_json_param(r, "dtype", cfg.run.dtype);
        read_json_param(r, "cfg_scale", cfg.run.cfg_scale);
        read_json_param(r, "num_inference_steps", cfg.run.num_inference_steps);
        read_json_param(r, "sigma_shift", cfg.run.sigma_shift);
        read_json_param(r, "is_full_block", cfg.run.is_full_block);
        read_json_param(r, "if_buffer", cfg.run.if_buffer);
        read_json_param(r, "kv_ratio", cfg.run.kv_ratio);
        read_json_param(r, "local_range", cfg.run.local_range);
        read_json_param(r, "color_fix", cfg.run.color_fix);
        read_json_param(r, "color_fix_method", cfg.run.color_fix_method);
    }

    // tc_decoder is intentionally left at its (invalid, empty-schedule) default here -- callers must also
    // call parse_flashvsr_tcdecoder_schedule() before cfg.validate() succeeds; this mirrors the two-file
    // capture layout (config/flashvsr_v1_1_tiny.json + config/tcdecoder_layers.json) exactly.
    return cfg;
}

void parse_flashvsr_tcdecoder_schedule(const nlohmann::json& data, FlashvsrConfig& cfg) {
    using utils::read_json_param;
    auto& tc = cfg.tc_decoder;

    read_json_param(data, "frames_to_trim", tc.frames_to_trim);
    read_json_param(data, "num_layers", tc.num_layers);
    read_json_param(data, "mem_state_indices", tc.mem_state_indices);

    if (data.contains("pixel_shuffle") && data.at("pixel_shuffle").is_object()) {
        const auto& ps = data.at("pixel_shuffle");
        read_json_param(ps, "ff", tc.pixel_shuffle_ff);
        read_json_param(ps, "hh", tc.pixel_shuffle_hh);
        read_json_param(ps, "ww", tc.pixel_shuffle_ww);
        read_json_param(ps, "out_channels", tc.pixel_shuffle_out_channels);
        read_json_param(ps, "concat_with_latent_channels", tc.pixel_shuffle_concat_latent_channels);
        read_json_param(ps, "total_concat_channels", tc.pixel_shuffle_total_concat_channels);
    }

    OPENVINO_ASSERT(data.contains("schedule") && data.at("schedule").is_array(),
                    "flashvsr tcdecoder_layers.json is missing its 'schedule' array");
    tc.schedule_json_str = data.at("schedule").dump();

    // new_channels/new_latent_channels are not part of tcdecoder_layers.json's schema; they are read from
    // the model-level config.json's "tc_decoder" object by parse_flashvsr_config() (kept at construction
    // defaults here if that section was absent).
}

FlashvsrConfig parse_flashvsr_configs(const std::filesystem::path& model_dir) {
    const auto config_path = model_dir / "config.json";
    const auto schedule_path = model_dir / "tcdecoder_layers.json";

    std::ifstream config_stream(config_path);
    OPENVINO_ASSERT(config_stream.is_open(), "failed to open flashvsr config at '", config_path.string(), "'");
    nlohmann::json config_data;
    config_stream >> config_data;

    FlashvsrConfig cfg = parse_flashvsr_config(config_data);

    if (config_data.contains("tc_decoder") && config_data.at("tc_decoder").is_object()) {
        const auto& tc = config_data.at("tc_decoder");
        using utils::read_json_param;
        read_json_param(tc, "new_channels", cfg.tc_decoder.new_channels);
        read_json_param(tc, "new_latent_channels", cfg.tc_decoder.new_latent_channels);
    }

    std::ifstream schedule_stream(schedule_path);
    OPENVINO_ASSERT(
        schedule_stream.is_open(), "failed to open flashvsr tc_decoder schedule at '", schedule_path.string(), "'");
    nlohmann::json schedule_data;
    schedule_stream >> schedule_data;
    parse_flashvsr_tcdecoder_schedule(schedule_data, cfg);

    cfg.validate();
    return cfg;
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
