// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/visibility.hpp"

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// `dit` role hyper-parameters (WanModel-style DiT backbone), from `config/flashvsr_v1_1_tiny.json`'s "dit" object.
struct OV_PIPELINE_MODELING_API FlashvsrDitConfig {
    bool has_image_input = false;
    std::vector<int32_t> patch_size{1, 2, 2};
    int32_t in_dim = 16;
    int32_t dim = 1536;
    int32_t ffn_dim = 8960;
    int32_t freq_dim = 256;
    int32_t text_dim = 4096;
    int32_t out_dim = 16;
    int32_t num_heads = 12;
    int32_t num_layers = 30;
    float eps = 1e-6f;
    // Export-time graph option, NOT an architecture parameter (it does not change the weights or the
    // math): number of token slices the per-block FFN (`norm2` -> `ffn.0` -> GELU -> `ffn.2`) is split into
    // inside `FlashvsrDiTBlock::forward_dynamic_fhw`. `1` (default) keeps the unsplit graph. With `S > 1`
    // the `[tokens, ffn_dim]` hidden activation (the largest single buffer of the first, 6-latent-frame
    // chunk: ~3.3 GiB at 4K) is produced one slice at a time and the GPU memory pool reuses one 1/S-sized
    // buffer for it. The result is mathematically identical; only f16 kernel-selection noise remains.
    // Recorded in a bundle's config.json by `ovmx_model_convert` (`--ffn-token-splits`).
    int32_t ffn_token_splits = 1;

    int32_t head_dim() const { return num_heads > 0 ? dim / num_heads : 0; }

    void validate() const;
};

// `lq_proj_in` role hyper-parameters (Causal_LQ4x_Proj), from the "lq_proj_in" object.
struct OV_PIPELINE_MODELING_API FlashvsrLqProjInConfig {
    int32_t in_dim = 3;
    int32_t out_dim = 1536;
    int32_t layer_num = 1;

    void validate() const;
};

// Runtime windowed-attention / block-sparsity parameters, from the "window_attention" object.
struct OV_PIPELINE_MODELING_API FlashvsrWindowAttentionConfig {
    std::vector<int32_t> win{2, 8, 8};  // (temporal, height, width) window shape
    int32_t block_tokens = 128;
    int32_t local_range = 11;
    float kv_ratio = 3.0f;
    float sparse_ratio = 2.0f;
    // `"block_sparse"` (default: routes `dit`'s self-attention through
    // `ov::op::internal::BlockSparseAttention` -- see `modeling_flashvsr_dit.hpp`'s
    // `FlashvsrAttentionMode`) or `"dense"` (mirrors `wan_video_dit.py::flash_attention`'s own
    // `compatibility_mode` dense fallback; reference/debug-only -- its ring-cache has no write-back,
    // so `run_flashvsr_streaming_one_chunk` rejects any `cur_process_idx > 0` against a `dense`-mode
    // graph rather than silently reading back an all-zero cache as real history). A build-time
    // choice: it selects which op graph `create_flashvsr_dit_model` compiles, not a runtime switch.
    std::string attention_mode = "block_sparse";
    // Only meaningful when `attention_mode == "block_sparse"`. `"cm_kernel"` (default): the block
    // mask is built by `ov::op::internal::DraftBlockMask`, a fused GPU CM kernel requiring fp16
    // Q/K. `"host_f32"`: the legacy pooled-score host-graph construction (mean-pool -> matmul ->
    // local-window bias -> softmax -> top-k, all in f32) -- see `modeling_flashvsr_dit.hpp`'s
    // `FlashvsrBlockMaskBackend`. A build-time choice, exactly like `attention_mode`.
    std::string block_mask_backend = "cm_kernel";
    // Only meaningful when `attention_mode == "block_sparse"` and `block_mask_backend ==
    // "cm_kernel"`. `"fp16"` (default): `cache_k.<i>`/`cache_v.<i>` Parameters are plain f16,
    // `BlockSparseAttention`'s own native uncompressed layout. `"int8"`: affine u8 KV-cache (BY_TOKEN
    // or BY_CHANNEL for the key cache, see `key_cache_quant_mode` below; the value cache is always
    // BY_TOKEN) -- `cache_k.<i>`/`cache_v.<i>` are declared u8, widened by
    // `ov::op::internal::BlockSparseAttention::get_packed_cache_last_dim()` (a packed f16 scale +
    // f16 zero-point, granularity depending on mode); the newly-computed "cur" K/V stay plain f16 in
    // both modes and are quantized entirely on-device by the GPU kernel's own write-back (see
    // `FlashvsrSelfAttention::
    // forward_dynamic_fhw`'s doc comment) -- see `modeling_flashvsr_dit.hpp`'s
    // `FlashvsrCachePrecision`. A build-time choice, exactly like `attention_mode`/
    // `block_mask_backend`.
    std::string cache_precision = "fp16";
    // Quantization granularity for the int8 cache, independently per key/value -- mirrors
    // `ov::internal::key_cache_quant_mode`/`value_cache_quant_mode`'s two-axis split. Only
    // meaningful when `cache_precision == "int8"`. `key_cache_quant_mode` accepts `"by_token"` or
    // `"by_channel"` (default -- group size 16, PagedAttention's `is_key_by_channel` convention,
    // wired through to `ov::op::internal::BlockSparseAttention`/`DraftBlockMask`'s
    // `key_cache_by_channel` attribute, see `modeling_flashvsr_dit.cpp`'s `create_flashvsr_dit_model`).
    // `value_cache_quant_mode` only ever accepts `"by_token"` -- V has no by-channel mode at the
    // kernel level (mirrors PagedAttention's own K-only by-channel convention), `validate()` rejects
    // `"by_channel"` for it -- see `modeling_flashvsr_dit.hpp`'s `FlashvsrCacheQuantMode`.
    std::string key_cache_quant_mode = "by_channel";
    std::string value_cache_quant_mode = "by_token";

    void validate() const;
};

// Fixed inference-run parameters, from the "run" object -- carried forward for documentation/dispatch,
// most are host-side pipeline glue (not graph-role config), but sigma_shift/scale/color_fix are read by
// provider-adjacent glue when assembling the pipeline.
struct OV_PIPELINE_MODELING_API FlashvsrRunConfig {
    int64_t seed = 0;
    float scale = 2.0f;
    std::string dtype = "bfloat16";
    float cfg_scale = 1.0f;
    int32_t num_inference_steps = 1;
    float sigma_shift = 5.0f;
    bool is_full_block = false;
    bool if_buffer = true;
    float kv_ratio = 3.0f;
    int32_t local_range = 11;
    bool color_fix = true;
    std::string color_fix_method = "adain";
};

// `tc_decoder` role: JSON-schedule-driven causal conv2d decoder with MemBlock/TPool/TGrow recurrent state.
// Because nlohmann::json cannot be forward-declared as a data member without the full definition, the
// schedule is stored as a serialized string and re-parsed lazily by the builder (`schedule_json()`), which
// avoids leaking the nlohmann header into every downstream include of this config header.
struct OV_PIPELINE_MODELING_API FlashvsrTcDecoderConfig {
    std::vector<int32_t> new_channels{512, 256, 128, 128};
    int32_t new_latent_channels = 784;
    int32_t frames_to_trim = 3;

    int32_t pixel_shuffle_ff = 4;
    int32_t pixel_shuffle_hh = 8;
    int32_t pixel_shuffle_ww = 8;
    int32_t pixel_shuffle_out_channels = 768;
    int32_t pixel_shuffle_concat_latent_channels = 16;
    int32_t pixel_shuffle_total_concat_channels = 784;

    int32_t num_layers = 27;
    std::vector<int32_t> mem_state_indices;

    // Serialized `schedule` array (see `modeling_flashvsr_config.cpp` for the parsing helper that produced
    // it and `schedule_json()` for the accessor that re-parses it into a usable form).
    std::string schedule_json_str;

    // Number of ops in `schedule_json_str`'s array; validated to equal `num_layers` and to have exactly
    // `mem_state_indices.size()` ops with `carries_mem_state == true` at construction time (`validate()`).
    void validate() const;
};

// Top-level aggregate config for the `flashvsr` family; parsed from `config/flashvsr_v1_1_tiny.json`
// (dit/lq_proj_in/window_attention/run) and `config/tcdecoder_layers.json` (tc_decoder schedule).
struct OV_PIPELINE_MODELING_API FlashvsrConfig {
    std::string model_type = "flashvsr";

    FlashvsrDitConfig dit;
    FlashvsrLqProjInConfig lq_proj_in;
    FlashvsrTcDecoderConfig tc_decoder;
    FlashvsrWindowAttentionConfig window_attention;
    FlashvsrRunConfig run;

    void validate() const;
};

// Parses the "dit"/"lq_proj_in"/"window_attention"/"run" objects out of a generic JSON document matching
// `config/flashvsr_v1_1_tiny.json`'s layout. Does not touch `tc_decoder` (see `parse_flashvsr_tcdecoder_schedule`).
OV_PIPELINE_MODELING_API FlashvsrConfig parse_flashvsr_config(const nlohmann::json& data);

// Parses `config/tcdecoder_layers.json`'s layout (frames_to_trim/pixel_shuffle/num_layers/mem_state_indices/schedule)
// into `cfg.tc_decoder`, overwriting only tc_decoder fields.
OV_PIPELINE_MODELING_API void parse_flashvsr_tcdecoder_schedule(const nlohmann::json& data, FlashvsrConfig& cfg);

// Convenience path-based entry point: reads `model_dir / "config.json"` and
// `model_dir / "tcdecoder_layers.json"` and returns the fully assembled + validated config.
OV_PIPELINE_MODELING_API FlashvsrConfig parse_flashvsr_configs(const std::filesystem::path& model_dir);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
