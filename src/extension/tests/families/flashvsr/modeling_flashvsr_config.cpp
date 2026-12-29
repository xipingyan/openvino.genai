// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_config.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <openvino/core/except.hpp>

namespace {

using ov::pipeline::modeling::models::FlashvsrConfig;
using ov::pipeline::modeling::models::FlashvsrWindowAttentionConfig;
using ov::pipeline::modeling::models::parse_flashvsr_config;
using ov::pipeline::modeling::models::parse_flashvsr_configs;
using ov::pipeline::modeling::models::parse_flashvsr_tcdecoder_schedule;

// Real `config/flashvsr_v1_1_tiny.json` contents, verbatim.
const char* kRealConfigJson = R"({
    "dit": {
        "has_image_input": false,
        "patch_size": [1, 2, 2],
        "in_dim": 16,
        "dim": 1536,
        "ffn_dim": 8960,
        "freq_dim": 256,
        "text_dim": 4096,
        "out_dim": 16,
        "num_heads": 12,
        "num_layers": 30,
        "eps": 1e-06
    },
    "lq_proj_in": {"in_dim": 3, "out_dim": 1536, "layer_num": 1},
    "tc_decoder": {"new_channels": [512, 256, 128, 128], "new_latent_channels": 784},
    "window_attention": {
        "win": [2, 8, 8],
        "block_tokens": 128,
        "local_range": 11,
        "kv_ratio": 3.0,
        "sparse_ratio": 2.0
    },
    "run": {
        "seed": 0, "scale": 2.0, "dtype": "bfloat16", "cfg_scale": 1.0,
        "num_inference_steps": 1, "sigma_shift": 5.0, "is_full_block": false,
        "if_buffer": true, "kv_ratio": 3.0, "local_range": 11,
        "color_fix": true, "color_fix_method": "adain"
    }
})";

nlohmann::json make_tiny_schedule_json(int32_t num_layers, const std::vector<int32_t>& mem_indices) {
    nlohmann::json schedule = nlohmann::json::array();
    for (int32_t i = 0; i < num_layers; ++i) {
        bool carries_mem = std::find(mem_indices.begin(), mem_indices.end(), i) != mem_indices.end();
        schedule.push_back({{"index", i},
                            {"class", carries_mem ? "MemBlock" : "Conv2d"},
                            {"weight_key_prefix", "decoder." + std::to_string(i)},
                            {"carries_mem_state", carries_mem},
                            {"args", nlohmann::json::object()}});
    }
    nlohmann::json data;
    data["frames_to_trim"] = 3;
    data["num_layers"] = num_layers;
    data["mem_state_indices"] = mem_indices;
    data["pixel_shuffle"] = {{"ff", 4},
                             {"hh", 8},
                             {"ww", 8},
                             {"out_channels", 768},
                             {"concat_with_latent_channels", 16},
                             {"total_concat_channels", 784}};
    data["schedule"] = schedule;
    return data;
}

class FlashvsrConfigTest : public testing::Test {
protected:
    void SetUp() override {
        const auto* test_info = testing::UnitTest::GetInstance()->current_test_info();
        ASSERT_NE(test_info, nullptr);
        m_root = std::filesystem::temp_directory_path() / "flashvsr_modeling_config_test" /
                 test_info->test_suite_name() / test_info->name();
        std::filesystem::create_directories(m_root);
    }

    void TearDown() override {
        std::error_code error;
        std::filesystem::remove_all(m_root, error);
    }

    void write(const std::filesystem::path& path, const std::string& value) const {
        std::ofstream stream(path);
        ASSERT_TRUE(stream.is_open());
        stream << value;
    }

    std::filesystem::path m_root;
};

TEST_F(FlashvsrConfigTest, ParsesRealCaptureModelDitAndLqProjInAndWindowAttention) {
    const auto data = nlohmann::json::parse(kRealConfigJson);
    const auto cfg = parse_flashvsr_config(data);

    EXPECT_EQ(cfg.dit.dim, 1536);
    EXPECT_EQ(cfg.dit.ffn_dim, 8960);
    EXPECT_EQ(cfg.dit.freq_dim, 256);
    EXPECT_EQ(cfg.dit.text_dim, 4096);
    EXPECT_EQ(cfg.dit.num_heads, 12);
    EXPECT_EQ(cfg.dit.num_layers, 30);
    EXPECT_FLOAT_EQ(cfg.dit.eps, 1e-6f);
    EXPECT_EQ(cfg.dit.patch_size, (std::vector<int32_t>{1, 2, 2}));
    EXPECT_EQ(cfg.dit.head_dim(), 128);

    EXPECT_EQ(cfg.lq_proj_in.in_dim, 3);
    EXPECT_EQ(cfg.lq_proj_in.out_dim, 1536);
    EXPECT_EQ(cfg.lq_proj_in.layer_num, 1);

    EXPECT_EQ(cfg.window_attention.win, (std::vector<int32_t>{2, 8, 8}));
    EXPECT_EQ(cfg.window_attention.block_tokens, 128);
    EXPECT_EQ(cfg.window_attention.local_range, 11);
    // Not present in `kRealConfigJson` -- defaults to "block_sparse", the production default (see
    // `FlashvsrWindowAttentionConfig::attention_mode`'s doc comment).
    EXPECT_EQ(cfg.window_attention.attention_mode, "block_sparse");

    EXPECT_TRUE(cfg.run.color_fix);
    EXPECT_EQ(cfg.run.color_fix_method, "adain");
    EXPECT_EQ(cfg.run.num_inference_steps, 1);
}

TEST_F(FlashvsrConfigTest, ParsesTcDecoderScheduleAndValidatesMemStateCount) {
    FlashvsrConfig cfg;
    const auto schedule = make_tiny_schedule_json(27, {5, 6, 7, 11, 12, 13, 17, 18, 19});
    parse_flashvsr_tcdecoder_schedule(schedule, cfg);

    EXPECT_EQ(cfg.tc_decoder.num_layers, 27);
    EXPECT_EQ(cfg.tc_decoder.frames_to_trim, 3);
    EXPECT_EQ(cfg.tc_decoder.mem_state_indices.size(), 9u);
    EXPECT_EQ(cfg.tc_decoder.pixel_shuffle_total_concat_channels, 784);

    EXPECT_NO_THROW(cfg.tc_decoder.validate());
}

TEST_F(FlashvsrConfigTest, RejectsScheduleMemStateCountMismatch) {
    FlashvsrConfig cfg;
    // 9 declared mem_state_indices, but only construct 8 ops with carries_mem_state=true.
    auto schedule = make_tiny_schedule_json(27, {5, 6, 7, 11, 12, 13, 17, 18});
    schedule["mem_state_indices"] = std::vector<int32_t>{5, 6, 7, 11, 12, 13, 17, 18, 19};
    parse_flashvsr_tcdecoder_schedule(schedule, cfg);

    EXPECT_THROW(cfg.tc_decoder.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, RejectsScheduleLengthMismatchWithNumLayers) {
    FlashvsrConfig cfg;
    auto schedule = make_tiny_schedule_json(27, {5});
    schedule["num_layers"] = 30;  // now disagrees with the actual 27-entry "schedule" array
    parse_flashvsr_tcdecoder_schedule(schedule, cfg);

    EXPECT_THROW(cfg.tc_decoder.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, ParsesAttentionModeFromWindowAttentionObject) {
    auto data = nlohmann::json::parse(kRealConfigJson);
    data["window_attention"]["attention_mode"] = "block_sparse";
    const auto cfg = parse_flashvsr_config(data);

    EXPECT_EQ(cfg.window_attention.attention_mode, "block_sparse");
    EXPECT_NO_THROW(cfg.window_attention.validate());
}

TEST_F(FlashvsrConfigTest, RejectsInvalidAttentionMode) {
    FlashvsrWindowAttentionConfig w;
    w.attention_mode = "loop_tiled";  // neither "dense" nor "block_sparse"
    EXPECT_THROW(w.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, ParsesBlockMaskBackendFromWindowAttentionObject) {
    auto data = nlohmann::json::parse(kRealConfigJson);
    data["window_attention"]["attention_mode"] = "block_sparse";
    data["window_attention"]["block_mask_backend"] = "host_f32";
    const auto cfg = parse_flashvsr_config(data);

    EXPECT_EQ(cfg.window_attention.block_mask_backend, "host_f32");
    EXPECT_NO_THROW(cfg.window_attention.validate());
}

TEST_F(FlashvsrConfigTest, BlockMaskBackendDefaultsToCmKernel) {
    const auto data = nlohmann::json::parse(kRealConfigJson);
    const auto cfg = parse_flashvsr_config(data);

    // Not present in `kRealConfigJson` -- defaults to "cm_kernel" (see `FlashvsrBlockMaskBackend`'s
    // doc comment).
    EXPECT_EQ(cfg.window_attention.block_mask_backend, "cm_kernel");
}

TEST_F(FlashvsrConfigTest, RejectsInvalidBlockMaskBackend) {
    FlashvsrWindowAttentionConfig w;
    w.block_mask_backend = "gpu_only";  // neither "cm_kernel" nor "host_f32"
    EXPECT_THROW(w.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, ParsesCachePrecisionFromWindowAttentionObject) {
    auto data = nlohmann::json::parse(kRealConfigJson);
    data["window_attention"]["attention_mode"] = "block_sparse";
    data["window_attention"]["cache_precision"] = "int8";
    const auto cfg = parse_flashvsr_config(data);

    EXPECT_EQ(cfg.window_attention.cache_precision, "int8");
    EXPECT_NO_THROW(cfg.window_attention.validate());
}

TEST_F(FlashvsrConfigTest, CachePrecisionDefaultsToFp16) {
    const auto data = nlohmann::json::parse(kRealConfigJson);
    const auto cfg = parse_flashvsr_config(data);

    // Not present in `kRealConfigJson` -- defaults to "fp16" (see `FlashvsrCachePrecision`'s doc
    // comment).
    EXPECT_EQ(cfg.window_attention.cache_precision, "fp16");
}

TEST_F(FlashvsrConfigTest, RejectsInvalidCachePrecision) {
    FlashvsrWindowAttentionConfig w;
    w.cache_precision = "fp8";  // neither "fp16" nor "int8"
    EXPECT_THROW(w.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, RejectsInt8CachePrecisionWithDenseAttentionMode) {
    FlashvsrWindowAttentionConfig w;
    // `attention_mode` is now pinned explicitly to "dense" (the struct default is "block_sparse" --
    // see `FlashvsrWindowAttentionConfig::attention_mode`'s doc comment) -- the Dense attention path
    // has no understanding of a packed-u8 cache.
    w.attention_mode = "dense";
    w.cache_precision = "int8";
    EXPECT_THROW(w.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, RejectsInt8CachePrecisionWithHostF32BlockMaskBackend) {
    FlashvsrWindowAttentionConfig w;
    w.attention_mode = "block_sparse";
    w.block_mask_backend = "host_f32";
    w.cache_precision = "int8";
    EXPECT_THROW(w.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, ParsesCacheQuantModesFromWindowAttentionObject) {
    auto data = nlohmann::json::parse(kRealConfigJson);
    data["window_attention"]["key_cache_quant_mode"] = "by_token";
    data["window_attention"]["value_cache_quant_mode"] = "by_token";
    const auto cfg = parse_flashvsr_config(data);

    EXPECT_EQ(cfg.window_attention.key_cache_quant_mode, "by_token");
    EXPECT_EQ(cfg.window_attention.value_cache_quant_mode, "by_token");
    EXPECT_NO_THROW(cfg.window_attention.validate());
}

TEST_F(FlashvsrConfigTest, CacheQuantModesDefaultToByChannelKeyByTokenValue) {
    const auto data = nlohmann::json::parse(kRealConfigJson);
    const auto cfg = parse_flashvsr_config(data);

    // Not present in `kRealConfigJson` -- key defaults to "by_channel", value defaults to "by_token"
    // (the value cache has no by-channel mode at the kernel level -- see
    // `FlashvsrWindowAttentionConfig`'s doc comment).
    EXPECT_EQ(cfg.window_attention.key_cache_quant_mode, "by_channel");
    EXPECT_EQ(cfg.window_attention.value_cache_quant_mode, "by_token");
}

TEST_F(FlashvsrConfigTest, RejectsInvalidKeyCacheQuantMode) {
    FlashvsrWindowAttentionConfig w;
    w.key_cache_quant_mode = "per_group";  // neither "by_token" nor "by_channel"
    EXPECT_THROW(w.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, RejectsInvalidValueCacheQuantMode) {
    FlashvsrWindowAttentionConfig w;
    w.value_cache_quant_mode = "per_group";  // neither "by_token" nor "by_channel"
    EXPECT_THROW(w.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, AcceptsByChannelKeyCacheQuantMode) {
    FlashvsrWindowAttentionConfig w;
    // "by_channel" is the key cache's default and only implemented alongside "by_token" -- see
    // `FlashvsrWindowAttentionConfig::validate()`.
    w.key_cache_quant_mode = "by_channel";
    EXPECT_NO_THROW(w.validate());
}

TEST_F(FlashvsrConfigTest, AcceptsByTokenKeyCacheQuantMode) {
    FlashvsrWindowAttentionConfig w;
    w.key_cache_quant_mode = "by_token";
    EXPECT_NO_THROW(w.validate());
}

TEST_F(FlashvsrConfigTest, RejectsByChannelValueCacheQuantMode) {
    FlashvsrWindowAttentionConfig w;
    w.value_cache_quant_mode = "by_channel";
    EXPECT_THROW(w.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, FfnTokenSplitsDefaultsToOne) {
    const auto data = nlohmann::json::parse(kRealConfigJson);
    const auto cfg = parse_flashvsr_config(data);

    // Not present in `kRealConfigJson` -- the unsplit FFN graph (see `FlashvsrDitConfig::ffn_token_splits`).
    EXPECT_EQ(cfg.dit.ffn_token_splits, 1);
    EXPECT_NO_THROW(cfg.dit.validate());
}

TEST_F(FlashvsrConfigTest, ParsesFfnTokenSplitsFromDitObject) {
    auto data = nlohmann::json::parse(kRealConfigJson);
    data["dit"]["ffn_token_splits"] = 4;
    const auto cfg = parse_flashvsr_config(data);

    EXPECT_EQ(cfg.dit.ffn_token_splits, 4);
    EXPECT_NO_THROW(cfg.dit.validate());
}

TEST_F(FlashvsrConfigTest, RejectsNonPositiveFfnTokenSplits) {
    FlashvsrConfig cfg;
    cfg.dit.ffn_token_splits = 0;
    EXPECT_THROW(cfg.dit.validate(), ov::Exception);
    cfg.dit.ffn_token_splits = -2;
    EXPECT_THROW(cfg.dit.validate(), ov::Exception);
    cfg.dit.ffn_token_splits = 1;
    EXPECT_NO_THROW(cfg.dit.validate());
}

TEST_F(FlashvsrConfigTest, RejectsInvalidDitDimNotDivisibleByHeads) {
    FlashvsrConfig cfg;
    cfg.dit.dim = 100;
    cfg.dit.num_heads = 12;  // 100 is not a multiple of 12
    EXPECT_THROW(cfg.dit.validate(), ov::Exception);
}

TEST_F(FlashvsrConfigTest, EndToEndParsesFromDiskModelDirectory) {
    write(m_root / "config.json", kRealConfigJson);
    const auto schedule = make_tiny_schedule_json(27, {5, 6, 7, 11, 12, 13, 17, 18, 19});
    write(m_root / "tcdecoder_layers.json", schedule.dump());

    const auto cfg = parse_flashvsr_configs(m_root);
    EXPECT_EQ(cfg.model_type, "flashvsr");
    EXPECT_EQ(cfg.dit.num_layers, 30);
    EXPECT_EQ(cfg.tc_decoder.num_layers, 27);
    EXPECT_EQ(cfg.tc_decoder.new_channels, (std::vector<int32_t>{512, 256, 128, 128}));
    EXPECT_EQ(cfg.tc_decoder.new_latent_channels, 784);
}

}  // namespace
