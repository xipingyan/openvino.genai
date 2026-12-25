// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Host-only checks of the FlashVSR runtime schedule helpers, the block grid / top-k derivation and the
// `video_geometry` port contract. Needs no model, device or data.

#include <gtest/gtest.h>

#include "families/flashvsr/runtime/flashvsr_streaming_runtime.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_legal_shape.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_rope.hpp"
#include "families/flashvsr/runtime/video_geometry.hpp"

#include <openvino/core/except.hpp>
#include <openvino/runtime/tensor.hpp>

namespace {

using namespace ov::pipeline::modeling::models;

TEST(FlashvsrRuntimeScheduleTest, ChunkLatentFramesAndOffsetsFollowTheReferenceSchedule) {
    EXPECT_EQ(flashvsr_chunk_latent_frames(0), 6);
    EXPECT_EQ(flashvsr_chunk_latent_frames(1), 2);
    EXPECT_EQ(flashvsr_chunk_latent_frames(7), 2);
    EXPECT_EQ(flashvsr_chunk_latent_offset(0), 0);
    EXPECT_EQ(flashvsr_chunk_latent_offset(1), 6);
    EXPECT_EQ(flashvsr_chunk_latent_offset(2), 8);
    EXPECT_EQ(flashvsr_chunk_latent_offset(3), 10);
    EXPECT_THROW(flashvsr_chunk_latent_frames(-1), ov::Exception);
    EXPECT_THROW(flashvsr_chunk_latent_offset(-1), ov::Exception);
}

TEST(FlashvsrRuntimeScheduleTest, LatentOffsetEqualsRopeTemporalOffset) {
    for (int64_t i = 0; i < 12; ++i) {
        EXPECT_EQ(flashvsr_chunk_latent_offset(i), rope_temporal_offset(i)) << "chunk " << i;
    }
    EXPECT_THROW(rope_temporal_offset(-1), ov::Exception);
}

TEST(FlashvsrRuntimeScheduleTest, RingBufferSlotsCycleThroughTheKvWindow) {
    constexpr int64_t kv_len = 3;
    const int64_t expected_write[] = {0, 0, 1, 2, 0, 1};
    for (int64_t i = 0; i < 6; ++i) {
        EXPECT_EQ(flashvsr_ring_buffer_write_slot(i, kv_len), expected_write[i]) << "chunk " << i;
        EXPECT_EQ(flashvsr_ring_buffer_valid_slots(i, kv_len), i == 0 ? 0 : kv_len) << "chunk " << i;
    }
    EXPECT_THROW(flashvsr_ring_buffer_write_slot(-1, kv_len), ov::Exception);
    EXPECT_THROW(flashvsr_ring_buffer_valid_slots(0, 0), ov::Exception);
}

TEST(FlashvsrRuntimeScheduleTest, RequiredKvLenIsChunk0GroupCount) {
    static_assert(flashvsr_required_kv_len() == 3);
    EXPECT_EQ(kFlashvsrBlockS, 128);
}

TEST(FlashvsrRuntimeScheduleTest, BlockGridFromPixelResolution) {
    const auto tiny = flashvsr_block_grid(128, 128);
    EXPECT_EQ(tiny.base_h, 1);
    EXPECT_EQ(tiny.base_w, 1);
    EXPECT_EQ(tiny.one_len, 1);

    const auto g768 = flashvsr_block_grid(768, 768);
    EXPECT_EQ(g768.base_h, 6);
    EXPECT_EQ(g768.base_w, 6);
    EXPECT_EQ(g768.one_len, 36);

    const auto wide = flashvsr_block_grid(1152, 1920);
    EXPECT_EQ(wide.base_h, 9);
    EXPECT_EQ(wide.base_w, 15);
    EXPECT_EQ(wide.one_len, 135);

    EXPECT_THROW(flashvsr_block_grid(0, 128), ov::Exception);
    EXPECT_THROW(flashvsr_block_grid(64, 64), ov::Exception);
}

TEST(FlashvsrRuntimeScheduleTest, ResolveTopkMatchesReferenceFormula) {
    // 768x768, sparse_ratio 2.0: one_len=36, square_num=1296, topk_ratio=3.3333 -> int(4320)-1 (reference capture: 4319).
    EXPECT_EQ(flashvsr_resolve_topk(2.0, 768, 768), 4319);
    // The result is clamped to at least 1.
    EXPECT_GE(flashvsr_resolve_topk(2.0, 128, 128), 1);
    EXPECT_THROW(flashvsr_resolve_topk(2.0, 0, 128), ov::Exception);
}

TEST(FlashvsrRuntimeScheduleTest, StreamingEntryPointsRejectIncompleteRequests) {
    FlashvsrStreamingRequests reqs;  // no lq_proj_in / dit / time_gather
    ov::Tensor lq(ov::element::f32, ov::Shape{1, 3, 33, 128, 128});
    ov::Tensor noise(ov::element::f32, ov::Shape{1, 16, 8, 16, 16});
    EXPECT_THROW(run_flashvsr_streaming_chunks(reqs, lq, noise, 2.0, 11, 3), ov::Exception);
    EXPECT_THROW(run_flashvsr_streaming_one_chunk(reqs, lq, noise, 0, 2.0, 11, 3), ov::Exception);
}

TEST(FlashvsrRuntimeScheduleTest, RopeTableCoversLongVideos) {
    EXPECT_EQ(kFlashvsrRopeTableRows, 1024);
    EXPECT_NO_THROW(check_rope_capacity(flashvsr_process_total_num(1033), kFlashvsrRopeTableRows));
    EXPECT_NO_THROW(check_rope_capacity(flashvsr_process_total_num(4104), kFlashvsrRopeTableRows));
    EXPECT_THROW(check_rope_capacity(flashvsr_process_total_num(4105), kFlashvsrRopeTableRows), ov::Exception);
    // Old 256-row bundles: 1032 frames is the last supported length.
    EXPECT_NO_THROW(check_rope_capacity(flashvsr_process_total_num(1032), 256));
    EXPECT_THROW(check_rope_capacity(flashvsr_process_total_num(1033), 256), ov::Exception);
    const int64_t last = flashvsr_process_total_num(4104) - 1;
    EXPECT_EQ(rope_temporal_offset(last) + flashvsr_chunk_latent_frames(last), kFlashvsrRopeTableRows);
}

TEST(FlashvsrVideoGeometryTest, ParsesAndDescribesThePortPayload) {
    const std::vector<int64_t> packed{256, 512, 4, 8, 248, 496};
    const auto g = ov::pipeline::flashvsr::parse_video_geometry(packed, "test");
    EXPECT_EQ(g.up_h, 256);
    EXPECT_EQ(g.up_w, 512);
    EXPECT_EQ(g.crop_top, 4);
    EXPECT_EQ(g.crop_left, 8);
    EXPECT_EQ(g.out_h, 248);
    EXPECT_EQ(g.out_w, 496);
    EXPECT_EQ(ov::pipeline::flashvsr::describe(g), "512x256 upscale, crop +8,4 -> 496x248");
}

TEST(FlashvsrVideoGeometryTest, RejectsMalformedPayloads) {
    EXPECT_THROW(ov::pipeline::flashvsr::parse_video_geometry({1, 2, 3}, "test"), ov::Exception);
    // Crop window runs past the upscaled image.
    EXPECT_THROW(ov::pipeline::flashvsr::parse_video_geometry({256, 512, 16, 8, 256, 496}, "test"), ov::Exception);
}

}  // namespace
