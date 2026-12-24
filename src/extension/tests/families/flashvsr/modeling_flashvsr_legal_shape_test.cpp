// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Unit tests for the flashvsr family's
// shared legal-shape validation helper (`modeling_flashvsr_legal_shape.hpp`). Covers the happy path
// plus every rejected-illegal-shape rule from the plan's §6 phase-2 table, each asserting both that
// `ov::Exception` is thrown AND that the message names the offending axis (per the gate's "expected
// error message text" requirement) -- not just that *some* exception fires.

#include "families/flashvsr/runtime/modeling_flashvsr_legal_shape.hpp"

#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"

#include <gtest/gtest.h>
#include <openvino/core/except.hpp>
#include <string>
#include <vector>

namespace models = ov::pipeline::modeling::models;

namespace {

// Runs `validate_flashvsr_legal_shape(cfg, in)`, expecting it to throw `ov::Exception` whose
// message contains every string in `expected_substrings` (case-sensitive, exact substring match).
void expect_rejected(const models::FlashvsrConfig& cfg,
                     const models::FlashvsrLegalShapeInputs& in,
                     const std::vector<std::string>& expected_substrings) {
    bool threw = false;
    try {
        models::validate_flashvsr_legal_shape(cfg, in);
    } catch (const ov::Exception& e) {
        threw = true;
        const std::string what = e.what();
        for (const auto& expected : expected_substrings) {
            EXPECT_NE(what.find(expected), std::string::npos)
                << "expected error message to contain '" << expected << "', got: " << what;
        }
    }
    EXPECT_TRUE(threw) << "expected validate_flashvsr_legal_shape to throw ov::Exception, but it did not";
}

}  // namespace

// Default-constructed `FlashvsrConfig` already carries the real `dit.patch_size={1,2,2}` /
// `window_attention.win={2,8,8}` values (see `modeling_flashvsr_config.hpp`), so these tests don't
// need to parse `config/flashvsr_v1_1_tiny.json` -- the legal-shape contract is pure arithmetic
// over those config fields plus the caller-supplied dynamic-axis values.
TEST(ModelingFlashvsrLegalShapeTest, AcceptsValidTinyProfileShape) {
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.batch = 1;
    in.video_height = 128;
    in.video_width = 128;
    in.num_frames = 33;  // real tiny-profile clip length: process_total_num == 2
    in.latent_frames = 6;
    in.kv_len = 3;
    EXPECT_NO_THROW(models::validate_flashvsr_legal_shape(cfg, in));
}

TEST(ModelingFlashvsrLegalShapeTest, AcceptsLargerGeometryMultipleOf128) {
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.video_height = 256;
    in.video_width = 384;
    in.num_frames = 41;  // 41 % 4 == 1, process_total_num == (40/8)-2 == 3
    in.latent_frames = 2;
    in.kv_len = 3;
    EXPECT_NO_THROW(models::validate_flashvsr_legal_shape(cfg, in));
}

TEST(ModelingFlashvsrLegalShapeTest, AcceptsUnspecifiedOptionalAxesAsZero) {
    // A caller that only knows video_height/video_width at Parameter-construction time (e.g.
    // lq_proj_in's builder, before D4 threads num_frames/latent_frames/kv_len through) must not be
    // forced to also supply frame/kv_len axes it doesn't yet have.
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.video_height = 128;
    in.video_width = 128;
    EXPECT_NO_THROW(models::validate_flashvsr_legal_shape(cfg, in));
}

TEST(ModelingFlashvsrLegalShapeTest, RejectsBatchOtherThanOne) {
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.batch = 2;
    in.video_height = 128;
    in.video_width = 128;
    expect_rejected(cfg, in, {"batch", "2"});
}

TEST(ModelingFlashvsrLegalShapeTest, RejectsVideoHeightNotMultipleOf128) {
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.video_height = 100;
    in.video_width = 128;
    expect_rejected(cfg, in, {"video_height", "100"});
}

TEST(ModelingFlashvsrLegalShapeTest, RejectsVideoWidthNotMultipleOf128) {
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.video_height = 128;
    in.video_width = 200;
    expect_rejected(cfg, in, {"video_width", "200"});
}

TEST(ModelingFlashvsrLegalShapeTest, RejectsNumFramesNotCongruentOneModFour) {
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.video_height = 128;
    in.video_width = 128;
    in.num_frames = 32;  // 32 % 4 == 0, not 1
    expect_rejected(cfg, in, {"num_frames", "32"});
}

TEST(ModelingFlashvsrLegalShapeTest, RejectsNumFramesWithProcessTotalNumBelowOne) {
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.video_height = 128;
    in.video_width = 128;
    in.num_frames = 17;  // 17 % 4 == 1, but (17-1)//8-2 == -2 < 1
    expect_rejected(cfg, in, {"num_frames", "process_total_num"});
}

TEST(ModelingFlashvsrLegalShapeTest, RejectsLatentFramesOtherThanSixOrTwo) {
    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.video_height = 128;
    in.video_width = 128;
    in.latent_frames = 4;
    expect_rejected(cfg, in, {"latent_frames", "4"});
}

// The rejection is this PORT's, not the model's: upstream FlashVSR's KV cache is a dynamic
// `cat`+trim that runs at any positive `kv_len` (measured on the reference at 2/3/4) and treats it
// as a quality knob. Our fixed-capacity ring buffer implements exactly `flashvsr_required_kv_len()`
// == chunk-0 latent frames / temporal window, so every other value is rejected loudly here instead
// of silently attending never-written (or missing) cache slots at runtime.
TEST(ModelingFlashvsrLegalShapeTest, RejectsKvLenOtherThanThree) {
    models::FlashvsrConfig cfg;
    for (int64_t kv_len : {1, 2, 4, 5, 8}) {
        models::FlashvsrLegalShapeInputs in;
        in.video_height = 128;
        in.video_width = 128;
        in.kv_len = kv_len;
        expect_rejected(cfg, in, {"kv_len", std::to_string(kv_len)});
    }
}

// The accepted value is derived, not spelled: it must stay tied to the chunk schedule it comes
// from, so changing the schedule can never leave this rule silently stale.
TEST(ModelingFlashvsrLegalShapeTest, AcceptedKvLenIsDerivedFromTheChunkSchedule) {
    EXPECT_EQ(models::flashvsr_required_kv_len(), models::kFlashvsrChunk0LatentFrames / models::kFlashvsrWinF);
    EXPECT_EQ(models::flashvsr_required_kv_len(), 3);

    models::FlashvsrConfig cfg;
    models::FlashvsrLegalShapeInputs in;
    in.video_height = 128;
    in.video_width = 128;
    in.kv_len = models::flashvsr_required_kv_len();
    EXPECT_NO_THROW(models::validate_flashvsr_legal_shape(cfg, in));
}

TEST(ModelingFlashvsrLegalShapeTest, ProcessTotalNumMatchesTinyAndLargerProfiles) {
    EXPECT_EQ(models::flashvsr_process_total_num(33), 2);
    EXPECT_EQ(models::flashvsr_process_total_num(41), 3);
    EXPECT_EQ(models::flashvsr_process_total_num(49), 4);
}

TEST(ModelingFlashvsrLegalShapeTest, ProcessTotalNumRejectsNonPositiveFrameCount) {
    EXPECT_THROW(models::flashvsr_process_total_num(0), ov::Exception);
    EXPECT_THROW(models::flashvsr_process_total_num(-1), ov::Exception);
}
