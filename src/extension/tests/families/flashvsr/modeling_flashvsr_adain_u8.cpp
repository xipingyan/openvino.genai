// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Streaming/quantizing form of the `adain` color fix (`flashvsr_adain_color_fix_to_u8`), gated
// against the whole-clip host port (`flashvsr_adain_color_fix`) as its golden reference.
//
// SCOPE NOTE (per the provider-author output contract's honesty requirement): this suite is FULLY
// self-contained -- no model bundle, no safetensors, no `$DATA` capture, hence no skip
// path. Every case synthesizes its own tensors.
//
// What is proven here is the ONE property the tc_decoder's memory optimization rests on: replacing
// "assemble every decoded chunk into one full-size f32 clip -> colour-fix the whole clip ->
// let `SaveVideoModule` quantize it to u8" with "colour-fix each chunk straight into a u8 clip"
// changes NOTHING about the bytes that reach the encoder. That is a BIT-EXACT claim, not a
// tolerance-bounded one, and the tests below assert it as such -- it holds because AdaIN's
// statistics are per-(frame, channel) over the spatial axes only (so chunking cannot perturb a
// reduction), and because the u8 mapping here is the same sequence of f32 operations
// `SaveVideoModule::pack_chw_float_strided_to_rgb_u8` applies.
//
// What is NOT proven here is the host port's own fidelity to `frames_pre_color_fix.py` -- that is
// established separately by `modeling_flashvsr_streaming_e2e.cpp`'s
// `AdainColorFixMatchesE2eFramesPostColorFixWithinTolerance`, which replays a real capture.
#include "families/flashvsr/runtime/flashvsr_streaming_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <openvino/openvino.hpp>
#include <random>
#include <vector>

namespace models = ov::pipeline::modeling::models;

namespace {

// The reference's own `clip_range=(-1, 1)`.
constexpr float kClipLo = -1.0f;
constexpr float kClipHi = 1.0f;

// Byte-for-byte transcription of `SaveVideoModule::pack_chw_float_strided_to_rgb_u8`'s
// `float_to_u8` lambda. Duplicated here ON PURPOSE rather than shared: this suite's whole job is to
// detect the two implementations drifting apart, which a shared helper would hide.
uint8_t save_video_float_to_u8(float val) {
    float f = val * 0.5f + 0.5f;
    f = std::max(0.0f, std::min(1.0f, f));
    return static_cast<uint8_t>(f * 255.0f + 0.5f);
}

ov::Tensor make_random(const ov::Shape& shape, uint32_t seed, float lo, float hi) {
    ov::Tensor tensor(ov::element::f32, shape);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    float* data = tensor.data<float>();
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        data[i] = dist(rng);
    }
    return tensor;
}

// The path being replaced, end to end: whole-clip f32 colour fix, then `SaveVideoModule`'s
// quantization. `style` may hold more frames than `content` -- only its leading prefix is read,
// exactly as the production caller relies on.
ov::Tensor reference_whole_clip_u8(const ov::Tensor& content, const ov::Tensor& style) {
    const ov::Tensor fixed = models::flashvsr_adain_color_fix(content, style, kClipLo, kClipHi);
    ov::Tensor out(ov::element::u8, fixed.get_shape());
    const float* src = fixed.data<float>();
    uint8_t* dst = out.data<uint8_t>();
    for (size_t i = 0; i < fixed.get_size(); ++i) {
        dst[i] = save_video_float_to_u8(src[i]);
    }
    return out;
}

// Copies `count` frames out of an NCTHW f32 tensor starting at `start`, mimicking one tc_decoder
// chunk being handed to the streaming kernel.
ov::Tensor slice_frames(const ov::Tensor& src, int64_t start, int64_t count) {
    const ov::Shape& s = src.get_shape();
    ov::Shape out_shape = s;
    out_shape[2] = static_cast<size_t>(count);
    ov::Tensor out(ov::element::f32, out_shape);
    const size_t hw = s[3] * s[4];
    const float* p = src.data<float>();
    float* q = out.data<float>();
    for (size_t ch = 0; ch < s[1]; ++ch) {
        const float* src_ch = p + (ch * s[2] + static_cast<size_t>(start)) * hw;
        float* dst_ch = q + ch * static_cast<size_t>(count) * hw;
        std::copy(src_ch, src_ch + static_cast<size_t>(count) * hw, dst_ch);
    }
    return out;
}

void expect_bit_identical(const ov::Tensor& actual, const ov::Tensor& expected) {
    ASSERT_EQ(actual.get_element_type(), ov::element::u8);
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    const uint8_t* pa = actual.data<uint8_t>();
    const uint8_t* pe = expected.data<uint8_t>();
    size_t mismatches = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < actual.get_size(); ++i) {
        if (pa[i] != pe[i]) {
            if (mismatches == 0) {
                first_bad = i;
            }
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0u) << "first mismatch at [" << first_bad << "]: actual " << static_cast<int>(pa[first_bad])
                              << " vs expected " << static_cast<int>(pe[first_bad]) << " (" << mismatches << " of "
                              << actual.get_size() << " elements differ)";
}

}  // namespace

// A single full-clip window must reproduce the old two-stage path exactly. This is the base case
// the chunked cases below build on: if it fails, the u8 mapping itself is wrong, not the chunking.
TEST(ModelingFlashvsrAdainU8Test, WholeClipWindowMatchesHostPortThenSaveVideoQuantization) {
    const ov::Shape shape{1, 3, 5, 8, 8};
    const ov::Tensor content = make_random(shape, 11u, -1.5f, 1.5f);
    const ov::Tensor style = make_random(shape, 22u, -0.8f, 0.9f);

    ov::Tensor actual(ov::element::u8, shape);
    models::flashvsr_adain_color_fix_to_u8(content, 0, style, 0, 5, actual, 0, kClipLo, kClipHi);

    expect_bit_identical(actual, reference_whole_clip_u8(content, style));
}

// THE load-bearing test: the tc_decoder's actual access pattern. The clip arrives as uneven chunks,
// the first of which has leading frames trimmed, and each chunk's kept frames are colour-matched
// against the ABSOLUTE `lq_video` window they land on. Bit-identical to the whole-clip path.
TEST(ModelingFlashvsrAdainU8Test, ChunkedApplicationIsBitIdenticalToWholeClip) {
    const ov::Shape clip_shape{1, 3, 9, 6, 7};
    const ov::Tensor full_content = make_random(clip_shape, 33u, -1.2f, 1.2f);
    // `style` deliberately holds MORE frames than the content clip, like the real `lq_video`.
    const ov::Tensor style = make_random(ov::Shape{1, 3, 14, 6, 7}, 44u, -1.0f, 1.0f);

    const ov::Tensor expected = reference_whole_clip_u8(full_content, style);

    // Chunk boundaries at 4 / 3 / 2 frames -- uneven on purpose, so an implementation that assumed a
    // uniform stride would break.
    const std::vector<int64_t> chunk_sizes{4, 3, 2};
    ov::Tensor actual(ov::element::u8, clip_shape);
    int64_t written = 0;
    for (const int64_t chunk_frames : chunk_sizes) {
        const ov::Tensor chunk = slice_frames(full_content, written, chunk_frames);
        models::flashvsr_adain_color_fix_to_u8(
            chunk, 0, style, written, chunk_frames, actual, written, kClipLo, kClipHi);
        written += chunk_frames;
    }
    ASSERT_EQ(written, 9);

    expect_bit_identical(actual, expected);
}

// The `call == 0` trim: the decoder's first chunk carries leading frames that must be dropped, so
// the kernel reads from `content_frame_offset > 0` while writing at `dst_frame_offset == 0`.
TEST(ModelingFlashvsrAdainU8Test, ContentFrameOffsetDropsLeadingFramesOfTheFirstChunk) {
    const ov::Shape chunk_shape{1, 3, 6, 5, 5};
    const ov::Tensor chunk = make_random(chunk_shape, 55u, -1.0f, 1.0f);
    const ov::Tensor style = make_random(ov::Shape{1, 3, 10, 5, 5}, 66u, -0.7f, 0.7f);
    constexpr int64_t kSkip = 2;
    constexpr int64_t kKept = 4;

    ov::Tensor actual(ov::element::u8, ov::Shape{1, 3, static_cast<size_t>(kKept), 5, 5});
    models::flashvsr_adain_color_fix_to_u8(chunk, kSkip, style, 0, kKept, actual, 0, kClipLo, kClipHi);

    // Same result as trimming the chunk first and colour-fixing the trimmed clip whole.
    expect_bit_identical(actual, reference_whole_clip_u8(slice_frames(chunk, kSkip, kKept), style));
}

// Writing into the MIDDLE of a destination must leave the surrounding frames untouched -- the
// property that lets the decoder pre-allocate one u8 clip and fill it chunk by chunk.
TEST(ModelingFlashvsrAdainU8Test, WritesOnlyTheTargetWindowOfTheDestination) {
    const ov::Shape dst_shape{1, 3, 7, 4, 4};
    const ov::Tensor content = make_random(ov::Shape{1, 3, 2, 4, 4}, 77u, -1.0f, 1.0f);
    const ov::Tensor style = make_random(ov::Shape{1, 3, 7, 4, 4}, 88u, -1.0f, 1.0f);

    ov::Tensor actual(ov::element::u8, dst_shape);
    uint8_t* raw = actual.data<uint8_t>();
    std::fill(raw, raw + actual.get_size(), static_cast<uint8_t>(0xAB));

    constexpr int64_t kDstOffset = 3;
    models::flashvsr_adain_color_fix_to_u8(content, 0, style, kDstOffset, 2, actual, kDstOffset, kClipLo, kClipHi);

    const size_t hw = dst_shape[3] * dst_shape[4];
    for (size_t ch = 0; ch < dst_shape[1]; ++ch) {
        for (size_t frame = 0; frame < dst_shape[2]; ++frame) {
            const bool in_window =
                frame >= static_cast<size_t>(kDstOffset) && frame < static_cast<size_t>(kDstOffset) + 2;
            if (in_window) {
                continue;
            }
            const uint8_t* plane = raw + (ch * dst_shape[2] + frame) * hw;
            for (size_t i = 0; i < hw; ++i) {
                ASSERT_EQ(plane[i], 0xAB) << "channel " << ch << " frame " << frame << " element " << i
                                          << " was overwritten outside the target window";
            }
        }
    }
}

// Values outside `[clip_lo, clip_hi]` must saturate to the u8 endpoints, not wrap around -- the
// clamp has to happen BEFORE the cast, which an unclamped implementation would get wrong only for
// extreme inputs like these.
TEST(ModelingFlashvsrAdainU8Test, OutOfRangeValuesSaturateToTheU8Endpoints) {
    const ov::Shape shape{1, 3, 2, 4, 4};
    // A wide-spread content against a narrow style produces heavily rescaled values that the clamp
    // must catch at both ends.
    const ov::Tensor content = make_random(shape, 99u, -20.0f, 20.0f);
    const ov::Tensor style = make_random(shape, 101u, -1.0f, 1.0f);

    ov::Tensor actual(ov::element::u8, shape);
    models::flashvsr_adain_color_fix_to_u8(content, 0, style, 0, 2, actual, 0, kClipLo, kClipHi);

    const ov::Tensor expected = reference_whole_clip_u8(content, style);
    expect_bit_identical(actual, expected);

    // Sanity: the case actually exercised saturation rather than passing vacuously.
    const uint8_t* p = actual.data<uint8_t>();
    bool saw_endpoint = false;
    for (size_t i = 0; i < actual.get_size(); ++i) {
        if (p[i] == 0u || p[i] == 255u) {
            saw_endpoint = true;
            break;
        }
    }
    EXPECT_TRUE(saw_endpoint) << "case did not reach a clamp endpoint; it no longer tests saturation";
}

// A window running past the end of any of the three tensors must fail loudly rather than corrupt
// memory -- this kernel writes through raw pointers, so the bounds check is the only guard.
TEST(ModelingFlashvsrAdainU8Test, RejectsOutOfRangeWindows) {
    const ov::Tensor content = make_random(ov::Shape{1, 3, 4, 4, 4}, 111u, -1.0f, 1.0f);
    const ov::Tensor style = make_random(ov::Shape{1, 3, 4, 4, 4}, 222u, -1.0f, 1.0f);
    ov::Tensor dst(ov::element::u8, ov::Shape{1, 3, 4, 4, 4});

    // Past the end of `content`.
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, 2, style, 0, 3, dst, 0, kClipLo, kClipHi),
                 ov::Exception);
    // Past the end of `style`.
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, 0, style, 3, 3, dst, 0, kClipLo, kClipHi),
                 ov::Exception);
    // Past the end of `dst`.
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, 0, style, 0, 3, dst, 2, kClipLo, kClipHi),
                 ov::Exception);
    // Negative offset.
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, -1, style, 0, 2, dst, 0, kClipLo, kClipHi),
                 ov::Exception);
    // Empty window.
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, 0, style, 0, 0, dst, 0, kClipLo, kClipHi),
                 ov::Exception);
}

// Element-type and geometry mismatches are caller bugs that would otherwise reinterpret memory.
TEST(ModelingFlashvsrAdainU8Test, RejectsMismatchedElementTypesAndGeometry) {
    const ov::Tensor content = make_random(ov::Shape{1, 3, 2, 4, 4}, 333u, -1.0f, 1.0f);
    const ov::Tensor style = make_random(ov::Shape{1, 3, 2, 4, 4}, 444u, -1.0f, 1.0f);

    // `dst` must be u8.
    ov::Tensor f32_dst(ov::element::f32, ov::Shape{1, 3, 2, 4, 4});
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, 0, style, 0, 2, f32_dst, 0, kClipLo, kClipHi),
                 ov::Exception);

    // Spatial dims must agree.
    ov::Tensor wrong_hw(ov::element::u8, ov::Shape{1, 3, 2, 5, 4});
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, 0, style, 0, 2, wrong_hw, 0, kClipLo, kClipHi),
                 ov::Exception);

    // Rank must be 5.
    ov::Tensor wrong_rank(ov::element::u8, ov::Shape{3, 2, 4, 4});
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, 0, style, 0, 2, wrong_rank, 0, kClipLo, kClipHi),
                 ov::Exception);

    // `style` spatial dims must match `content`.
    const ov::Tensor bad_style = make_random(ov::Shape{1, 3, 2, 4, 5}, 555u, -1.0f, 1.0f);
    ov::Tensor dst(ov::element::u8, ov::Shape{1, 3, 2, 4, 4});
    EXPECT_THROW(models::flashvsr_adain_color_fix_to_u8(content, 0, bad_style, 0, 2, dst, 0, kClipLo, kClipHi),
                 ov::Exception);
}
