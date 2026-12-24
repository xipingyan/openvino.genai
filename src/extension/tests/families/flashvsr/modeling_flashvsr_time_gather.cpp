// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// The standalone "clamped temporal gather" graph (`create_flashvsr_time_gather_model`) and its
// host-side index builder, checked against a LOCAL copy of the host `memcpy` implementation it
// replaces (`gather_frames_clamped` in `flashvsr_tc_decoder.cpp`, semantically identical to
// `slice_time_axis` in `flashvsr_streaming_runtime.cpp`).
//
// SCOPE NOTE: unlike the `Golden*` groups in the other `flashvsr` suites here, this file needs NO
// model bundle, NO safetensors and NO `$DATA` capture -- the graph carries no weights, so every
// case builds a synthetic ramp tensor, compiles on CPU and compares against the reference loop.
// It therefore always runs and has no skip path.
#include "families/flashvsr/runtime/modeling_flashvsr_time_gather.hpp"


#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <gtest/gtest.h>
#include <openvino/core/except.hpp>
#include <openvino/runtime/compiled_model.hpp>
#include <openvino/runtime/core.hpp>
#include <openvino/runtime/infer_request.hpp>
#include <openvino/runtime/remote_tensor.hpp>
#include <openvino/runtime/tensor.hpp>
#include <string>
#include <vector>

namespace models = ov::pipeline::modeling::models;

namespace {

// GOLDEN REFERENCE -- a verbatim local copy of the host implementation being replaced
// (`gather_frames_clamped`, `src/cpp/src/modules/generation/vae_decoder_module/models/
// flashvsr_tc_decoder.cpp`). Deliberately duplicated here rather than exported: its whole purpose
// is to be an INDEPENDENT second implementation of the semantics, so it must not be refactored to
// share code with the thing under test.
ov::Tensor gather_frames_clamped_reference(const ov::Tensor& src, int64_t start, int64_t count) {
    const auto shape = src.get_shape();
    OPENVINO_ASSERT(shape.size() == 5, "gather_frames_clamped_reference: expected NCTHW");
    OPENVINO_ASSERT(count > 0 && shape[2] > 0, "gather_frames_clamped_reference: empty window or empty source");
    const int64_t src_frames = static_cast<int64_t>(shape[2]);
    ov::Shape out_shape = shape;
    out_shape[2] = static_cast<size_t>(count);
    ov::Tensor out(src.get_element_type(), out_shape);
    const size_t frame_stride = shape[3] * shape[4];
    const float* s = src.data<float>();
    float* d = out.data<float>();
    for (size_t b = 0; b < shape[0]; ++b) {
        for (size_t c = 0; c < shape[1]; ++c) {
            const float* s_bc = s + (b * shape[1] + c) * static_cast<size_t>(src_frames) * frame_stride;
            float* d_bc = d + (b * out_shape[1] + c) * static_cast<size_t>(count) * frame_stride;
            for (int64_t i = 0; i < count; ++i) {
                const int64_t src_frame = std::min<int64_t>(std::max<int64_t>(start + i, 0), src_frames - 1);
                std::memcpy(d_bc + static_cast<size_t>(i) * frame_stride,
                            s_bc + static_cast<size_t>(src_frame) * frame_stride,
                            frame_stride * sizeof(float));
            }
        }
    }
    return out;
}

// A ramp whose value is the flat element index, so every (b, c, f, h, w) position holds a DISTINCT
// value: a wrong axis, a wrong frame or a transposed batch/channel all show up as a mismatch rather
// than aliasing onto an equal value. All sizes used here stay far below 2^24, so each value is
// exactly representable in f32 and the comparisons below can be bit-exact.
ov::Tensor make_ramp_video(size_t n, size_t c, size_t f, size_t h, size_t w) {
    ov::Tensor t(ov::element::f32, ov::Shape{n, c, f, h, w});
    float* data = t.data<float>();
    for (size_t i = 0; i < t.get_size(); ++i) {
        data[i] = static_cast<float>(i);
    }
    return t;
}

// Compiles the graph fresh per call (it is a single `Gather`, so this is cheap) and runs one
// window through it. The output is COPIED out: `get_output_tensor()` aliases request-owned memory
// that the next `infer()` may overwrite.
ov::Tensor infer_time_gather(const ov::Tensor& src, int64_t start, int64_t count) {
    const int64_t src_frames = static_cast<int64_t>(src.get_shape()[2]);
    auto model = models::create_flashvsr_time_gather_model();
    auto core = ov::Core();
    auto compiled = core.compile_model(model, "CPU");
    auto request = compiled.create_infer_request();
    request.set_tensor(models::FlashvsrTimeGatherIO::kVideo, src);
    request.set_tensor(models::FlashvsrTimeGatherIO::kFrameIndex,
                       models::make_clamped_frame_index_tensor(start, count, src_frames));
    request.infer();
    const ov::Tensor out = request.get_output_tensor(0);
    ov::Tensor copy(out.get_element_type(), out.get_shape());
    out.copy_to(copy);
    return copy;
}

// BIT-EXACT, not an `atol + rtol*|expected|` tolerance comparison -- and that is a deliberate
// tightening, not an oversight. Unlike the conv/matmul-bearing graphs in the sibling `flashvsr`
// suites (whose golden checks must tolerate reduction-order differences), this graph performs pure
// data movement: every output element is a byte-for-byte copy of some input element. Any
// difference at all therefore means frames were reordered, duplicated or clamped differently from
// the reference, never rounding -- so a tolerance here could only hide a real bug.
void expect_bit_exact(const ov::Tensor& actual, const ov::Tensor& expected) {
    ASSERT_EQ(actual.get_element_type(), expected.get_element_type());
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), expected.get_byte_size()));
}

// Asserts output frame `out_frame` is a byte-for-byte copy of source frame `src_frame`, for every
// (b, c). Used by the replicate-pad cases, where the interesting property is *which* source frame
// got duplicated, not merely that the whole tensor matches the reference.
void expect_frame_equals_source_frame(const ov::Tensor& actual,
                                      int64_t out_frame,
                                      const ov::Tensor& src,
                                      int64_t src_frame) {
    const auto a_shape = actual.get_shape();
    const auto s_shape = src.get_shape();
    ASSERT_EQ(a_shape[0], s_shape[0]);
    ASSERT_EQ(a_shape[1], s_shape[1]);
    const size_t frame_stride = s_shape[3] * s_shape[4];
    const float* a = actual.data<float>();
    const float* s = src.data<float>();
    for (size_t b = 0; b < s_shape[0]; ++b) {
        for (size_t c = 0; c < s_shape[1]; ++c) {
            const float* a_frame =
                a + (b * a_shape[1] + c) * a_shape[2] * frame_stride + static_cast<size_t>(out_frame) * frame_stride;
            const float* s_frame =
                s + (b * s_shape[1] + c) * s_shape[2] * frame_stride + static_cast<size_t>(src_frame) * frame_stride;
            EXPECT_EQ(0, std::memcmp(a_frame, s_frame, frame_stride * sizeof(float)))
                << "output frame " << out_frame << " != source frame " << src_frame << " at (b=" << b << ", c=" << c
                << ")";
        }
    }
}

}  // namespace

// ============================= Graph shape / naming contract =============================

TEST(FlashvsrTimeGatherTest, GraphIsFullyDynamicAndNamed) {
    auto model = models::create_flashvsr_time_gather_model();

    EXPECT_EQ("flashvsr_time_gather", model->get_friendly_name());
    ASSERT_EQ(2u, model->inputs().size());
    ASSERT_EQ(1u, model->outputs().size());

    const auto video = model->input(models::FlashvsrTimeGatherIO::kVideo);
    const auto& video_shape = video.get_partial_shape();
    EXPECT_EQ(ov::element::f32, video.get_element_type());
    ASSERT_TRUE(video_shape.rank().is_static());
    ASSERT_EQ(5, video_shape.rank().get_length());
    for (std::ptrdiff_t i = 0; i < 5; ++i) {
        EXPECT_TRUE(video_shape[i].is_dynamic()) << "video dim " << i << " must stay dynamic";
    }

    const auto frame_index = model->input(models::FlashvsrTimeGatherIO::kFrameIndex);
    EXPECT_EQ(ov::element::i64, frame_index.get_element_type());
    const auto& index_shape = frame_index.get_partial_shape();
    ASSERT_TRUE(index_shape.rank().is_static());
    ASSERT_EQ(1, index_shape.rank().get_length());
    EXPECT_TRUE(index_shape[0].is_dynamic());

    EXPECT_NO_THROW(model->output(models::FlashvsrTimeGatherIO::kVideoOut));
}

TEST(FlashvsrTimeGatherTest, GraphHonoursRequestedElementType) {
    auto model = models::create_flashvsr_time_gather_model(ov::element::f16);

    EXPECT_EQ(ov::element::f16, model->input(models::FlashvsrTimeGatherIO::kVideo).get_element_type());
    // The index Parameter stays i64 regardless of the data element type.
    EXPECT_EQ(ov::element::i64, model->input(models::FlashvsrTimeGatherIO::kFrameIndex).get_element_type());
    EXPECT_EQ(ov::element::f16, model->output(models::FlashvsrTimeGatherIO::kVideoOut).get_element_type());
}

// ============================= Case 1: in-range window =============================

TEST(FlashvsrTimeGatherTest, InRangeWindowMatchesHostReference) {
    const ov::Tensor src = make_ramp_video(1, 3, 9, 4, 5);
    const int64_t start = 2;
    const int64_t count = 4;

    const ov::Tensor actual = infer_time_gather(src, start, count);
    const ov::Tensor expected = gather_frames_clamped_reference(src, start, count);

    ASSERT_EQ((ov::Shape{1, 3, 4, 4, 5}), actual.get_shape());
    expect_bit_exact(actual, expected);
    // No clamping happened at all here, so this is also a plain contiguous slice `[2, 6)`.
    EXPECT_EQ(std::vector<int64_t>({2, 3, 4, 5}), models::make_clamped_frame_index(start, count, 9));
}

// ============================= Case 2: leading replicate pad =============================

// A window STRADDLING the clip start: the negative part replicates frame 0, the rest is a normal
// slice. This is the `PixelShuffle3d.forward` cond-video leading pad (`utils/TCDecoder.py`) and the
// reference's `mode='replicate'` temporal pad. Deliberately a *partially* negative window rather
// than the fully out-of-range one -- that degenerate case gets its own test below, and using it
// here too would leave the "mixed clamped/unclamped" path untested.
TEST(FlashvsrTimeGatherTest, NegativeStartReplicatesFirstFrame) {
    const ov::Tensor src = make_ramp_video(1, 3, 9, 4, 5);
    const int64_t start = -2;
    const int64_t count = 6;

    const ov::Tensor actual = infer_time_gather(src, start, count);
    expect_bit_exact(actual, gather_frames_clamped_reference(src, start, count));

    EXPECT_EQ(std::vector<int64_t>({0, 0, 0, 1, 2, 3}), models::make_clamped_frame_index(start, count, 9));
    expect_frame_equals_source_frame(actual, /*out_frame=*/0, src, /*src_frame=*/0);
    expect_frame_equals_source_frame(actual, /*out_frame=*/1, src, /*src_frame=*/0);
    expect_frame_equals_source_frame(actual, /*out_frame=*/2, src, /*src_frame=*/0);
    expect_frame_equals_source_frame(actual, /*out_frame=*/3, src, /*src_frame=*/1);
    expect_frame_equals_source_frame(actual, /*out_frame=*/5, src, /*src_frame=*/3);
}

// ============================= Case 3: trailing replicate =============================

TEST(FlashvsrTimeGatherTest, WindowPastEndReplicatesLastFrame) {
    const ov::Tensor src = make_ramp_video(1, 3, 9, 4, 5);
    const int64_t start = 7;
    const int64_t count = 5;

    const ov::Tensor actual = infer_time_gather(src, start, count);
    expect_bit_exact(actual, gather_frames_clamped_reference(src, start, count));

    EXPECT_EQ(std::vector<int64_t>({7, 8, 8, 8, 8}), models::make_clamped_frame_index(start, count, 9));
    expect_frame_equals_source_frame(actual, /*out_frame=*/0, src, /*src_frame=*/7);
    for (int64_t i = 1; i < count; ++i) {
        expect_frame_equals_source_frame(actual, /*out_frame=*/i, src, /*src_frame=*/8);
    }
}

// ============================= Case 4: fully out-of-range window =============================

// `prime_lq_proj_in`'s window: `[-kInputFrames, 0)`, i.e. entirely before the clip start. It is
// LEGAL (not an error) and must yield `count` copies of frame 0 -- that is what reproduces the
// reference's `first_frame.repeat(1, 1, 3, 1, 1)` prepend plus conv1's own replicate pad.
TEST(FlashvsrTimeGatherTest, FullyOutOfRangeWindowReplicatesFrameZero) {
    const ov::Tensor src = make_ramp_video(1, 3, 9, 4, 5);
    const int64_t count = 6;  // `FlashvsrLqProjIn::kInputFrames` at the shipping config.
    const int64_t start = -count;

    const ov::Tensor actual = infer_time_gather(src, start, count);
    expect_bit_exact(actual, gather_frames_clamped_reference(src, start, count));

    EXPECT_EQ(std::vector<int64_t>({0, 0, 0, 0, 0, 0}), models::make_clamped_frame_index(start, count, 9));
    for (int64_t i = 0; i < count; ++i) {
        expect_frame_equals_source_frame(actual, /*out_frame=*/i, src, /*src_frame=*/0);
    }
}

// ============================= Case 5: multi-channel (axis proof) =============================

// C=16 with a 9-frame source and a 4-frame window: if the `Gather` ran on axis 0 the output would
// be `(4, 16, 9, ...)`, and on axis 1 `(1, 4, 9, ...)` -- both caught by the shape assertion below,
// while the per-element comparison additionally catches a correct-shape/wrong-channel mix-up.
TEST(FlashvsrTimeGatherTest, MultiChannelGathersTemporalAxisOnly) {
    const ov::Tensor src = make_ramp_video(1, 16, 9, 3, 4);
    const int64_t start = 5;
    const int64_t count = 4;

    const ov::Tensor actual = infer_time_gather(src, start, count);

    ASSERT_EQ((ov::Shape{1, 16, 4, 3, 4}), actual.get_shape());
    expect_bit_exact(actual, gather_frames_clamped_reference(src, start, count));
    // Clamped tail on a wide-channel tensor: frames 5,6,7,8 are all in range here, so also check a
    // window that clamps, to prove the clamp is applied per-output-frame and not per-channel.
    const ov::Tensor clamped = infer_time_gather(src, /*start=*/-1, /*count=*/3);
    expect_bit_exact(clamped, gather_frames_clamped_reference(src, -1, 3));
    expect_frame_equals_source_frame(clamped, /*out_frame=*/0, src, /*src_frame=*/0);
    expect_frame_equals_source_frame(clamped, /*out_frame=*/2, src, /*src_frame=*/1);
}

// ============================= Case 6: index builder unit checks =============================

TEST(FlashvsrTimeGatherTest, MakeClampedFrameIndexClampsBothEnds) {
    EXPECT_EQ(std::vector<int64_t>({0, 1, 2}), models::make_clamped_frame_index(0, 3, 9));
    EXPECT_EQ(std::vector<int64_t>({0, 0, 0, 0}), models::make_clamped_frame_index(-10, 4, 9));
    EXPECT_EQ(std::vector<int64_t>({8, 8, 8}), models::make_clamped_frame_index(20, 3, 9));
    // Single-frame source: every index collapses onto frame 0, in both directions.
    EXPECT_EQ(std::vector<int64_t>({0, 0, 0}), models::make_clamped_frame_index(-1, 3, 1));
}

TEST(FlashvsrTimeGatherTest, MakeClampedFrameIndexRejectsEmptyWindowOrSource) {
    EXPECT_THROW(models::make_clamped_frame_index(0, 0, 9), ov::Exception);
    EXPECT_THROW(models::make_clamped_frame_index(0, -1, 9), ov::Exception);
    EXPECT_THROW(models::make_clamped_frame_index(0, 4, 0), ov::Exception);
    EXPECT_THROW(models::make_clamped_frame_index(0, 4, -3), ov::Exception);
    // The tensor wrapper must inherit the same preconditions (it delegates).
    EXPECT_THROW(models::make_clamped_frame_index_tensor(0, 0, 9), ov::Exception);
    EXPECT_THROW(models::make_clamped_frame_index_tensor(0, 4, 0), ov::Exception);
}

TEST(FlashvsrTimeGatherTest, MakeClampedFrameIndexTensorMatchesVector) {
    const std::vector<int64_t> expected = models::make_clamped_frame_index(-2, 6, 9);
    const ov::Tensor actual = models::make_clamped_frame_index_tensor(-2, 6, 9);

    ASSERT_EQ(ov::element::i64, actual.get_element_type());
    ASSERT_EQ((ov::Shape{6}), actual.get_shape());
    const int64_t* data = actual.data<int64_t>();
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], data[i]) << "index " << i;
    }
}

// ============================= Case 7: FlashvsrTimeGather runtime owner =============================
//
// The two REAL call sites (`flashvsr_streaming_runtime.cpp`'s `run_lq_proj_in_call` /
// `prime_lq_proj_in`, and `flashvsr_tc_decoder.cpp`'s `decode()` loop) each dropped their own host
// `memcpy` loop in favour of this class. The cases below are the regression gate for that swap:
// they replay the EXACT windows those sites request and compare bit-exactly against the local copy
// of the deleted loop above.

namespace {

// One shared gather for the cases below -- it is stateless by construction, and re-using it across
// windows of DIFFERENT lengths/shapes is itself part of the contract the production sites rely on
// (one instance per run, many windows). The `ov::Core` is a function-local static so it outlives
// every `FlashvsrTimeGather` this hands out (OpenVINO requires the Core to be destroyed last).
models::FlashvsrTimeGather make_cpu_gather() {
    static ov::Core core = ov::Core();
    return models::FlashvsrTimeGather(core, "CPU");
}

}  // namespace

TEST(FlashvsrTimeGatherTest, DefaultConstructedIsInvalidAndRejectsGather) {
    models::FlashvsrTimeGather gather;

    EXPECT_FALSE(gather.is_valid());
    const ov::Tensor src = make_ramp_video(1, 3, 9, 4, 5);
    EXPECT_THROW(gather.gather(src, 0, 2), ov::Exception);
}

TEST(FlashvsrTimeGatherTest, ConstructedIsValidAndRejectsBadInput) {
    models::FlashvsrTimeGather gather = make_cpu_gather();
    ASSERT_TRUE(gather.is_valid());

    const ov::Tensor rank4(ov::element::f32, ov::Shape{1, 3, 4, 5});
    EXPECT_THROW(gather.gather(rank4, 0, 2), ov::Exception);

    const ov::Tensor src = make_ramp_video(1, 3, 9, 4, 5);
    EXPECT_THROW(gather.gather(src, 0, 0), ov::Exception);
    EXPECT_THROW(gather.gather(src, 0, -1), ov::Exception);
}

// `run_lq_proj_in_call`'s window: `[clip_start - kCacheT, clip_start + 4)`, i.e. 6 frames with
// `kCacheT == 2`. Replayed for EVERY `clip_start` the tiny `F=33`/2-chunk schedule produces
// (`inner_idx*4 - 3` for chunk 0's six calls, `cur_process_idx*8 + 17 + inner_idx*4` for the
// steady-state pair), which spans the clamped leading window, the fully in-range middle and the
// clamped trailing window in one sweep.
TEST(FlashvsrTimeGatherTest, LqProjInWindowsMatchHostReference) {
    constexpr int64_t kCacheT = 2;
    constexpr int64_t kSrcFrames = 33;
    const ov::Tensor src = make_ramp_video(1, 3, kSrcFrames, 4, 5);
    models::FlashvsrTimeGather gather = make_cpu_gather();

    std::vector<int64_t> clip_starts;
    for (int64_t inner_idx = 1; inner_idx < 7; ++inner_idx) {
        clip_starts.push_back(inner_idx * 4 - 3);  // chunk 0: 1, 5, 9, 13, 17, 21.
    }
    for (int64_t inner_idx = 0; inner_idx < 2; ++inner_idx) {
        clip_starts.push_back(1 * 8 + 17 + inner_idx * 4);  // chunk 1: 25, 29.
    }

    for (const int64_t clip_start : clip_starts) {
        const int64_t start = clip_start - kCacheT;
        const int64_t count = kCacheT + 4;
        const ov::Tensor actual = gather.gather(src, start, count);
        ASSERT_EQ((ov::Shape{1, 3, 6, 4, 5}), actual.get_shape()) << "clip_start " << clip_start;
        expect_bit_exact(actual, gather_frames_clamped_reference(src, start, count));
    }
}

// `prime_lq_proj_in`'s window: `[-kInputFrames, 0)`, entirely before the clip start -> six copies
// of frame 0. Uses the SAME gather instance as a normal in-range window immediately afterwards, to
// prove the returned tensor is caller-owned and is NOT invalidated by the next call (the two
// production sites hold the first window alive across `set_tensor` + `infer`).
TEST(FlashvsrTimeGatherTest, PrimingWindowMatchesHostReferenceAndResultOutlivesNextGather) {
    constexpr int64_t kInputFrames = 6;
    const ov::Tensor src = make_ramp_video(1, 3, 33, 4, 5);
    models::FlashvsrTimeGather gather = make_cpu_gather();

    const ov::Tensor priming = gather.gather(src, -kInputFrames, kInputFrames);
    ASSERT_EQ((ov::Shape{1, 3, 6, 4, 5}), priming.get_shape());
    expect_bit_exact(priming, gather_frames_clamped_reference(src, -kInputFrames, kInputFrames));

    // Second, differently-shaped window through the same instance.
    const ov::Tensor next = gather.gather(src, 3, 4);
    expect_bit_exact(next, gather_frames_clamped_reference(src, 3, 4));
    // ... and the FIRST result must still hold its own data (no aliasing of request-owned memory).
    expect_bit_exact(priming, gather_frames_clamped_reference(src, -kInputFrames, kInputFrames));
    EXPECT_NE(priming.data(), next.data());
}

// `FlashvsrTcDecoder::decode()`'s per-call window: `[4*t0 - cond_pad, 4*t0 - cond_pad + 4*T_chunk)`
// with `cond_pad = (4 - (4*T - 3) % 4) % 4 == 3`. Replayed for the shipping `T_chunk == 1` schedule
// over a tiny `T == 8` clip, whose `cond_frames == 29` needs `F >= 29` source frames.
TEST(FlashvsrTimeGatherTest, TcDecoderCondWindowsMatchHostReference) {
    constexpr int64_t kTLatent = 8;
    constexpr int64_t kChunkLatentFrames = 1;
    const int64_t cond_frames = 4 * kTLatent - 3;
    const int64_t cond_pad = (4 - cond_frames % 4) % 4;
    const int64_t cond_per_chunk = 4 * kChunkLatentFrames;
    ASSERT_EQ(3, cond_pad);

    const ov::Tensor src = make_ramp_video(1, 3, static_cast<size_t>(cond_frames), 4, 5);
    models::FlashvsrTimeGather gather = make_cpu_gather();

    for (int64_t call = 0; call < kTLatent / kChunkLatentFrames; ++call) {
        const int64_t start = (call * kChunkLatentFrames) * 4 - cond_pad;
        const ov::Tensor actual = gather.gather(src, start, cond_per_chunk);
        ASSERT_EQ((ov::Shape{1, 3, 4, 4, 5}), actual.get_shape()) << "call " << call;
        expect_bit_exact(actual, gather_frames_clamped_reference(src, start, cond_per_chunk));
    }

    // A multi-latent-frame tc_decoder bundle (chunk 2; the FlashVSR exporter fixes it at 1) takes 8-frame windows; same
    // arithmetic, larger stride.
    models::FlashvsrTimeGather wide_gather = make_cpu_gather();
    for (int64_t call = 0; call < kTLatent / 2; ++call) {
        const int64_t start = (call * 2) * 4 - cond_pad;
        const ov::Tensor actual = wide_gather.gather(src, start, 8);
        ASSERT_EQ((ov::Shape{1, 3, 8, 4, 5}), actual.get_shape()) << "call " << call;
        expect_bit_exact(actual, gather_frames_clamped_reference(src, start, 8));
    }
}

TEST(FlashvsrTimeGatherTest, RemoteSourceWindowMatchesHostAndOutlivesNextGather) {
    auto core = ov::Core();
    const auto devices = core.get_available_devices();
    // A single-GPU host reports "GPU", a multi-GPU host "GPU.0", "GPU.1", ...
    if (std::none_of(
            devices.begin(), devices.end(), [](const std::string& device) { return device.rfind("GPU", 0) == 0; })) {
        // SKIP-REASON: env-dependent
        GTEST_SKIP() << "Remote gather requires GPU";
    }
    models::FlashvsrResizeGeometry geometry;
    geometry.up_h = geometry.out_h = 128;
    geometry.up_w = geometry.out_w = 128;
    auto compiled = core.compile_model(models::create_flashvsr_source_gather_model(geometry), "GPU");
    auto context = compiled.get_context();
    models::FlashvsrTimeGather remote(core, context, geometry);
    models::FlashvsrTimeGather host(core, "GPU", geometry);
    ov::Tensor src(ov::element::u8, ov::Shape{1, 3, 9, 128, 128});
    for (size_t i = 0; i < src.get_size(); ++i) {
        src.data<uint8_t>()[i] = static_cast<uint8_t>(i % 251);
    }
    ov::RemoteTensor uploaded = context.create_tensor(ov::element::u8, src.get_shape());
    uploaded.copy_from(src);

    const ov::Tensor first = remote.gather_remote(uploaded, -3, 4);
    ASSERT_TRUE(first.is<ov::RemoteTensor>());
    ov::Tensor first_host(ov::element::f32, first.get_shape());
    first.copy_to(first_host);
    const ov::Tensor expected = host.gather(src, -3, 4);
    expect_bit_exact(first_host, expected);

    const ov::Tensor second = remote.gather_remote(uploaded, 1, 4);
    ASSERT_TRUE(second.is<ov::RemoteTensor>());
    ov::Tensor second_host(ov::element::f32, second.get_shape());
    second.copy_to(second_host);
    expect_bit_exact(second_host, host.gather(src, 1, 4));
    ov::Tensor first_again(ov::element::f32, first.get_shape());
    first.copy_to(first_again);
    expect_bit_exact(first_again, expected);
}
