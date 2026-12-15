// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// See `flashvsr_streaming_runtime.hpp` for the full scope note / honesty note on why numeric
// golden-latents validation is out of scope here (no captured seed0 CUDA noise tensor in $DATA).
#include "families/flashvsr/runtime/flashvsr_streaming_runtime.hpp"

#include "engine/core/logger.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_dynamic_block_mask.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_legal_shape.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_lq_proj_in.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_rope.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_time_gather.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <openvino/core/except.hpp>
#include <openvino/runtime/compiled_model.hpp>
#include <openvino/runtime/infer_request.hpp>
#include <openvino/runtime/tensor.hpp>
#include <string>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

// The `(H, W)` the windows `time_gather` produces actually have -- which is NOT `lq_video`'s own
// `(H, W)` once the bicubic upscale lives inside the gather graph (`FlashvsrTimeGather::upscales()`,
// see `create_flashvsr_source_gather_model`): `lq_video` is then the SOURCE-resolution u8 clip and
// the gather is the only object that knows the target geometry.
//
// Falls back to `lq_video`'s own spatial dims for a plain gather, so a caller that still hands over
// an already-upscaled clip keeps working unchanged.
std::pair<int64_t, int64_t> target_hw(const FlashvsrTimeGather& time_gather, const ov::Shape& lq_shape) {
    if (time_gather.upscales()) {
        return {time_gather.geometry().out_h, time_gather.geometry().out_w};
    }
    return {static_cast<int64_t>(lq_shape[3]), static_cast<int64_t>(lq_shape[4])};
}

// Copies `[:, :, start:end, :, :]` out of a `(1, C, F, H, W)` tensor (channel-major NCTHW slice
// along the temporal axis) into a freshly-allocated tensor. Source frame indices are CLAMPED into
// `[0, F)`, so a window reaching before the clip start replicates frame 0 -- which is exactly the
// reference's `mode='replicate'` temporal padding.
//
// SCOPE (narrowed): this now serves ONLY the per-chunk `noise` windows below
// (`noise[0:6]` / `noise[4+2i : 6+2i]`), which are small LATENT-domain tensors this host loop
// generates and owns anyway. The `lq_video` windows it used to cut -- the `lq_proj_in` source and
// priming windows, i.e. the ones that dereference the multi-GB pixel video -- go through
// `FlashvsrStreamingRequests::time_gather` (the compiled `flashvsr_time_gather` graph) instead, so
// `lq_video` is never `.data<float>()`-ed here. Do NOT reintroduce it for pixel-domain tensors.
ov::Tensor slice_time_axis(const ov::Tensor& src, int64_t start, int64_t end) {
    const auto& shape = src.get_shape();
    OPENVINO_ASSERT(shape.size() == 5, "slice_time_axis: expected a 5D NCTHW tensor");
    const int64_t c = static_cast<int64_t>(shape[1]);
    const int64_t f = static_cast<int64_t>(shape[2]);
    const int64_t h = static_cast<int64_t>(shape[3]);
    const int64_t w = static_cast<int64_t>(shape[4]);
    // Every index is clamped into `[0, f)` below, so the only real requirements are a non-empty
    // window and a non-empty source.
    OPENVINO_ASSERT(start < end && f > 0, "slice_time_axis: empty slice or empty source");
    const int64_t new_f = end - start;
    ov::Tensor out(
        src.get_element_type(),
        ov::Shape{
            1, static_cast<size_t>(c), static_cast<size_t>(new_f), static_cast<size_t>(h), static_cast<size_t>(w)});
    const float* src_data = src.data<float>();
    float* dst_data = out.data<float>();
    const int64_t frame_stride = h * w;
    for (int64_t ch = 0; ch < c; ++ch) {
        const float* src_ch = src_data + ch * f * frame_stride;
        float* dst_ch = dst_data + ch * new_f * frame_stride;
        for (int64_t i = 0; i < new_f; ++i) {
            const int64_t src_frame = std::min<int64_t>(std::max<int64_t>(start + i, 0), f - 1);
            std::memcpy(dst_ch + i * frame_stride,
                        src_ch + src_frame * frame_stride,
                        static_cast<size_t>(frame_stride) * sizeof(float));
        }
    }
    return out;
}

// Builds an ROI view into `dest`'s token axis (axis=1) covering `[lo, lo+len)`, keeping the other
// two axes whole. `dest` is `(1, T, dim)`, so this range is a single contiguous byte span (axis 0
// is degenerate and axis 2 is taken whole) -- a plain offset+length view, not a strided one.
ov::Tensor token_roi(const ov::Tensor& dest, size_t lo, size_t len) {
    const auto& shape = dest.get_shape();
    return ov::Tensor(dest, ov::Coordinate{0, lo, 0}, ov::Coordinate{shape[0], lo + len, shape[2]});
}

// Elementwise `dst -= sub` into a freshly-allocated tensor, both `(1, C, F, H, W)` same shape.
ov::Tensor subtract(const ov::Tensor& a, const ov::Tensor& b) {
    OPENVINO_ASSERT(a.get_shape() == b.get_shape(), "subtract: shape mismatch");
    ov::Tensor out(a.get_element_type(), a.get_shape());
    const float* pa = a.data<float>();
    const float* pb = b.data<float>();
    float* pd = out.data<float>();
    for (size_t i = 0; i < a.get_size(); ++i) {
        pd[i] = pa[i] - pb[i];
    }
    return out;
}

ov::Tensor concat_time(const std::vector<ov::Tensor>& chunks) {
    OPENVINO_ASSERT(!chunks.empty(), "concat_time: no chunks");
    const auto& s0 = chunks[0].get_shape();
    size_t total_f = 0;
    for (const auto& t : chunks) {
        OPENVINO_ASSERT(t.get_shape()[0] == s0[0] && t.get_shape()[1] == s0[1] && t.get_shape()[3] == s0[3] &&
                            t.get_shape()[4] == s0[4],
                        "concat_time: shape mismatch (only time axis may differ)");
        total_f += t.get_shape()[2];
    }
    ov::Tensor out(chunks[0].get_element_type(), ov::Shape{s0[0], s0[1], total_f, s0[3], s0[4]});
    const size_t c = s0[1];
    const size_t h = s0[3];
    const size_t w = s0[4];
    const size_t hw = h * w;
    float* dst = out.data<float>();
    for (size_t ch = 0; ch < c; ++ch) {
        size_t f_offset = 0;
        for (const auto& t : chunks) {
            const size_t f = t.get_shape()[2];
            const float* src = t.data<float>() + ch * f * hw;
            std::memcpy(dst + ch * total_f * hw + f_offset * hw, src, f * hw * sizeof(float));
            f_offset += f;
        }
    }
    return out;
}

// Wraps one i64 value as the `[1]` tensor `FlashvsrDitIO::kTopk`/`kRopeTemporalOffset` expect.
ov::Tensor scalar_i64_tensor(int64_t value) {
    ov::Tensor t(ov::element::i64, ov::Shape{1});
    t.data<int64_t>()[0] = value;
    return t;
}

// Counts `dit`'s own `cache_k.<i>` Parameters, i.e. the REAL number of DiT blocks the compiled
// graph was built with. This is the ONLY source for the block count: the cache is addressed by
// Parameter name (`FlashvsrRingCacheManager`), so there is nothing for a caller to configure. The
// cache is a plain `ov::op::v0::Parameter` now (NOT an `ov::op::util::Variable` any more -- see
// `FlashvsrDitIO::kCacheKPrefix`'s doc comment), so this counts `get_compiled_model().inputs()`
// entries by name prefix instead of `query_state()`.
int32_t detect_num_dit_layers(ov::InferRequest& dit) {
    const std::string prefix = FlashvsrDitIO::kCacheKPrefix;
    int32_t count = 0;
    for (const auto& input : dit.get_compiled_model().inputs()) {
        for (const auto& name : input.get_names()) {
            if (name.rfind(prefix, 0) == 0) {
                ++count;
                break;
            }
        }
    }
    return count;
}

// NOTE: a `kv_len` cross-check against the compiled `dit` graph's REAL ring-buffer capacity lives
// in `FlashvsrDenoiser`'s constructor (`modules/generation/denoiser_loop_module/models/
// flashvsr.cpp`'s `dit_model_kv_num_slots`), which reads it off the uncompiled `ov::Model`'s
// `DraftBlockMask` op's `num_slots` attribute (`ov::Model::get_ordered_ops()`, a real compile-time
// constant -- NOT recoverable from `cache_k.0`'s Parameter shape any more, since that Parameter is
// declared in `BlockSparseAttention`'s own native `[1, Lk_cache, num_heads, head_dim]` layout with no
// leading "num_slots" axis left -- see `create_flashvsr_dit_model`'s doc comment) BEFORE compiling,
// rather than here off a runtime `ov::InferRequest`. This mirrors the old Variable scheme's own
// reasoning (a compile-time-constant value should come from a compile-time-static source).

// Whether the compiled `dit` graph has `FlashvsrDitIO::kLocalMask`/`kTopk` inputs -- present ONLY
// when it was built with `hparams.attention_mode == FlashvsrAttentionMode::BlockSparse` (see
// `create_flashvsr_dit_model`'s doc comment); a `Dense`-mode graph has neither.
bool dit_has_block_sparse_inputs(ov::InferRequest& dit) {
    for (const auto& input : dit.get_compiled_model().inputs()) {
        if (input.get_names().count(FlashvsrDitIO::kLocalMask) > 0) {
            return true;
        }
    }
    return false;
}

// Auto-detects which `FlashvsrBlockMaskBackend` a `BlockSparse`-mode compiled `dit` graph was built
// with (see `dit_has_block_sparse_inputs` -- only call this once that returns true), from
// `kLocalMask`'s own Parameter shape rank: `CmKernel`'s untiled mask is rank-2 (`[HW,HW]`),
// `HostF32`'s tiled mask is rank-4 (`[1,1,n_q_blocks,n_kv_blocks]`) -- see `create_flashvsr_dit_
// model`'s `kLocalMask` branch. Mirrors `dit_has_block_sparse_inputs`'s own introspect-the-compiled-
// graph pattern, so `run_flashvsr_streaming_chunks`'s public signature needs no new parameter.
FlashvsrBlockMaskBackend dit_block_mask_backend(ov::InferRequest& dit) {
    for (const auto& input : dit.get_compiled_model().inputs()) {
        if (input.get_names().count(FlashvsrDitIO::kLocalMask) > 0) {
            const auto rank = input.get_partial_shape().rank();
            OPENVINO_ASSERT(rank.is_static() && (rank.get_length() == 2 || rank.get_length() == 4),
                            "dit_block_mask_backend: kLocalMask must be rank 2 (cm_kernel) or rank 4 "
                            "(host_f32), got rank ",
                            rank);
            return rank.get_length() == 2 ? FlashvsrBlockMaskBackend::CmKernel : FlashvsrBlockMaskBackend::HostF32;
        }
    }
    OPENVINO_THROW("dit_block_mask_backend: dit has no kLocalMask input");
}

// Computes and sets this chunk's `FlashvsrDitIO::kLocalMask`/`kTopk` inputs (`BlockSparse`-mode
// graphs only -- see `dit_has_block_sparse_inputs`). `backend` selects which of the two
// `kLocalMask` contracts to fill (see `dit_block_mask_backend`'s doc comment). `CmKernel`'s
// `[HW,HW]` mask depends only on `base_h`/`base_w` (video resolution), NOT on the current chunk's
// `f_chunk`/`kv_len` -- `ov::op::internal::DraftBlockMask` does its own `qi % HW`/`kj % HW` tiling
// internally (see `make_flashvsr_local_block_mask_base_tensor`'s doc comment) -- so `chunk_index`/
// `f_chunk`/`kv_len` are unused in that branch (still passed uniformly by every call site below,
// since `HostF32`'s tiled mask genuinely needs them, recomputed and refilled every chunk exactly as
// the pre-`DraftBlockMask` scheme did).
void set_block_sparse_attention_inputs(ov::InferRequest& dit,
                                       FlashvsrBlockMaskBackend backend,
                                       int64_t chunk_index,
                                       int64_t f_chunk,
                                       const models::FlashvsrBlockGrid& grid,
                                       int64_t local_range,
                                       int64_t kv_len,
                                       int64_t topk) {
    if (backend == FlashvsrBlockMaskBackend::CmKernel) {
        auto local_mask = make_flashvsr_local_block_mask_base_tensor(grid.base_h, grid.base_w, local_range);
        dit.set_tensor(FlashvsrDitIO::kLocalMask, local_mask);
    } else {
        // `n_kv_blocks` mirrors `FlashvsrSelfAttention::forward_dynamic_fhw`'s `HostF32` branch, which
        // concatenates the ring-only history (`flashvsr_ring_buffer_valid_slots(chunk_index, kv_len)`
        // groups, read BEFORE this chunk's own write -- the dual-source scheme's `valid_slots`
        // meaning, NOT the old single-source "post-write total") with this chunk's own new "cur"
        // groups (`f_chunk / kFlashvsrWinF`) before building the pooled score/mask -- the KV range
        // this chunk's attention actually sees is the SUM of both, not `valid_slots` alone.
        const int64_t n_q_blocks = (f_chunk / models::kFlashvsrWinF) * grid.one_len;
        const int64_t ring_groups = models::flashvsr_ring_buffer_valid_slots(chunk_index, kv_len);
        const int64_t cur_groups = f_chunk / models::kFlashvsrWinF;
        const int64_t n_kv_blocks = (ring_groups + cur_groups) * grid.one_len;
        auto local_mask = make_flashvsr_local_block_mask_tensor(
            FlashvsrLocalBlockMaskShape{grid.base_h, grid.base_w, local_range, n_q_blocks, n_kv_blocks});
        dit.set_tensor(FlashvsrDitIO::kLocalMask, local_mask);
    }
    dit.set_tensor(FlashvsrDitIO::kTopk, scalar_i64_tensor(topk));
}

// Runs one `lq_proj_in` call over the `kInputFrames`-frame source window that ENDS the clip
// `[clip_start, clip_start+4)`, i.e. `lq_video[clip_start-2 : clip_start+4]` (leading out-of-range
// indices replicate frame 0). Returns a private copy of `lq_latents.0`.
//
// The conv2 cache is `ReadValue`/`Assign` state inside the graph now, so this carries nothing
// between calls -- every call of a run must simply go through the SAME `ov::InferRequest`.
ov::Tensor run_lq_proj_in_call(ov::InferRequest& req,
                               FlashvsrTimeGather& time_gather,
                               const ov::Tensor& lq_video,
                               int64_t clip_start) {
    // `[clip_start - kCacheT, clip_start + 4)`, expressed as (start, count) -- the gather graph's
    // own contract. Cut on the device holding `lq_video`, never through a host pointer.
    auto window = time_gather.gather(lq_video, clip_start - FlashvsrLqProjIn::kCacheT, FlashvsrLqProjIn::kCacheT + 4);
    req.set_tensor(FlashvsrLqProjInIO::kVideoClip, window);
    req.infer();
    auto cur = req.get_tensor(std::string(FlashvsrLqProjInIO::kLqLatentsPrefix) + "0");
    // `get_tensor` returns a view owned by the infer request's internal buffer, which will be
    // overwritten by the NEXT `infer()` call -- copy it out immediately (mirrors the Python
    // reference's own `.cat` producing a fresh tensor each time, not an aliasing view).
    ov::Tensor cur_copy(cur.get_element_type(), cur.get_shape());
    std::memcpy(cur_copy.data(), cur.data(), cur.get_byte_size());
    return cur_copy;
}

// Same call as `run_lq_proj_in_call`, but writes `lq_latents.0` DIRECTLY into `dest` (an ROI view
// into a caller-owned tensor, see `token_roi`) instead of the request's own internal output buffer.
// `dest`'s shape must equal the shape `req` would otherwise produce for this window -- true for
// every call in a schedule here because the gather always hands the graph a fixed-length
// (`kCacheT + 4`-frame) window regardless of `clip_start`, so the output token count is a function
// of window length alone, not of position. `infer()` throws if that ever stops holding.
void run_lq_proj_in_call_into(ov::InferRequest& req,
                              FlashvsrTimeGather& time_gather,
                              const ov::Tensor& lq_video,
                              int64_t clip_start,
                              const ov::Tensor& dest) {
    // Same window and the same reason for cutting it with the gather graph rather than a host
    // memcpy as in `run_lq_proj_in_call` above.
    auto window = time_gather.gather(lq_video, clip_start - FlashvsrLqProjIn::kCacheT, FlashvsrLqProjIn::kCacheT + 4);
    req.set_tensor(FlashvsrLqProjInIO::kVideoClip, window);
    req.set_tensor(std::string(FlashvsrLqProjInIO::kLqLatentsPrefix) + "0", dest);
    req.infer();
}

// Primes the `lq_proj_in` conv2 state, replacing the deleted `lq_proj_in_warmup` graph.
//
// Two steps, in order:
//  1. Seed the `kCacheConv2State` Variable with correctly-shaped zeros. The graph's own `ReadValue`
//     init is a `1x1`-spatial placeholder constant (`intel_cpu` rejects a `ShapeOf`-derived init --
//     see `create_flashvsr_lq_proj_in_model`), so the run's very first `infer()` must not fall back
//     to it.
//  2. Feed frame 0 repeated `kInputFrames` times. That reproduces `stream_forward`'s `clip_idx==0`
//     branch bit-exactly (its `first_frame.repeat(1,1,3,1,1)` prepend plus conv1's own 2-frame
//     replicate pad is six copies of frame 0 -- see `FlashvsrLqProjIn`'s class comment, reason 3),
//     leaving the state correctly primed. This call's `lq_latents` are meaningless (they are
//     computed from the zeros seeded in step 1, matching the reference's `return None`) and are
//     discarded.
void prime_lq_proj_in(ov::InferRequest& req, FlashvsrTimeGather& time_gather, const ov::Tensor& lq_video) {
    const auto [target_h, target_w] = target_hw(time_gather, lq_video.get_shape());
    const size_t h = static_cast<size_t>(target_h) / static_cast<size_t>(FlashvsrLqProjIn::kPixelShuffleHh);
    const size_t w = static_cast<size_t>(target_w) / static_cast<size_t>(FlashvsrLqProjIn::kPixelShuffleWw);
    ov::Tensor zero_state(ov::element::f32,
                          ov::Shape{1,
                                    static_cast<size_t>(FlashvsrLqProjIn::kHiddenDim1),
                                    static_cast<size_t>(FlashvsrLqProjIn::kCacheT),
                                    h,
                                    w});
    std::memset(zero_state.data(), 0, zero_state.get_byte_size());

    auto states = req.query_state();
    OPENVINO_ASSERT(states.size() == 1 && states[0].get_name() == FlashvsrLqProjInIO::kCacheConv2State,
                    "prime_lq_proj_in: the lq_proj_in graph must expose exactly one state Variable named '",
                    FlashvsrLqProjInIO::kCacheConv2State,
                    "'");
    states[0].set_state(zero_state);

    // A window ending at frame 0 with everything clamped: `[-kInputFrames, 0)` -> six copies of
    // frame 0.
    req.set_tensor(FlashvsrLqProjInIO::kVideoClip,
                   time_gather.gather(lq_video, -FlashvsrLqProjIn::kInputFrames, FlashvsrLqProjIn::kInputFrames));
    req.infer();
}

// Runs one "chunk 0" `lq_proj_in` schedule: 6 steady-state calls whose clips tile `lq_video[1:25)`,
// writing each call's `lq_latents.0` directly into its slot of one pre-allocated `(1, 6*T, dim)`
// tensor (`T` learned from the first call) instead of concatenating N one-at-a-time copies -- avoids
// both the per-call copy-out `run_lq_proj_in_call` would otherwise need and the O(N^2) copy volume
// the old accumulate-by-concat loop paid. Mirrors `run_streaming`'s `cur_process_idx == 0` branch's
// `inner_loop_num = 7` loop (its `inner_idx == 0` warm-up iteration is `prime_lq_proj_in` above,
// hoisted out because it is once-per-run, not once-per-chunk).
ov::Tensor run_lq_proj_in_first_chunk(const FlashvsrStreamingRequests& reqs, const ov::Tensor& lq_video) {
    constexpr int64_t kNumCalls = 6;
    auto first = run_lq_proj_in_call(*reqs.lq_proj_in, *reqs.time_gather, lq_video, 4 * 1 - 3);
    const auto& shape = first.get_shape();
    OPENVINO_ASSERT(shape.size() == 3, "run_lq_proj_in_first_chunk: expected a (1, T, dim) lq_latents.0 output");
    ov::Tensor lq_latents(first.get_element_type(), ov::Shape{shape[0], shape[1] * kNumCalls, shape[2]});
    std::memcpy(lq_latents.data(), first.data(), first.get_byte_size());
    for (int64_t inner_idx = 2; inner_idx <= kNumCalls; ++inner_idx) {
        auto dest = token_roi(lq_latents, static_cast<size_t>(inner_idx - 1) * shape[1], shape[1]);
        run_lq_proj_in_call_into(*reqs.lq_proj_in, *reqs.time_gather, lq_video, inner_idx * 4 - 3, dest);
    }
    return lq_latents;
}

// Runs one "steady state" `lq_proj_in` schedule (2 calls, `inner_loop_num = 2`), writing directly
// into a pre-allocated `(1, 2*T, dim)` tensor the same way `run_lq_proj_in_first_chunk` does. Mirrors
// `run_streaming`'s `cur_process_idx > 0` branch. The clips continue the SAME contiguous 4-frame
// march chunk 0 started (chunk 0 ends at `[21,25)`, this resumes at `[25,29)` for
// `cur_process_idx == 1`), which is what makes the 6-frame window a valid stand-in for the old
// `cache_conv1_in` across the chunk boundary too.
ov::Tensor run_lq_proj_in_steady_chunk(const FlashvsrStreamingRequests& reqs,
                                       const ov::Tensor& lq_video,
                                       int64_t cur_process_idx) {
    const int64_t base_clip_start = cur_process_idx * 8 + 17;
    auto first = run_lq_proj_in_call(*reqs.lq_proj_in, *reqs.time_gather, lq_video, base_clip_start);
    const auto& shape = first.get_shape();
    OPENVINO_ASSERT(shape.size() == 3, "run_lq_proj_in_steady_chunk: expected a (1, T, dim) lq_latents.0 output");
    ov::Tensor lq_latents(first.get_element_type(), ov::Shape{shape[0], shape[1] * 2, shape[2]});
    std::memcpy(lq_latents.data(), first.data(), first.get_byte_size());
    auto dest = token_roi(lq_latents, shape[1], shape[1]);
    run_lq_proj_in_call_into(*reqs.lq_proj_in, *reqs.time_gather, lq_video, base_clip_start + 4, dest);
    return lq_latents;
}

// Everything both public entry points have to agree on: the chunk count and the latent/block grid
// extents, all derived from `lq_video`'s own shape plus the gather's target geometry. Factored out
// so the whole-clip wrapper and the per-chunk call cannot drift in how they read the same inputs.
struct ChunkGeometry {
    int64_t num_frames = 0;
    int64_t video_height = 0;
    int64_t video_width = 0;
    int64_t process_total_num = 0;
    int64_t latent_h = 0;
    int64_t latent_w = 0;
    int64_t f_total = 0;
    // `base_h`/`base_w`/`one_len` -- derived by `models::flashvsr_block_grid()`, never re-spelled
    // here (see that function's doc comment for why the duplication was a hazard).
    models::FlashvsrBlockGrid grid;
};

// `fn` names the calling entry point so the existing diagnostics keep their original wording.
ChunkGeometry resolve_chunk_geometry(const FlashvsrStreamingRequests& reqs,
                                     const ov::Tensor& lq_video,
                                     const ov::Tensor& noise,
                                     const char* fn) {
    OPENVINO_ASSERT(reqs.lq_proj_in && reqs.dit, fn, ": lq_proj_in/dit are required");
    OPENVINO_ASSERT(reqs.time_gather && reqs.time_gather->is_valid(),
                    fn,
                    ": a constructed FlashvsrTimeGather is required (it cuts every lq_proj_in source window out of "
                    "lq_video)");

    // D4: `process_total_num` is derived from `lq_video`'s own frame axis, not hard-coded to the
    // tiny profile's `F=33`/`process_total_num=2` (`flashvsr_tiny.py:339`:
    // `process_total_num = (num_frames-1)//8 - 2`).
    // `video_height`/`video_width` are read off the gather's target
    // geometry too -- not hard-coded to the tiny profile's 128x128. The local-attention mask's
    // block-grid extent comes from `models::flashvsr_block_grid()`, the single shared definition the
    // graph builders use as well, and the `noise`/`x` latent spatial extent (`H/8`,`W/8`) is
    // re-derived here. There is no
    // `FlashvsrConfig` here (unlike `validate_flashvsr_legal_shape`'s call sites in
    // the `ovmx_model_convert` flashvsr exporter/graph builders), so D1's `size_multiple=128` rule is re-asserted
    // directly (matching `kSizeMultiple` in `modeling_flashvsr_legal_shape.cpp`) rather than default-constructing an
    // empty `FlashvsrConfig` just to satisfy that function's `window_attention.win`/`dit.patch_size` checks.
    ChunkGeometry g;
    const auto& lq_shape = lq_video.get_shape();
    OPENVINO_ASSERT(lq_shape.size() == 5 && lq_shape[0] == 1 && lq_shape[1] == 3, fn, ": lq_video must be (1,3,F,H,W)");
    g.num_frames = static_cast<int64_t>(lq_shape[2]);
    // NOT `lq_shape[3]`/`lq_shape[4]`: since the bicubic upscale moved into the gather graph,
    // `lq_video` carries SOURCE-resolution pixels and only `reqs.time_gather` knows what the
    // windows it produces will actually be sized at. `target_hw` collapses back to `lq_shape` for a
    // plain (non-upscaling) gather, so the pre-existing "already upscaled clip" wiring still works.
    const auto [video_height, video_width] = target_hw(*reqs.time_gather, lq_shape);
    g.video_height = video_height;
    g.video_width = video_width;
    OPENVINO_ASSERT(g.video_height > 0 && g.video_height % 128 == 0 && g.video_width > 0 && g.video_width % 128 == 0,
                    fn,
                    ": video_height/video_width must be positive multiples of 128 (D1 legal-shape contract's "
                    "size_multiple), got video_height=",
                    g.video_height,
                    ", video_width=",
                    g.video_width);
    g.process_total_num = flashvsr_process_total_num(g.num_frames);
    OPENVINO_ASSERT(g.process_total_num >= 1,
                    fn,
                    ": lq_video's frame count (",
                    g.num_frames,
                    ") yields process_total_num=",
                    g.process_total_num,
                    " < 1 (need F >= 25)");

    // `latent_h`/`latent_w`: the `noise`/`x` tensor's own pixel-like spatial extent
    // (`video_height/8`, `video_width/8`) -- `16`x`16` for the tiny profile.
    g.latent_h = g.video_height / 8;
    g.latent_w = g.video_width / 8;
    g.grid = models::flashvsr_block_grid(g.video_height, g.video_width);

    // `f_total`: the accumulated latent frame count across all chunks (`6` from chunk 0's `f=6` DiT
    // call, `2` from each of the `process_total_num-1` steady-state `f=2` calls) -- mirrors
    // `noise`'s own required shape (see the public doc comments).
    g.f_total = 4 + 2 * g.process_total_num;
    OPENVINO_ASSERT(noise.get_shape() == (ov::Shape{1,
                                                    16,
                                                    static_cast<size_t>(g.f_total),
                                                    static_cast<size_t>(g.latent_h),
                                                    static_cast<size_t>(g.latent_w)}),
                    fn,
                    ": noise must be (1,16,",
                    g.f_total,
                    ",",
                    g.latent_h,
                    ",",
                    g.latent_w,
                    ") for process_total_num=",
                    g.process_total_num,
                    ", video_height=",
                    g.video_height,
                    ", video_width=",
                    g.video_width);
    return g;
}

}  // namespace

int64_t flashvsr_chunk_latent_frames(int64_t cur_process_idx) {
    OPENVINO_ASSERT(cur_process_idx >= 0, "flashvsr_chunk_latent_frames: cur_process_idx must be >= 0");
    // Chunk 0 is the warm-up DiT call (`f=6`); every steady-state chunk advances the latent clock
    // by 2 (`f=2`). Both come from `modeling_flashvsr_dit.hpp` -- chunk 0's count also fixes the
    // ring buffer's only supported `kv_len` (see `flashvsr_required_kv_len`), so it must not be
    // re-spelled here.
    return cur_process_idx == 0 ? models::kFlashvsrChunk0LatentFrames : models::kFlashvsrSteadyLatentFrames;
}

int64_t flashvsr_chunk_latent_offset(int64_t cur_process_idx) {
    OPENVINO_ASSERT(cur_process_idx >= 0, "flashvsr_chunk_latent_offset: cur_process_idx must be >= 0");
    // 0, 6, 8, 10, ... -- chunk 0 emits `[0,6)`, chunk i>0 emits `[4+2i, 6+2i)`.
    return cur_process_idx == 0 ? 0
                                : (models::kFlashvsrChunk0LatentFrames - models::kFlashvsrSteadyLatentFrames) +
                                      models::kFlashvsrSteadyLatentFrames * cur_process_idx;
}

ov::Tensor run_flashvsr_streaming_one_chunk(const FlashvsrStreamingRequests& reqs,
                                            const ov::Tensor& lq_video,
                                            const ov::Tensor& noise,
                                            int64_t cur_process_idx,
                                            double sparse_ratio,
                                            int32_t local_range,
                                            int64_t kv_len) {
    constexpr const char* kFn = "run_flashvsr_streaming_one_chunk";
    const ChunkGeometry geom = resolve_chunk_geometry(reqs, lq_video, noise, kFn);
    OPENVINO_ASSERT(cur_process_idx >= 0 && cur_process_idx < geom.process_total_num,
                    kFn,
                    ": cur_process_idx must be in [0, ",
                    geom.process_total_num,
                    "), got ",
                    cur_process_idx);

    // The DiT block count comes from the compiled graph itself (`detect_num_dit_layers`); the cache
    // is `Parameter`+`RemoteTensor` state bound once by the caller via `FlashvsrRingCacheManager::
    // bind()`, which this host code never addresses directly, so there is nothing here for a caller
    // to get wrong.
    const int32_t detected_num_dit_layers = detect_num_dit_layers(*reqs.dit);
    OPENVINO_ASSERT(detected_num_dit_layers > 0, kFn, ": dit exposes no cache_k.<i> state");

    // Block-sparse-attention support (see `FlashvsrAttentionMode`'s doc comment): auto-detected from
    // the compiled graph's own inputs, not from a caller flag -- a `Dense`-mode `dit` has neither
    // `kLocalMask` nor `kTopk`, so `set_block_sparse_attention_inputs` is simply never called below.
    // `mask_backend` is likewise auto-detected (`dit_block_mask_backend`) -- see that function's doc
    // comment for why the `HostF32` backend genuinely needs `chunk_index`/`f_chunk` recomputed every
    // chunk while `CmKernel`'s mask stays chunk-invariant.
    const bool use_block_sparse_attention = dit_has_block_sparse_inputs(*reqs.dit);
    // `Dense`-mode `dit` graphs are reference/debug-only (see `FlashvsrAttentionMode`'s doc comment):
    // `FlashvsrSelfAttention::forward_dynamic_fhw`'s `Dense` branch has no ring-cache write-back, so
    // from chunk 1 onward it would silently read back the all-zero cache `FlashvsrRingCacheManager::
    // bind()` allocated instead of real cross-chunk history -- a correctness footgun, not a graceful
    // degradation. Reject it here rather than let it corrupt results quietly; single-chunk (`cur_
    // process_idx == 0`) use for numeric comparison against `BlockSparse` is unaffected.
    OPENVINO_ASSERT(use_block_sparse_attention || cur_process_idx == 0,
                    kFn,
                    ": attention_mode=Dense dit graph has no ring-cache write-back and cannot drive "
                    "multi-chunk streaming (cur_process_idx=",
                    cur_process_idx,
                    " > 0); Dense is reference/debug-only for single-chunk comparison against "
                    "BlockSparse.");
    const FlashvsrBlockMaskBackend mask_backend =
        use_block_sparse_attention ? dit_block_mask_backend(*reqs.dit) : FlashvsrBlockMaskBackend::CmKernel;
    const int64_t topk =
        use_block_sparse_attention ? flashvsr_resolve_topk(sparse_ratio, geom.video_height, geom.video_width) : 0;

    // Chunk 0 is the "first chunk" schedule (lq_proj_in priming + 6 steady calls, dit at f=6);
    // every later chunk is the steady-state schedule (2 lq_proj_in calls, dit at f=2).
    const bool is_warmup_chunk = (cur_process_idx == 0);
    const int64_t f_chunk = flashvsr_chunk_latent_frames(cur_process_idx);
    const int64_t latent_offset = flashvsr_chunk_latent_offset(cur_process_idx);

    if (is_warmup_chunk) {
        PIPELINE_INFO(" - Warmup-state: Processing chunk index: {%d/%d}",
                      static_cast<int>(cur_process_idx),
                      static_cast<int>(geom.process_total_num));
    } else {
        PIPELINE_INFO(" - Steady-state: Processing chunk index: {%d/%d}",
                      static_cast<int>(cur_process_idx),
                      static_cast<int>(geom.process_total_num));
    }

    // The RoPE temporal offset is a
    // runtime graph input (`FlashvsrDitIO::kRopeTemporalOffset`). The SAME `reqs.dit` request must
    // drive every chunk of a run -- its per-layer cache Parameters stay bound to the SAME
    // `RemoteTensor`s across `infer()` calls (via `FlashvsrRingCacheManager::bind()`, called once by
    // the caller before the first chunk), so there is nothing for this host code to copy/ping-pong
    // between chunks.
    reqs.dit->set_tensor(FlashvsrDitIO::kRopeTemporalOffset,
                         scalar_i64_tensor(models::rope_temporal_offset(cur_process_idx)));
    // Per-chunk ring-buffer bookkeeping,
    // fed the same way as `kRopeTemporalOffset` above (see `flashvsr_ring_buffer_write_slot`/
    // `flashvsr_ring_buffer_valid_slots`'s doc comment for why both are needed).
    reqs.dit->set_tensor(FlashvsrDitIO::kCacheWriteSlot,
                         scalar_i64_tensor(models::flashvsr_ring_buffer_write_slot(cur_process_idx, kv_len)));
    reqs.dit->set_tensor(FlashvsrDitIO::kCacheValidSlots,
                         scalar_i64_tensor(models::flashvsr_ring_buffer_valid_slots(cur_process_idx, kv_len)));

    // `reqs.lq_proj_in` is reused across every chunk for the same reason: its conv2 cache
    // `Variable` already holds the previous chunk's exit state, exactly as the reference's
    // `stream_forward` cache is one running state across the ENTIRE video, never reset per
    // `cur_process_idx`. The steady-state clips continue the same contiguous 4-frame march chunk 0
    // started (chunk 0 ends at `[21,25)`, chunk 1 resumes at `[25,29)`).
    ov::Tensor lq_latents;
    if (is_warmup_chunk) {
        prime_lq_proj_in(*reqs.lq_proj_in, *reqs.time_gather, lq_video);
        lq_latents = run_lq_proj_in_first_chunk(reqs, lq_video);
    } else {
        lq_latents = run_lq_proj_in_steady_chunk(reqs, lq_video, cur_process_idx);
    }

    auto cur_latents = slice_time_axis(noise, latent_offset, latent_offset + f_chunk);

    if (use_block_sparse_attention) {
        set_block_sparse_attention_inputs(
            *reqs.dit, mask_backend, cur_process_idx, f_chunk, geom.grid, local_range, kv_len, topk);
    }
    reqs.dit->set_tensor(FlashvsrDitIO::kX, cur_latents);
    reqs.dit->set_tensor(FlashvsrDitIO::kLqLatent0, lq_latents);
    reqs.dit->infer();
    auto noise_pred = reqs.dit->get_tensor(FlashvsrDitIO::kOut);
    auto chunk_out = subtract(cur_latents, noise_pred);

    return chunk_out;
}

ov::Tensor run_flashvsr_streaming_chunks(const FlashvsrStreamingRequests& reqs,
                                         const ov::Tensor& lq_video,
                                         const ov::Tensor& noise,
                                         double sparse_ratio,
                                         int32_t local_range,
                                         int64_t kv_len) {
    // Thin wrapper: the whole-clip path is literally "call the per-chunk path for every chunk and
    // concatenate", so the two can never disagree. Validate here too, with this function's own
    // name, so its diagnostics keep their original wording.
    const ChunkGeometry geom = resolve_chunk_geometry(reqs, lq_video, noise, "run_flashvsr_streaming_chunks");

    std::vector<ov::Tensor> chunk_outputs;
    chunk_outputs.reserve(static_cast<size_t>(geom.process_total_num));
    for (int64_t cur_process_idx = 0; cur_process_idx < geom.process_total_num; ++cur_process_idx) {
        chunk_outputs.push_back(run_flashvsr_streaming_one_chunk(
            reqs, lq_video, noise, cur_process_idx, sparse_ratio, local_range, kv_len));
    }

    return concat_time(chunk_outputs);
}

namespace {

// Per-(frame, channel) AdaIN statistics over one spatial plane. Shared by the whole-clip f32
// `flashvsr_adain_color_fix` and the streaming `flashvsr_adain_color_fix_to_u8` below so the two
// can never drift numerically: both accumulate in `double` exactly as the reference does.
struct AdainPlaneStats {
    double c_mean = 0.0;
    double c_std = 0.0;
    double s_mean = 0.0;
    double s_std = 0.0;
};

AdainPlaneStats adain_plane_stats(const float* content_plane, const float* style_plane, size_t hw) {
    constexpr double kEps = 1e-5;
    double c_mean = 0.0, s_mean = 0.0;
    for (size_t i = 0; i < hw; ++i) {
        c_mean += content_plane[i];
        s_mean += style_plane[i];
    }
    c_mean /= static_cast<double>(hw);
    s_mean /= static_cast<double>(hw);
    double c_var = 0.0, s_var = 0.0;
    for (size_t i = 0; i < hw; ++i) {
        const double cd = content_plane[i] - c_mean;
        const double sd = style_plane[i] - s_mean;
        c_var += cd * cd;
        s_var += sd * sd;
    }
    c_var /= static_cast<double>(hw);
    s_var /= static_cast<double>(hw);
    return AdainPlaneStats{c_mean, std::sqrt(c_var + kEps), s_mean, std::sqrt(s_var + kEps)};
}

// One element of the AdaIN transform, returning the SAME `float` the f32 path stores -- the u8 path
// then quantizes this value, so both paths agree bit-for-bit before quantization.
float adain_apply(float content_value, const AdainPlaneStats& stats, float clip_lo, float clip_hi) {
    double v = (static_cast<double>(content_value) - stats.c_mean) / stats.c_std * stats.s_std + stats.s_mean;
    v = std::min<double>(std::max<double>(v, clip_lo), clip_hi);
    return static_cast<float>(v);
}

// `[-1, 1]` -> `[0, 255]`. Deliberately identical, operation for operation and in f32 throughout, to
// `SaveVideoModule`'s `pack_chw_float_strided_to_rgb_u8::float_to_u8`, so a u8 clip produced here
// encodes to byte-identical video to the f32 clip it replaces.
uint8_t adain_unit_float_to_u8(float value) {
    float f = value * 0.5f + 0.5f;
    f = std::max(0.0f, std::min(1.0f, f));
    return static_cast<uint8_t>(f * 255.0f + 0.5f);
}

}  // namespace

ov::Tensor flashvsr_adain_color_fix(const ov::Tensor& content, const ov::Tensor& style, float clip_lo, float clip_hi) {
    const auto& shape = content.get_shape();
    const auto& style_shape = style.get_shape();
    OPENVINO_ASSERT(shape.size() == 5 && shape[0] == 1 && shape[1] == 3,
                    "flashvsr_adain_color_fix: expected (1, 3, T, H, W)");
    // `style` may be LONGER than `content` on the temporal axis -- only its leading `t` frames are
    // read (see the header's doc comment). That lets the tc_decoder hand over the whole `lq_video`
    // instead of materializing a full-size leading-frames copy of it.
    OPENVINO_ASSERT(style_shape.size() == 5 && style_shape[0] == shape[0] && style_shape[1] == shape[1] &&
                        style_shape[3] == shape[3] && style_shape[4] == shape[4] && style_shape[2] >= shape[2],
                    "flashvsr_adain_color_fix: style ",
                    style_shape,
                    " must match content ",
                    shape,
                    " on N/C/H/W and hold at least as many frames");
    const size_t c = shape[1];
    const size_t t = shape[2];
    const size_t style_t = style_shape[2];
    const size_t h = shape[3];
    const size_t w = shape[4];
    const size_t hw = h * w;

    ov::Tensor out(content.get_element_type(), shape);
    const float* pc = content.data<float>();
    const float* ps = style.data<float>();
    float* pd = out.data<float>();

    for (size_t frame = 0; frame < t; ++frame) {
        for (size_t ch = 0; ch < c; ++ch) {
            const float* content_plane = pc + (ch * t + frame) * hw;
            const float* style_plane = ps + (ch * style_t + frame) * hw;
            const AdainPlaneStats stats = adain_plane_stats(content_plane, style_plane, hw);

            float* dst_plane = pd + (ch * t + frame) * hw;
            for (size_t i = 0; i < hw; ++i) {
                dst_plane[i] = adain_apply(content_plane[i], stats, clip_lo, clip_hi);
            }
        }
    }
    return out;
}

void flashvsr_adain_color_fix_to_u8(const ov::Tensor& content,
                                    int64_t content_frame_offset,
                                    const ov::Tensor& style,
                                    int64_t style_frame_offset,
                                    int64_t frame_count,
                                    ov::Tensor& dst,
                                    int64_t dst_frame_offset,
                                    float clip_lo,
                                    float clip_hi) {
    const auto& shape = content.get_shape();
    const auto& style_shape = style.get_shape();
    const auto& dst_shape = dst.get_shape();
    OPENVINO_ASSERT(shape.size() == 5 && shape[0] == 1 && shape[1] == 3,
                    "flashvsr_adain_color_fix_to_u8: content must be (1, 3, *, H, W)");
    OPENVINO_ASSERT(style_shape.size() == 5 && style_shape[0] == 1 && style_shape[1] == 3 &&
                        style_shape[3] == shape[3] && style_shape[4] == shape[4],
                    "flashvsr_adain_color_fix_to_u8: style ",
                    style_shape,
                    " must match content ",
                    shape,
                    " on N/C/H/W");
    OPENVINO_ASSERT(dst_shape.size() == 5 && dst_shape[0] == 1 && dst_shape[1] == 3 && dst_shape[3] == shape[3] &&
                        dst_shape[4] == shape[4],
                    "flashvsr_adain_color_fix_to_u8: dst ",
                    dst_shape,
                    " must match content ",
                    shape,
                    " on N/C/H/W");
    OPENVINO_ASSERT(content.get_element_type() == ov::element::f32 && style.get_element_type() == ov::element::f32,
                    "flashvsr_adain_color_fix_to_u8: content and style must be f32");
    OPENVINO_ASSERT(dst.get_element_type() == ov::element::u8, "flashvsr_adain_color_fix_to_u8: dst must be u8");

    const int64_t content_t = static_cast<int64_t>(shape[2]);
    const int64_t style_t = static_cast<int64_t>(style_shape[2]);
    const int64_t dst_t = static_cast<int64_t>(dst_shape[2]);
    OPENVINO_ASSERT(frame_count > 0, "flashvsr_adain_color_fix_to_u8: frame_count must be positive");
    OPENVINO_ASSERT(content_frame_offset >= 0 && content_frame_offset + frame_count <= content_t &&
                        style_frame_offset >= 0 && style_frame_offset + frame_count <= style_t &&
                        dst_frame_offset >= 0 && dst_frame_offset + frame_count <= dst_t,
                    "flashvsr_adain_color_fix_to_u8: window [content +",
                    content_frame_offset,
                    ", style +",
                    style_frame_offset,
                    ", dst +",
                    dst_frame_offset,
                    "] x ",
                    frame_count,
                    " frames runs past one of the tensors (content T=",
                    content_t,
                    ", style T=",
                    style_t,
                    ", dst T=",
                    dst_t,
                    ")");

    const int64_t c = static_cast<int64_t>(shape[1]);
    const size_t hw = shape[3] * shape[4];
    const float* pc = content.data<float>();
    const float* ps = style.data<float>();
    uint8_t* pd = dst.data<uint8_t>();

    for (int64_t frame = 0; frame < frame_count; ++frame) {
        for (int64_t ch = 0; ch < c; ++ch) {
            const float* content_plane = pc + static_cast<size_t>(ch * content_t + content_frame_offset + frame) * hw;
            const float* style_plane = ps + static_cast<size_t>(ch * style_t + style_frame_offset + frame) * hw;
            const AdainPlaneStats stats = adain_plane_stats(content_plane, style_plane, hw);

            uint8_t* dst_plane = pd + static_cast<size_t>(ch * dst_t + dst_frame_offset + frame) * hw;
            for (size_t i = 0; i < hw; ++i) {
                dst_plane[i] = adain_unit_float_to_u8(adain_apply(content_plane[i], stats, clip_lo, clip_hi));
            }
        }
    }
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
