// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// FlashVSR `tc_decoder` role + host AdaIN color-fix, wired into VAEDecoderModule. Drives the
// modeling SDK's `create_flashvsr_tc_decoder_model`-built "steady state" graph (already compiled by
// the converter -- see `denoiser_loop_module.hpp`'s bundle-layout doc
// comment) plus `flashvsr_adain_color_fix()`.
//
// STREAMING DECODE. The graph is built for a FIXED per-call latent chunk `T_chunk` (see
// `ovmx_model_convert`'s flashvsr exporter, fixed at 1 latent frame) and this class loops
// `total_latent_frames / T_chunk` times, carrying the decoder's mem state between calls in the
// graph's own stateful `Variable`s, instead of decoding the whole clip in one shot. Two reasons:
//
//  1. Memory. `FlashvsrTcDecoder::forward()` unrolls the 27-op schedule over `T` at GRAPH-BUILD
//     time, and after schedule index 19 there are no MemBlocks left, so the `4*T` tail branches at
//     full output resolution are pairwise UNREACHABLE in the graph. intel_gpu's
//     `oooq_memory_dependencies` pass forbids buffer sharing between mutually-unreachable nodes
//     (they might run concurrently on an out-of-order queue), so those branches get ZERO reuse and
//     device memory becomes a SUM over branches instead of a MAX over time. Measured on this
//     bundle: ~= 197 + 1386*T MB, i.e. 11.3 GB for the old one-shot T=8 versus ~1.6 GB at T=1.
//  2. Generality. `T` was the last build-time structural constant in the bundle, so the IR used to
//     have to be re-exported per video length. At T=1 one bundle serves any length.
//
// Splitting is numerically equivalent, not an approximation: `forward()`'s LIFO work-queue already
// finishes latent frame `t`'s ENTIRE subtree (both TGrow expansions included) before starting
// `t+1`, and `mem_current[slot] = item.value` is the only cross-branch edge, so N sequential
// `T_chunk=1` calls that carry the mem state visit the same ops in the same order with the same
// `past` values as one `T=N` call. Latency is likewise linear in `T` with a ~zero intercept
// (~= 101.6*T - 12 ms measured), so more, smaller calls cost nothing.
//
// The first call is NOT a separate graph: `forward()` uses `past = (*mem_in)[slot]` whenever
// `mem_in` is non-null, so an all-zero mem state reproduces the first-call graph's
// `item.value * 0.0f` exactly. The one thing the steady graph does not do is apply
// `frames_to_trim`; this class drops those leading frames on the host for chunk 0.
//
// The mem state is STATEFUL (`ReadValue`/`Assign` `Variable`s), not a Parameter/Result pair: it is
// produced and consumed entirely inside the decoder and never read by this class, so exposing it
// at the IR boundary only bought four full-size f32 copies per slot (host tensor, plugin input
// buffer, plugin output buffer, host read-back) -- ~1.4 GiB each at 1920x1152. `seed_mem_state`
// below is the only place this class touches it at all.
#pragma once

#include "families/flashvsr/runtime/modeling_flashvsr_time_gather.hpp"

#include "openvino/core/any.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "openvino/runtime/tensor.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ov::pipeline::flashvsr {

class FlashvsrTcDecoder {
public:
    // `expected_chunk_latent_frames`: 0 to accept whatever `tc_decoder.xml` was exported with;
    // otherwise the per-call latent chunk size the caller expects, asserted against the IR so a
    // stale bundle fails loudly at load time instead of silently changing the memory profile.
    // `target_video_height`/`target_video_width`: when both are > 0 the decoder is compiled static and FOLLOWS the
    // geometry: they are only the INITIAL resolution, `decode()` re-points the decoder at the resolution of the
    // `geometry` it is handed at the start of every clip (`latent_frame_offset == 0`) via
    // `ensure_video_resolution()`, and rejects a different one in the middle of a clip. (0, 0) keeps it fully
    // dynamic.
    FlashvsrTcDecoder(const std::filesystem::path& bundle_dir,
                      const std::string& device,
                      std::shared_ptr<ov::Core> core,
                      const ov::AnyMap& compile_properties = {},
                      int64_t expected_chunk_latent_frames = 0,
                      int64_t target_video_height = 0,
                      int64_t target_video_width = 0);

    FlashvsrTcDecoder(const FlashvsrTcDecoder&) = delete;
    FlashvsrTcDecoder& operator=(const FlashvsrTcDecoder&) = delete;

    /// The `(height, width)` the decoder is currently compiled for; `(0, 0)` means fully dynamic.
    std::pair<int64_t, int64_t> compiled_video_resolution() const {
        return {m_target_video_height, m_target_video_width};
    }

    /// Makes a static decoder match `video_height` x `video_width`: a no-op when it already does, otherwise
    /// the old model is released and a new one compiled. A fully dynamic decoder is left alone. Must not be
    /// called in the middle of a clip. Returns true when the decoder was recompiled.
    bool ensure_video_resolution(int64_t video_height, int64_t video_width);

    // `latents_total_cat`: DenoiserLoopModule's FlashvsrDenoiser::run() output, (1,16,T,h,w); `T`
    // must be a whole multiple of the IR's per-call chunk size.
    // `lq_video`: the SAME SOURCE-resolution u8 pixel video passed to the denoiser, (1,3,F,H,W);
    // `geometry`: the companion `video_geometry` describing the upscale + centre crop each window
    // cut from it must go through. This method derives both the decoder's `cond` input
    // (replicate-padded to `4*T` frames, then sliced per chunk) and the color-fix `style` slice
    // ([:, :, :4T-3, ...]) from that clip, matching `_pipeline_driver.py`'s own two (deliberately
    // different) slices of the same tensor. Those two slices overlap exactly, so only ONE window is
    // actually cut per chunk and the style is read back out of it at an offset -- `lq_video` itself
    // is never dereferenced on the host here (see the `style_offset` derivation in the .cpp).
    //
    // The upscaling gather is compiled on the FIRST call rather than in the constructor, because
    // `geometry` arrives on an input port and the engine only populates those AFTER
    // `acquire_weights()` has run. It is a weightless graph, so this costs milliseconds once.
    //
    // Returns the final post-color-fix pixel-space frames, (1,3,4T-3,H,W), **u8, range [0,255]**,
    // RGB channels-first -- ready to hand to `SaveVideoModule` (whose u8 channels-first path is a
    // straight repack, no denormalization). The frames are assembled directly as u8, chunk by
    // chunk, so no full-size f32 clip is ever materialized; see the accumulation loop in the .cpp
    // for why that is numerically identical to the previous "assemble f32, then colour-fix the
    // whole clip, then let SaveVideoModule quantize" path.
    //
    // To compare against the Python reference, quantize the reference's f32 `[-1,1]` frames the
    // same way: `u8 = uint8(clamp(v * 0.5 + 0.5, 0, 1) * 255 + 0.5)`.
    //
    // `latent_frame_offset`: where `latents_total_cat` sits on the WHOLE clip's latent timeline.
    // 0 (the default) means "this call is the whole clip", i.e. exactly the previous behaviour.
    // A non-zero value decodes one chunk of a longer clip that earlier calls already started --
    // the form a LoopModule body uses, mirroring the reference's `LQ_pre_idx`/`LQ_cur_idx` walk.
    // In that mode this call:
    //   * does NOT zero the mem state (it IS the carried-over decoder state from the previous
    //     chunk, so zeroing it would restart the stream),
    //   * does NOT apply `frames_to_trim` (the reference's `trim_flag` is true only for the very
    //     first call after a `clean_mem()`),
    //   * places its `cond`/AdaIN-style windows at the global output frame `4*offset - 3`.
    // Chunks must therefore arrive in ascending order, starting with `latent_frame_offset == 0`.
    //
    // `on_frames` (optional) switches to STREAMING output: instead of assembling the clip, every
    // decoder call's kept frames are handed to the sink as a u8 `(1,3,F_call,H,W)` tensor (valid only
    // for the duration of the call), in order, and `decode()` returns an EMPTY tensor. The sink
    // returns `false` to stop: no further call is decoded. Host memory for the output is then one
    // call's frames rather than the whole clip. The delivered pixels are identical to the assembled
    // clip's, frame for frame.
    using FrameSink = std::function<bool(const ov::Tensor&)>;
    ov::Tensor decode(const ov::Tensor& latents_total_cat,
                      const ov::Tensor& lq_video,
                      const modeling::models::FlashvsrResizeGeometry& geometry,
                      int64_t latent_frame_offset = 0,
                      const FrameSink* on_frames = nullptr);

    // Per-call latent chunk size baked into the loaded IR.
    int64_t chunk_latent_frames() const { return m_chunk_latent_frames; }

private:
    friend struct FlashvsrTcDecoderStateTestAccess;

    // Reads, optionally reshapes (both dims > 0) and compiles `tc_decoder.xml` into `m_tc_decoder_req`.
    void load_decoder(const std::filesystem::path& bundle_dir,
                      const std::string& device,
                      std::shared_ptr<ov::Core> core,
                      const ov::AnyMap& compile_properties,
                      int64_t expected_chunk_latent_frames,
                      int64_t target_video_height,
                      int64_t target_video_width);

    // Resets static GPU mem-state Variables for device-side zero initialization, or seeds other
    // configurations with shaped zeros via `VariableState::set_state`. Called at the start of every
    // clip (`latent_frame_offset == 0`).
    //
    // In dynamic mode set_state() also supplies the real spatial dims: the IR declares them
    // `(1, C, ?, ?)` and its `ReadValue` initializers are 1x1 spatial PLACEHOLDERS, because a
    // `ShapeOf`-derived initializer would make the graph CPU-uncompilable (see
    // `create_flashvsr_tc_decoder_model`). Static Variables already carry their full shape.
    void seed_mem_state(int64_t latent_height, int64_t latent_width);

    ov::InferRequest m_tc_decoder_req;
    // Cuts each per-call `cond_video` window out of `lq_video` and upscales it to the geometry
    // `decode()` was handed. Replaces a host `memcpy` loop that had to dereference `lq_video`
    // (~3.2 GB at production resolutions, back when it was the already-upscaled clip) through a
    // host pointer; stateless, so one instance serves every call and every `decode()` with the
    // same geometry. Built lazily on the first `decode()` -- see that method's doc comment.
    //
    // On GPU, compiled in the decoder's remote context: the window stays device-resident when
    // bound to tc_decoder. A separate host copy is still needed for CPU AdaIN's style input;
    // non-GPU / unavailable-context devices retain the original host gather path.
    modeling::models::FlashvsrTimeGather m_cond_gather;
    bool m_remote_gather = false;
    // Device copy of `lq_video` for the remote gather. Uploaded when a clip starts and reused by
    // its continuation chunks, which pass the same whole-clip tensor (see `decode()`).
    ov::RemoteTensor m_remote_source;
    // The geometry `m_cond_gather` was compiled for, so a later `decode()` with a different one
    // rebuilds it instead of silently upscaling to the wrong size.
    modeling::models::FlashvsrResizeGeometry m_cond_geometry;
    // Kept so the lazily-built `m_cond_gather` can still be compiled after the constructor returns.
    std::shared_ptr<ov::Core> m_core;
    std::string m_device;
    ov::AnyMap m_compile_properties;
    int64_t m_chunk_latent_frames = 1;
    int64_t m_frames_to_trim = 0;
    int64_t m_target_video_height = 0;
    int64_t m_target_video_width = 0;
    // Everything `ensure_video_resolution()` needs to reload the decoder.
    std::filesystem::path m_bundle_dir;
    int64_t m_expected_chunk_latent_frames = 0;

    // Per-mem-slot channel count (from the mem-state `Variable`s' declared shapes) and spatial
    // scale relative to the latent grid (from the IR's rt_info -- the Variables' own H/W are
    // dynamic since D2).
    std::vector<int64_t> m_mem_channels;
    std::vector<int64_t> m_mem_spatial_scale;

    // The mem state itself lives in the infer request's `Variable`s, carried from one `infer()` to
    // the next by the graph's own `ReadValue`/`Assign` pair -- there is no host copy. These only
    // record WHICH geometry was last seeded, so a continuation chunk that does not match (or that
    // arrives before any clip started) is rejected instead of silently decoding from stale state.
    bool m_mem_seeded = false;
    int64_t m_mem_latent_height = 0;
    int64_t m_mem_latent_width = 0;
};

}  // namespace ov::pipeline::flashvsr
