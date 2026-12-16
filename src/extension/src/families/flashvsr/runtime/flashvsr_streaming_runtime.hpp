// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/visibility.hpp"

#include <cstdint>
#include <vector>

namespace ov {
class Tensor;
class InferRequest;
}  // namespace ov

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Full definition in `families/flashvsr/runtime/modeling_flashvsr_time_gather.hpp` -- forward
// declared here so this header keeps its no-`openvino.hpp` include budget (see the `ov::Tensor`/
// `ov::InferRequest` forward declarations above). Every caller that POPULATES
// `FlashvsrStreamingRequests::time_gather` must include that header anyway, since it has to
// construct the object.
class FlashvsrTimeGather;

// Host-side per-chunk streaming-loop runtime for the `flashvsr` family --
// a faithful, line-for-line port of `_pipeline_driver.py::run_streaming`'s inner loop (the
// `lq_proj_in`-warmup-then-2-per-step / `dit` f=6-then-f=2-with-carried-cache schedule), driving
// the SIX already-compiled `FlashvsrPipelineModels` graphs via ordinary `ov::InferRequest`
// set_tensor/get_tensor calls -- no new graph ops, no new weights: this is pure host sequencing +
// tensor bookkeeping (cache carry, per-layer LQ-latent concatenation) around graphs that are
// built and numerically validated in isolation elsewhere.
//
// SCOPE NOTE (this function's OWN scope, not the whole streaming loop): the streaming-CHUNK-COUNT
// (`process_total_num`) is genuinely N-generic -- derived from `lq_video`'s own
// frame axis (`process_total_num = (F-1)//8 - 2`, see `run_flashvsr_streaming_chunks`'s own doc
// comment), not hard-coded to the `tiny` profile's `F=33`/`process_total_num=2` case.
// Spatial resolution is equally generic:
// `base_h`/`base_w` (this function's `FlashvsrLocalBlockMaskShape` construction) and the
// `noise`/`x` latent spatial extent are now derived from `lq_video`'s own `H`/`W` axes
// (`base_h=H/128`, `base_w=W/128`, latent extent `H/8`x`W/8`), not hard-coded to the tiny profile's
// `1`/`16`.
//
// The `dit` role is now ONE compiled graph
// (`FlashvsrPipelineModels::dit`) with a dynamic frame-count axis and a per-layer `ReadValue`/
// `Assign` windowed-KV-cache `Variable`, instead of a separate `dit_first`(f=6)/`dit_stream`(f=2)
// pair. Every chunk of a run -- first AND steady-state -- is driven through the SAME single
// `ov::InferRequest` (`FlashvsrStreamingRequests::dit`): the cache auto-carries across `infer()`
// calls on that request, so there is nothing left for this host loop to copy/ping-pong/re-feed
// between chunks, and no `base_h*base_w==1` restriction (the old cache-tiling mismatch between
// `dit_first`'s and `dit_stream`'s independently-shaped Parameters cannot recur -- there is only one
// Variable, its shape derived the same way on both the write and the next read). A caller starting
// a NEW, unrelated streaming run must create a FRESH `InferRequest` from the compiled `dit` model
// (`ov::CompiledModel::create_infer_request()` -- cheap: the weights stay resident and shared on
// the `CompiledModel`, only per-request activation/state buffers are (re)allocated) so its cache
// Variables start from the graph's own explicit zero-length init subgraph, i.e. "first chunk".
//
// KNOWN DEVIATION on `noise` (deliberate -- see
// below): the reference's initial per-chunk `x` input is `pipe.generate_noise(..., seed=seed, device="cuda")`,
// i.e. `torch.Generator(device="cuda").manual_seed(seed)` + `torch.randn(...)` -- a CUDA-Philox
// RNG stream this function does NOT reproduce bit-for-bit (no such port exists here, and $DATA
// does not persist the raw noise tensor anywhere -- only post-subtraction `latents_chunk_*`/
// `latents_total_cat` outputs are captured, which cannot be inverted back to the noise that
// produced them). Callers wanting a golden-numeric match against `$DATA/golden/tiny/05_e2e`'s
// `latents_total_cat` must supply that exact noise tensor themselves (e.g. a future capture that
// persists it); with host-generated noise, this function is verified structurally (shapes,
// finiteness, correct cache/LQ-latent wiring across the two chunks) but not numerically against
// golden latents -- see `modeling_flashvsr_streaming_e2e.cpp`'s own scope note for how the
// still-verifiable pieces (tc_decoder + color-fix) ARE checked end-to-end numerically instead.
struct OV_PIPELINE_MODELING_API FlashvsrStreamingRequests {
    // ONE request for the whole run: the conv2 cache is `ReadValue`/`Assign` state inside the
    // single `lq_proj_in` graph (the `lq_proj_in_warmup` graph and both `cache_conv*` port pairs
    // are gone -- see `FlashvsrLqProjIn`'s class comment). Must be freshly created per independent
    // streaming run, same contract as `dit` below.
    ov::InferRequest* lq_proj_in = nullptr;
    // ONE request for every chunk of the run (first AND steady-state) -- see this file's header
    // comment. Must be freshly created (via the compiled `dit` model's `create_infer_request()`) for
    // each independent streaming run, so its cache `Variable`s start empty.
    ov::InferRequest* dit = nullptr;
    // REQUIRED. The compiled clamped-temporal-gather graph used to carve every `lq_proj_in` source
    // window (and the priming window) out of `lq_video`. It replaces the host `memcpy` loop that
    // used to do this, which forced `lq_video.data<float>()` -- i.e. a HOST pointer for a tensor
    // that is ~3.2 GB at production resolutions and is meant to become device-resident. Unlike the
    // two requests above it carries NO state, so one instance may be shared across every chunk and
    // across independent runs; construct it with the SAME device/compile properties as
    // `lq_proj_in` so the window never crosses a device boundary between the two graphs.
    FlashvsrTimeGather* time_gather = nullptr;
};

// `lq_video`: `(1, 3, F, H, W)` raw LQ pixel video, `H`/`W` any legal (positive multiple of 128)
// resolution -- no `base_h*base_w` restriction on multi-chunk runs any more (see this file's header
// comment). `F` determines the streaming schedule's chunk count via the reference's own formula
// (`flashvsr_tiny.py:339`): `process_total_num = (F-1)//8 - 2` (must be `>= 1`; `F=33` is the `tiny`
// profile's `2`-chunk case, `F=41` gives `3`, `F=49` gives `4`, ...). `noise`: `(1, 16, f_total, H/8,
// W/8)` where `f_total = 4 + 2*process_total_num` (`8`, `16`, `16` for the tiny `F=33`/128x128 case)
// -- see KNOWN DEVIATION above for why this is caller-supplied, not generated here. The DiT block
// count is NOT a parameter: it is read off the compiled `dit` graph's own `cache_k.<i>` Variables
// (see `detect_num_dit_layers`'s doc comment in the `.cpp`), so it can never disagree with the
// bundle actually loaded.
//
// `sparse_ratio`/`local_range`: ONLY consumed when `reqs.dit` was compiled with
// `hparams.attention_mode == FlashvsrAttentionMode::BlockSparse` (auto-detected -- see the `.cpp`'s
// `dit_has_block_sparse_inputs`); a `Dense`-mode graph has no `FlashvsrDitIO::kLocalMask`/`kTopk`
// input, and these two parameters are simply ignored. Both are pure host-side runtime constants --
// the compiled graph never sees them, so a wrong value degrades quality (wrong topk/local-window
// bias) silently but cannot corrupt anything structurally, and there is no way to detect a mismatch
// from the graph alone.
//
// `kv_len`: consumed in EVERY mode (dense and block_sparse both carry the windowed KV cache), and
// unlike the two above, IS baked into the compiled `dit` graph at export time, as `DraftBlockMask`'s
// `num_slots` attribute (`create_flashvsr_dit_model`'s `num_slots = hparams.kv_len`), NOT the cache
// Parameter's shape any more. The caller-supplied `kv_len` against the graph's real capacity is
// cross-checked once, at bundle-load time, by `FlashvsrDenoiser`'s constructor
// (`dit_model_kv_num_slots`, `flashvsr.cpp`) -- not here.
//
// All three are REQUIRED -- deliberately no default arguments. They describe the exported bundle,
// so the only correct values are the ones in that bundle's own `config.json` `window_attention`
// object, which the caller must read (`DenoiserLoopModule_FlashVSR` does this via
// `FlashvsrDenoiser`'s constructor). Defaults here used to hardcode a second copy of
// `FlashvsrWindowAttentionConfig`'s `2.0`/`11`/`3`, which made a dropped argument compile silently.
//
// Returns `latents_total_cat`, `(1, 16, f_total, H/8, W/8)` -- the exact `dit`-role accumulated
// output the `tc_decoder` role's "first call" graph consumes as its `latents_chunk` input (see
// `modeling_flashvsr_tcdecoder.hpp`'s own `Golden` test for the `f_total=8`/128x128 pairing, already
// numerically validated against `$DATA/golden/tiny/05_e2e/e2e_tensors.safetensors`).
OV_PIPELINE_MODELING_API ov::Tensor run_flashvsr_streaming_chunks(const FlashvsrStreamingRequests& reqs,
                                                                  const ov::Tensor& lq_video,
                                                                  const ov::Tensor& noise,
                                                                  double sparse_ratio,
                                                                  int32_t local_range,
                                                                  int64_t kv_len);

// ---------------------------------------------------------------------------------------------
// Per-chunk entry point (the `for cur_process_idx in range(process_total_num)` loop body).
// ---------------------------------------------------------------------------------------------
//
// `run_flashvsr_streaming_chunks` above owns the whole clip in ONE call, which forces every chunk's
// latents to be accumulated and concatenated before anything downstream can start -- an O(total
// frames) f32 buffer. These three functions expose the SAME schedule one chunk at a time, so a
// caller (the pipeline's LoopModule body) can denoise chunk `i`, hand those latents straight to the
// decoder, and drop them before asking for chunk `i+1`.
//
// The reference's own loop (`flashvsr_tiny_long.py`'s `for cur_process_idx in tqdm(range(
// process_total_num))`) is exactly this shape: it decodes inside the chunk loop rather than
// accumulating `latents_total` first.
//
// `run_flashvsr_streaming_chunks` is now a thin wrapper that loops over
// `run_flashvsr_streaming_one_chunk` and concatenates -- the two paths are the same code, so they
// cannot drift (asserted bit-for-bit by `FlashvsrStreamingRuntimePerChunkTest`).

// Latent frames chunk `cur_process_idx` produces: 6 for chunk 0 (the `f=6` warm-up DiT call),
// 2 for every steady-state chunk. Mirrors the `f_chunk` the schedule feeds the `dit` graph.
OV_PIPELINE_MODELING_API int64_t flashvsr_chunk_latent_frames(int64_t cur_process_idx);

// Global latent-frame index at which chunk `cur_process_idx`'s output starts: 0, 6, 8, 10, ...
// (chunk 0 emits `[0,6)`, chunk 1 `[6,8)`, chunk 2 `[8,10)`, ...). Together with
// `flashvsr_chunk_latent_frames` this is also the window of `noise` the chunk consumes, which is
// why a chunk can be driven from the whole-clip `noise` tensor without the caller doing any index
// arithmetic of its own.
//
// Numerically identical to `rope_temporal_offset(cur_process_idx)` -- not a coincidence: the RoPE
// temporal offset IS this chunk's position on the latent time axis. Kept as its own name because
// the two are used for unrelated purposes (graph input vs. host-side slicing) and a future change
// to one must not silently redefine the other.
OV_PIPELINE_MODELING_API int64_t flashvsr_chunk_latent_offset(int64_t cur_process_idx);

// Runs ONE streaming chunk and returns just that chunk's latents,
// `(1, 16, flashvsr_chunk_latent_frames(cur_process_idx), H/8, W/8)`.
//
// `noise` is the WHOLE-clip noise tensor (same shape/contract as `run_flashvsr_streaming_chunks`'s),
// not a pre-sliced window: this function cuts `[flashvsr_chunk_latent_offset(i), +frames)` out of it
// itself, so the offset formula has exactly one definition. Callers must therefore keep the noise
// tensor alive across the whole run and must NOT try to regenerate it per chunk -- the tensor is
// filled in linear memory order, i.e. channel-major over the frame axis, so a chunk's frames are 16
// strided ranges of the RNG stream rather than a contiguous prefix, and a per-chunk RNG would
// produce different values.
//
// STATE: `reqs.lq_proj_in` and `reqs.dit` carry this run's cache `Variable`s, so the SAME two
// requests must be passed for every chunk of a run, in ascending `cur_process_idx` order starting
// at 0. `cur_process_idx == 0` additionally primes the `lq_proj_in` conv2 state; a caller starting
// a new, unrelated run must create fresh requests (see `FlashvsrStreamingRequests`).
// `sparse_ratio`/`local_range`/`kv_len` carry the same contract (and the same no-defaults rule) as
// `run_flashvsr_streaming_chunks`' -- see its doc comment above.
OV_PIPELINE_MODELING_API ov::Tensor run_flashvsr_streaming_one_chunk(const FlashvsrStreamingRequests& reqs,
                                                                     const ov::Tensor& lq_video,
                                                                     const ov::Tensor& noise,
                                                                     int64_t cur_process_idx,
                                                                     double sparse_ratio,
                                                                     int32_t local_range,
                                                                     int64_t kv_len);

// `frames_pre_color_fix.py::TorchColorCorrectorWavelet.forward(..., method="adain")`'s host-side
// port (`flashvsr_tiny.py::_adain`, `_calc_mean_std`). `content` is `(1, 3, T, H, W)` NCTHW;
// `style` must match it on N/C/H/W and hold AT LEAST `T` frames -- only its leading `T` frames are
// read, which lets a caller pass a longer source clip (the reference's own
// `LQ_video[:, :, :frames.shape[2]]` prefix) without slicing a full-size copy out of it first.
// The reference flattens `(B, C, f, H, W)` to `(B*f, C, H, W)` before computing per-(batch-row,
// channel) mean/std over the spatial `(H, W)` axes only -- i.e. each of the `T` frames gets its OWN
// independent mean/std pair, not one shared across the whole clip -- so this port loops over `t`
// directly rather than reshaping, with an identical numeric result. The reference's `chunk_size`
// parameter (a pure memory-saving knob for its own flatten-based implementation) has no effect on
// the output for the same reason and is intentionally not a parameter here. Output is clamped to
// `[clip_lo, clip_hi]` (matches `torch.clamp(out4, *clip_range)`, called with `clip_range=(-1, 1)`
// in the reference).
OV_PIPELINE_MODELING_API ov::Tensor flashvsr_adain_color_fix(const ov::Tensor& content,
                                                             const ov::Tensor& style,
                                                             float clip_lo = -1.0f,
                                                             float clip_hi = 1.0f);

// One temporal window of `flashvsr_adain_color_fix`, written straight into a u8 destination.
//
// WHY THIS EXISTS: the whole-clip `flashvsr_adain_color_fix` above allocates an f32 output the same
// size as `content`, so a caller that first assembles every decoded frame into one f32 buffer ends
// up holding TWO full-size f32 clips at once (2 x 3.1 GB at 1920x1152x117). Because the reference's
// AdaIN statistics are per-(frame, channel) over the spatial axes only, the transform is completely
// independent across frames -- so a streaming decoder can apply it to each chunk as it comes out and
// store the result as u8, never materializing a full-size f32 clip at all.
//
// Copies `frame_count` frames, taking `content[content_frame_offset ...]` as content,
// `style[style_frame_offset ...]` as style, and writing to `dst[dst_frame_offset ...]`.
// `content` and `style` are f32 NCTHW `(1, 3, *, H, W)`; `dst` is u8 NCTHW `(1, 3, T, H, W)` and
// must already be allocated.
//
// The u8 mapping is exactly what `SaveVideoModule`'s f32 input path applies, in the same order and
// the same precision (`float(v) * 0.5f + 0.5f`, clamp to `[0, 1]`, `* 255.0f + 0.5f`, truncate), so
// feeding `dst` to `SaveVideoModule` produces byte-identical video to feeding it the f32 clip that
// `flashvsr_adain_color_fix` would have returned.
OV_PIPELINE_MODELING_API void flashvsr_adain_color_fix_to_u8(const ov::Tensor& content,
                                                             int64_t content_frame_offset,
                                                             const ov::Tensor& style,
                                                             int64_t style_frame_offset,
                                                             int64_t frame_count,
                                                             ov::Tensor& dst,
                                                             int64_t dst_frame_offset,
                                                             float clip_lo = -1.0f,
                                                             float clip_hi = 1.0f);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
