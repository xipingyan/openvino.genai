// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// FlashVSR strategy of the `DenoiserLoopModule` capability (model_type `flashvsr`): host-side driver, a thin wrapper
// around `ov::pipeline::modeling::models::run_flashvsr_streaming_chunks()` (the streaming schedule lives in
// `families/flashvsr/runtime/flashvsr_streaming_runtime.{hpp,cpp}`). `FlashvsrDenoiser` only owns the compiled
// models and the rope-table load, so it can be constructed once at `acquire_weights()` time and reused per request.
//
// Bundle layout expected under `model_path`:
//   <model_path>/lq_proj_in.xml(+.bin)
//   <model_path>/dit.xml(+.bin)
//   <model_path>/rope_freqs.f32.safetensors
//   <model_path>/config.json
#pragma once

#include "capabilities/capability.hpp"
#include "engine/schema/module_spec.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_time_gather.hpp"

#include "openvino/core/any.hpp"

#include "openvino/runtime/core.hpp"
#include "openvino/runtime/infer_request.hpp"
#include "openvino/runtime/tensor.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ov::pipeline::flashvsr {

class FlashvsrDenoiser {
public:
    // `sparse_ratio`/`local_range`/`kv_ratio` are NOT constructor parameters: they are structural
    // properties of the bundle, not caller preferences, so this constructor reads them off
    // `bundle_dir / config.json`'s own `window_attention` object (see
    // `FlashvsrWindowAttentionConfig` / `parse_flashvsr_config`) -- the SAME file the IR-export
    // tool wrote while building `dit.xml`. A missing/unparsable `config.json` is a hard error; it
    // deliberately does NOT fall back to defaults, because a silently-wrong `sparse_ratio` or
    // `local_range` degrades output quality with no other symptom.
    //
    // This mirrors how `attention_mode`/`block_mask_backend` -- the two neighbouring fields of the
    // very same `window_attention` object -- are already resolved from the bundle rather than from
    // the caller (`dit_has_block_sparse_inputs()` / `dit_block_mask_backend()` introspect the
    // compiled graph, see `flashvsr_streaming_runtime.cpp`).
    //
    // `kv_ratio` additionally gets a bundle-integrity cross-check: converted to
    // `kv_len = int(kv_ratio)`, it IS baked into the compiled `dit` graph's cache Variable shape at
    // export time, so this constructor compares it against the real compiled graph and throws
    // immediately when `config.json` and `dit.xml` disagree (a half-updated bundle), rather than
    // deferring to `run()` and silently corrupting the ring buffer.
    //
    // `target_video_height`/`target_video_width`: when both are > 0 (the target upscaled resolution is known
    // and fixed ahead of time -- e.g. from YAML config), `lq_proj_in`'s otherwise dynamic-H/W
    // `video_clip` input is reshaped to that concrete shape before compiling. A static-shape
    // Convolution lets the GPU plugin's `post_optimize_weights`/`propagate_constants` passes fold
    // conv1/conv2's weights into their optimal layout AT COMPILE TIME, replacing the original
    // constant outright -- versus a dynamic-shape conv, where the plugin defers kernel/layout
    // selection to the first `execute()` and keeps the reordered copy in a separate, non-pooled
    // `_reordered_weights_cache` for the network's whole lifetime, on top of the still-resident
    // original constant. Left at the default (0, 0), `lq_proj_in` stays fully dynamic, unchanged
    // from this class's original behavior (and still able to serve any resolution, just paying the
    // lazy runtime reorder + double-buffering cost to do so). With a non-zero
    // `target_video_height`/`target_video_width` the model is static and FOLLOWS the geometry: every `run()`
    // (and chunk 0 of `run_chunk()`) re-points `lq_proj_in` at the `video_geometry` it is given via
    // `ensure_video_resolution()`, recompiling only when the output resolution differs from the one currently
    // compiled; the values here are just the INITIAL resolution.
    FlashvsrDenoiser(const std::filesystem::path& bundle_dir,
                     const std::string& device,
                     std::shared_ptr<ov::Core> core,
                     const ov::AnyMap& compile_properties = {},
                     int64_t target_video_height = 0,
                     int64_t target_video_width = 0);

    FlashvsrDenoiser(const FlashvsrDenoiser&) = delete;
    FlashvsrDenoiser& operator=(const FlashvsrDenoiser&) = delete;

    /// The `(height, width)` `lq_proj_in` is currently compiled for; `(0, 0)` means fully dynamic.
    std::pair<int64_t, int64_t> compiled_video_resolution() const { return {m_lq_proj_in_height, m_lq_proj_in_width}; }

    /// Makes a static `lq_proj_in` match `video_height` x `video_width`: a no-op when it already does,
    /// otherwise the old model is released and a new one compiled. A fully dynamic `lq_proj_in` is left
    /// alone. Must not be called while a per-chunk run is in progress. Returns true when `lq_proj_in` was
    /// recompiled.
    bool ensure_video_resolution(int64_t video_height, int64_t video_width);

    // `lq_video`: `(1, 3, F, H, W)` u8 SOURCE-resolution pixel video as produced by
    // `VideoPreprocessModule`, F >= 33 for the `tiny` 2-chunk schedule (see
    // `run_flashvsr_streaming_chunks`'s own doc comment). `geometry`: that module's companion
    // `video_geometry` output -- the bicubic upscale + centre crop this call applies to each window
    // it cuts out of `lq_video`, which is what makes `lq_video` ~64x smaller than the upscaled clip
    // it replaces. `seed`: forwarded to the host noise draw -- see KNOWN DEVIATION below, this is NOT
    // the reference's CUDA-Philox stream.
    //
    // The upscaling gather is compiled on the FIRST call rather than in the constructor, because
    // `geometry` arrives on an input port and the engine only populates those AFTER
    // `acquire_weights()` has run (`IBaseModule::run_with_context()` calls `prepare_inputs()`
    // itself). It is a weightless graph, so this costs a few milliseconds once, not a model load.
    //
    // KNOWN DEVIATION (mirrors flashvsr_streaming_runtime.hpp's own, repeated here since this is the
    // production entry point a real pipeline run goes through): the reference draws its per-chunk
    // initial noise via `torch.Generator(device="cuda").manual_seed(seed)` + `torch.randn(...)`, a
    // CUDA-Philox RNG stream this repo does not reproduce bit-for-bit. `seed` here only seeds a
    // deterministic host `std::mt19937`/`std::normal_distribution<float>` draw of the same shape,
    // so results are reproducible run-to-run but will NOT numerically match the Python reference's
    // own `seed=0` run. Bit-exact validation against golden latents requires a future capture that
    // persists the reference's raw noise tensor) -- until then this is a structurally-correct,
    // non-golden-matching noise source. Tracked as a follow-up, not yet scheduled.
    ov::Tensor run(const ov::Tensor& lq_video, const modeling::models::FlashvsrResizeGeometry& geometry, uint32_t seed);
    ov::Tensor run(const ov::Tensor& lq_video, uint32_t seed);

    // Per-chunk form of `run()`, for a caller that drives the schedule one chunk at a time (the
    // pipeline's LoopModule body -- see `run_flashvsr_streaming_one_chunk`). Returns just this
    // chunk's latents, `(1, 16, flashvsr_chunk_latent_frames(cur_process_idx), H/8, W/8)`.
    //
    // `cur_process_idx == 0` STARTS a run: it creates the two `ov::InferRequest`s (so their cache
    // `Variable`s begin from the graph's zero init subgraph) and draws the whole-clip noise tensor
    // from `seed`. Every later index continues that same run and must arrive in ascending order
    // with no gaps -- violations throw rather than silently producing a discontinuous stream.
    //
    // WHY THE NOISE IS DRAWN ONCE AND KEPT: the draw fills `(1, 16, f_total, H/8, W/8)` in linear
    // memory order, i.e. channel-major over the frame axis, so chunk `i`'s frames are 16 strided
    // ranges of the `std::mt19937` stream rather than a contiguous prefix. Regenerating per chunk
    // would therefore NOT reproduce the whole-clip values. The tensor is O(total frames) but is by
    // far the smallest of the per-clip buffers; see `m_noise`.
    ov::Tensor run_chunk(const ov::Tensor& lq_video,
                         const modeling::models::FlashvsrResizeGeometry& geometry,
                         uint32_t seed,
                         int64_t cur_process_idx);

    // Streaming chunk count for `lq_video`'s frame axis -- `(F-1)/8 - 2`, the reference's own
    // `process_total_num`. Exposed so the owning module can publish `has_more_chunks` without
    // duplicating the formula.
    static int64_t process_total_num(const ov::Tensor& lq_video);

    // Drops the per-run state (`InferRequest`s + noise) so the next `run_chunk()` must start at
    // chunk 0 again.
    //
    // This is a MEMORY hook, not a correctness one: `run_chunk(0)` recreates all of that state
    // unconditionally, so a run that is never reset still restarts cleanly. The owning module calls
    // it right after the LAST chunk of a streaming run (`FlashvsrDenoiserLoop::run()`), where
    // it frees the dominant allocation of the per-chunk path -- the `dit` request's windowed KV ring
    // buffer, which is sized by the OUTPUT area and is several GB at production resolutions. Without
    // it that buffer would stay resident until the next run's chunk 0, because per-chunk mode turns
    // dynamic-weight offload off (see `supports_dynamic_weights()`).
    //
    // Also safe to call from a caller that abandons a run part-way; it is idempotent and a no-op on
    // an instance with no run in progress.
    void reset_stream_state();

private:
    // Reads, optionally reshapes (both dims > 0) and compiles `lq_proj_in` into `m_lq_proj_in_model`.
    void compile_lq_proj_in(int64_t target_video_height, int64_t target_video_width);
    // Reads/compiles `dit` and loads the rope table (the resolution-independent half of the bundle).
    void compile_dit_and_load_rope(float kv_ratio);

    // Builds/rebuilds `m_time_gather` for `geometry` if it is not already compiled for it.
    void ensure_time_gather(const modeling::models::FlashvsrResizeGeometry& geometry);

    // Draws the whole-clip `(1, 16, f_total, H/8, W/8)` noise tensor `seed` implies for this
    // `lq_video`/`geometry` pair. Deliberately ONE definition shared by `run()` and `run_chunk()`,
    // so the two paths cannot draw different noise for the same inputs.
    ov::Tensor make_noise(const ov::Tensor& lq_video,
                          const modeling::models::FlashvsrResizeGeometry& geometry,
                          uint32_t seed) const;

    std::shared_ptr<ov::Core> m_core;
    // All three come from `bundle_dir / config.json`'s `window_attention` object, read by the
    // constructor -- never from the caller or from the YAML.
    double m_sparse_ratio;
    int32_t m_local_range;
    // `kv_ratio` converted once here (mirrors `resolve_flashvsr_dit_hparams`'s own `int(kv_ratio)`
    // conversion, see `modeling_flashvsr_dit.cpp`) rather than every `run()` call.
    int64_t m_kv_len;
    ov::CompiledModel m_lq_proj_in_model;
    // What `m_lq_proj_in_model` was compiled for ((0, 0) == dynamic) and everything needed to recompile it.
    int64_t m_lq_proj_in_height = 0;
    int64_t m_lq_proj_in_width = 0;
    std::filesystem::path m_bundle_dir;
    std::string m_device;
    ov::AnyMap m_compile_properties;
    // ONE compiled `dit` model (weights loaded/resident exactly once, ~2.48GB fp16 instead of the
    // prior two-graph ~4.96GB). No
    // persistent `dit` `InferRequest` member: `run()` creates one fresh per call (cheap --
    // `create_infer_request()` on an already-compiled model does not re-touch weights, only
    // allocates per-request activation/state buffers), mirroring the old `dit_first` request's own
    // per-run lifetime, so its cache `Variable`s always start from the graph's zero-length init
    // subgraph at the top of every independent streaming run.
    ov::CompiledModel m_dit_model;
    // The compiled gather graph every `lq_proj_in` source window is cut with (see
    // `FlashvsrStreamingRequests::time_gather`). Built lazily on the first `run()`, because it
    // bakes in the `video_geometry` the caller only learns from an input port; stateless, so it is
    // then reused for every window of every subsequent run with the same geometry.
    modeling::models::FlashvsrTimeGather m_time_gather;
    // The geometry `m_time_gather` was compiled for, so a later run with a different one rebuilds
    // it instead of silently upscaling to the wrong size.
    modeling::models::FlashvsrResizeGeometry m_gather_geometry;
    // Device `m_time_gather` must be compiled on -- the constructor's own `device`, kept because
    // that compilation no longer happens in the constructor. No compile properties are carried with
    // it: the gather graph is weightless, so there is nothing for a blob cache to save.
    std::string m_gather_device;
    std::vector<std::pair<std::string, ov::Tensor>> m_rope_inputs;

    // ---- Per-run state, used ONLY by the per-chunk `run_chunk()` path ----
    //
    // The whole-clip `run()` keeps its own request lifetime (fresh locals per call), so these stay
    // empty for a caller that never uses `run_chunk()`.
    //
    // Both requests must live for the whole run: their cache `Variable`s ARE the stream state that
    // makes chunk `i+1` a continuation of chunk `i` (`lq_proj_in`'s conv2 cache and `dit`'s
    // per-layer KV ring buffer). Recreating them mid-run would silently restart the stream.
    ov::InferRequest m_chunk_lq_proj_in_req;
    ov::InferRequest m_chunk_dit_req;
    // Whole-clip noise for the run in progress -- see `run_chunk()`'s doc comment for why this is
    // drawn once rather than per chunk.
    ov::Tensor m_noise;
    // The chunk index `run_chunk()` expects next; 0 means "no run in progress".
    int64_t m_next_chunk_idx = 0;
};

// `model_path` names the pre-exported IR bundle documented at the top of this file; the denoising schedule itself
// lives in the runtime (`run_flashvsr_streaming_chunks`), driven by the `FlashvsrDenoiser` above.
class FlashvsrDenoiserLoop final : public CapabilityStrategy {
public:
    static constexpr const char* kModelType = "flashvsr";

    /// Everything FlashVSR adds to the capability's common spec.
    static void extend_spec(ModuleSpec& spec);

    explicit FlashvsrDenoiserLoop(ModuleHost& host);
    ~FlashvsrDenoiserLoop() override;

    /// Descriptor/param resolution only -- the bundle load lives in acquire_weights(), which the
    /// engine calls once right after this when the module keeps the legacy lifetime, or before
    /// every run() when `enable_dynamic_weights: true` is set in YAML.
    bool initialize() override;

    bool supports_dynamic_weights() const override;
    const char* dynamic_weights_unsupported_reason() const override;
    bool acquire_weights() override;
    void release_weights() override;
    bool outputs_need_detach() const override;
    void run() override;

private:
    /// Writes `value` to `port_name` when the YAML declared that output; every port this serves is optional.
    void set_optional_int_output(const std::string& port_name, int64_t value);

    /// Whole-clip form: `lq_video` is the raw LQ pixel clip, `seed` seeds the host placeholder
    /// noise draw (see FlashvsrDenoiser::run's KNOWN DEVIATION note -- not the reference's
    /// CUDA-Philox stream). Returns `latents_total_cat`, the exact input VAEDecoderModule's
    /// FlashVSR branch (`tc_decoder`) expects.
    ov::Tensor denoiser_loop(const ov::Tensor& lq_video,
                             const modeling::models::FlashvsrResizeGeometry& geometry,
                             uint32_t seed);
    /// Per-chunk form, selected when the 'cur_process_idx' input port is wired. Returns only chunk
    /// `cur_process_idx`'s latents; the stream state that makes chunk i+1 a continuation of chunk
    /// i lives in FlashvsrDenoiser, which therefore must survive across run() calls.
    /// supports_dynamic_weights() reports false in this mode, so the engine keeps the weights
    /// resident regardless of what the YAML asks for.
    ov::Tensor denoiser_chunk(const ov::Tensor& lq_video,
                              const modeling::models::FlashvsrResizeGeometry& geometry,
                              uint32_t seed,
                              int64_t cur_process_idx);

    // Owns the ONE compiled `lq_proj_in` model and the ONE compiled `dit` model (both stateful --
    // a fresh InferRequest per run(), see FlashvsrDenoiser above) + the rope-table load; built by
    // acquire_weights() (NOT initialize()) and dropped again by release_weights() when per-run
    // offload is enabled.
    ModuleHost& m_host;
    std::unique_ptr<FlashvsrDenoiser> m_denoiser;
    // NOTE: there are deliberately no `sparse_ratio`/`local_range`/`kv_ratio` members (and no YAML
    // params for them). They are structural properties of the bundle, so `FlashvsrDenoiser` reads
    // them straight off `model_path`'s own `config.json` -- same rationale as the absent
    // `num_dit_layers` param, which is read off the compiled `dit` graph's cache Variables.
    // Optional YAML `target_video_height`/`target_video_width`: the upscaled target resolution this deployment
    // always feeds (e.g. matching `video_preprocess`'s own `target_height`/`target_width`). When
    // both are set (> 0), `FlashvsrDenoiser` reshapes `lq_proj_in`'s otherwise-dynamic
    // `video_clip` input to this concrete shape before compiling, letting the GPU plugin fold its
    // Convolution weights into their optimal layout at compile time instead of lazily reordering
    // (and double-buffering) them on first `infer()`. Left at 0 (unset), `lq_proj_in` stays fully
    // dynamic.
    int64_t m_target_video_height = 0;
    int64_t m_target_video_width = 0;
    // `m_target_video_*` above stay the YAML initial resolution; `m_last_video_*` (runtime state, 0 until the
    // first successful run of a static model) is the resolution of the last run, which acquire_weights()
    // prefers on a reload.
    int64_t m_last_video_height = 0;
    int64_t m_last_video_width = 0;
    void remember_video_resolution();

    // Everything acquire_weights() needs, resolved once in initialize() so a reload never re-reads
    // the descriptor (and never re-reports a path/param error mid-run).
    std::filesystem::path m_bundle_dir;
    std::string m_device;
    ov::AnyMap m_compile_properties;
};

}  // namespace ov::pipeline::flashvsr
