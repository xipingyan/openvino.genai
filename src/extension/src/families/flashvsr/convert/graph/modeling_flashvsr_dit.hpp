// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "modeling/builder_context.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_config.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"
#include "modeling/module.hpp"
#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>
#include <openvino/runtime/core.hpp>
#include <memory>
#include <string>
#include <vector>

namespace ov {
class Model;
}  // namespace ov

namespace ov {
namespace pipeline {
namespace modeling {
namespace weights {
class WeightFinalizer;
class WeightSource;
}  // namespace weights
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Self-attention compute strategy for `FlashvsrSelfAttention::forward_dynamic_fhw` -- a build-time
// choice (one compiled `dit` graph contains exactly one of these two op sequences), mirroring
// `wan_video_dit.py::flash_attention`'s own `compatibility_mode` fallback next to its real kernel
// path. `Dense` is the existing, hard-wired behavior (dense SDPA, no mask). `BlockSparse` routes
// through `ov::op::internal::BlockSparseAttention` (`thirdparty/openvino`'s intel_gpu CM kernel,
// GPU-only) fed a runtime top-k + local-window block mask -- see `FlashvsrSelfAttention::
// forward_dynamic_fhw`'s doc comment for the full op sequence and its accepted-divergence caveats
// (no CPU implementation, no CUDA golden reference to validate numerics against).
enum class FlashvsrAttentionMode {
    Dense,
    BlockSparse,
};

// Parses `FlashvsrWindowAttentionConfig::attention_mode` ("dense"/"block_sparse") into the enum
// above; throws on any other value (mirrors `FlashvsrWindowAttentionConfig::validate()`'s own check).
OV_PIPELINE_MODELING_API FlashvsrAttentionMode parse_flashvsr_attention_mode(const std::string& attention_mode);

// Block-mask construction strategy for `FlashvsrAttentionMode::BlockSparse` -- a build-time choice
// (one compiled `dit` graph contains exactly one of these two op sequences), mirroring
// `FlashvsrAttentionMode` itself. `CmKernel` (default) routes through `ov::op::internal::
// DraftBlockMask`, a fused GPU CM kernel requiring fp16 Q/K. `HostF32` is the legacy pooled-score
// host-graph construction (mean-pool -> matmul -> local-window bias -> softmax -> top-k, all in
// f32, via `build_flashvsr_block_attention_mask_dynamic_kv`) -- kept alongside `CmKernel` so users
// can trade the fp16-only kernel's precision for the f32 host-graph path, or vice versa. Only
// meaningful when `attention_mode == BlockSparse`; ignored under `Dense`.
// `FlashvsrBlockMaskBackend` (CmKernel / HostF32) is declared in the runtime header: the streaming runtime reads it too.

// Parses `FlashvsrWindowAttentionConfig::block_mask_backend` ("cm_kernel"/"host_f32") into the enum
// above; throws on any other value (mirrors `FlashvsrWindowAttentionConfig::validate()`'s own check).
OV_PIPELINE_MODELING_API FlashvsrBlockMaskBackend
parse_flashvsr_block_mask_backend(const std::string& block_mask_backend);

// Cache storage dtype for `FlashvsrSelfAttention::forward_dynamic_fhw`'s per-layer windowed KV
// cache -- a build-time choice, exactly like `FlashvsrAttentionMode`/`FlashvsrBlockMaskBackend`
// (selects which `pre_cache_k`/`pre_cache_v` Parameter dtype/shape `create_flashvsr_dit_model`
// declares, not a runtime switch -- see `FlashvsrWindowAttentionConfig::cache_precision`'s doc
// comment for why this can't be a compile_model()-time property the way PagedAttention's own
// KV_CACHE_PRECISION is: `BlockSparseAttention`/`DraftBlockMask` read `key_cache`'s STATIC
// element_type at `validate_and_infer_types()` time, and FlashVSR's cache is a plain
// `ov::op::v0::Parameter` bound externally by `FlashvsrRingCacheManager`, not a `ReadValue`/
// `Variable` a plugin transformation could rewrite post-hoc). `Fp16` (default): plain uncompressed
// f16. `Int8`: BY_TOKEN affine u8 cache -- only valid together with `FlashvsrAttentionMode::
// BlockSparse` and `FlashvsrBlockMaskBackend::CmKernel`.
enum class FlashvsrCachePrecision {
    Fp16,
    Int8,
};

// Parses `FlashvsrWindowAttentionConfig::cache_precision` ("fp16"/"int8") into the enum above;
// throws on any other value.
OV_PIPELINE_MODELING_API FlashvsrCachePrecision parse_flashvsr_cache_precision(const std::string& cache_precision);

// Quantization granularity for `FlashvsrCachePrecision::Int8`, independently per key/value cache --
// mirrors `ov::internal::CacheQuantMode`/`key_cache_quant_mode`/`value_cache_quant_mode`'s two-axis
// split so this schema never needs to grow new `FlashvsrCachePrecision` enumerators for a new
// granularity. `ByChannel` (group size 16, PagedAttention's `is_key_by_channel` convention) is
// implemented for the KEY cache only -- wired through to `ov::op::internal::BlockSparseAttention`/
// `DraftBlockMask`'s `key_cache_by_channel` attribute at the construction sites in
// `modeling_flashvsr_dit.cpp`'s `create_flashvsr_dit_model`. The value cache has no by-channel mode
// at the kernel level; `FlashvsrWindowAttentionConfig::validate()` rejects `ByChannel` for
// `value_cache_quant_mode`.
enum class FlashvsrCacheQuantMode {
    ByToken,
    ByChannel,
};

// Parses "by_token"/"by_channel" into the enum above; throws on any other value. Does NOT itself
// reject `value_cache_quant_mode == ByChannel` (that rejection is
// `FlashvsrWindowAttentionConfig::validate()`'s job, since it is a business rule, not a syntax error).
OV_PIPELINE_MODELING_API FlashvsrCacheQuantMode parse_flashvsr_cache_quant_mode(const std::string& cache_quant_mode);

// Resolved per-shape-variant windowed-attention hyper-parameters for one `dit` graph build.
//
// `flashvsr_tiny.py::model_fn_wan_video` (the STREAMING entry point this family actually uses --
// NOT `WanModel.forward`'s randomized training-time heuristic) derives these as:
//     win        = (2, 8, 8)
//     seqlen     = f // win[0]
//     one_len    = window_size = win[0]*h*w // 128     # == base_h*base_w, h=H/16, w=W/16
//     square_num = window_size * window_size
//     topk       = int(square_num * topk_ratio) - 1    # topk_ratio = sparse_ratio*768*1280/(H*W)
//     kv_len     = int(kv_ratio)                       # == 3, a config constant, resolution-FREE
// Verified against a real 768x768 / 9-chunk reference capture (`$DUMP/manifest.json`: `one_len=36`,
// `square_num=1296`, `topk_ratio=3.3333`, `topk=4319`, `kv_len=3` for every chunk).
//
// `kv_len` is the number of temporal cache GROUPS retained, NOT the number of cache blocks: the
// windowed KV cache carried between chunks is `kv_len * one_len` blocks (`[108,128,1536]` at
// 768x768, `[3,128,1536]` at 128x128). Conflating the two is only invisible at `one_len == 1`.
//
// `topk` is NOT stored here any more: it is resolution-dependent, so `create_flashvsr_dit_model`
// exposes it as a runtime graph input (`FlashvsrDitIO::kTopk`) instead of baking it in. Use
// `flashvsr_resolve_topk()` below to compute the value to feed.
struct FlashvsrDitHParams {
    int64_t kv_len = 3;  // number of temporal cache GROUPS retained across chunks (`int(kv_ratio)`).
    int64_t local_range = 11;
    // From `cfg.window_attention.attention_mode` -- see `FlashvsrAttentionMode`'s doc comment.
    FlashvsrAttentionMode attention_mode = FlashvsrAttentionMode::BlockSparse;
    // From `cfg.window_attention.block_mask_backend` -- see `FlashvsrBlockMaskBackend`'s doc
    // comment. Only meaningful when `attention_mode == BlockSparse`.
    FlashvsrBlockMaskBackend block_mask_backend = FlashvsrBlockMaskBackend::CmKernel;
    // From `cfg.window_attention.cache_precision` -- see `FlashvsrCachePrecision`'s doc comment.
    FlashvsrCachePrecision cache_precision = FlashvsrCachePrecision::Fp16;
    // From `cfg.window_attention.key_cache_quant_mode`/`value_cache_quant_mode` -- see
    // `FlashvsrCacheQuantMode`'s doc comment. `key_cache_quant_mode` is passed as the
    // `key_cache_by_channel` attribute to `BlockSparseAttention`/`DraftBlockMask` at construction
    // time (`create_flashvsr_dit_model`); `value_cache_quant_mode` is always `ByToken`
    // (`FlashvsrWindowAttentionConfig::validate()` rejects `ByChannel` for it -- V has no by-channel
    // mode at the kernel level).
    FlashvsrCacheQuantMode key_cache_quant_mode = FlashvsrCacheQuantMode::ByChannel;
    FlashvsrCacheQuantMode value_cache_quant_mode = FlashvsrCacheQuantMode::ByToken;
};

OV_PIPELINE_MODELING_API FlashvsrDitHParams resolve_flashvsr_dit_hparams(const FlashvsrConfig& cfg,
                                                                         int64_t video_height,
                                                                         int64_t video_width);

// The `dit` role's window-partition primitives
// (`WindowPartition3D.partition`/`.reverse`, `$DATA/torch_ref/wan_video_dit.py`), plus their
// dynamic-`h`/`w` counterparts. Declared here (not file-static in `modeling_flashvsr_dit.cpp`,
// unlike this file's other small helpers) so tests can
// call them directly and prove bit-exact parity between the static-`h`/`w` graph
// (`create_flashvsr_dit_model` today) and the `Output<Node>`-`h`/`w` path BEFORE that path is wired
// into `create_flashvsr_dit_model` itself (i.e. before `dit`'s Parameters
// genuinely `Dimension::dynamic()` on H/W and threading these through `FlashvsrSelfAttention::
// forward`). Not part of the family's public provider surface -- only `create_flashvsr_dit_model`/
// `resolve_flashvsr_dit_hparams`/the `Flashvsr*` `Module` classes are.
OV_PIPELINE_MODELING_API Tensor
window_partition(const Tensor& x5d, int64_t f, int64_t h, int64_t w, int64_t dim, int64_t wf, int64_t wh, int64_t ww);
OV_PIPELINE_MODELING_API Tensor window_partition_dynamic_hw(const Tensor& x5d,
                                                            int64_t f,
                                                            const ov::Output<ov::Node>& h,
                                                            const ov::Output<ov::Node>& w,
                                                            int64_t dim,
                                                            int64_t wf,
                                                            int64_t wh,
                                                            int64_t ww);
OV_PIPELINE_MODELING_API Tensor
window_reverse(const Tensor& windows, int64_t f, int64_t h, int64_t w, int64_t dim, int64_t wf, int64_t wh, int64_t ww);
OV_PIPELINE_MODELING_API Tensor window_reverse_dynamic_hw(const Tensor& windows,
                                                          int64_t f,
                                                          const ov::Output<ov::Node>& h,
                                                          const ov::Output<ov::Node>& w,
                                                          int64_t dim,
                                                          int64_t wf,
                                                          int64_t wh,
                                                          int64_t ww);

// Fully-dynamic (`f`,`h`,`w` all runtime
// `Output<Node>`) counterpart of `window_partition_dynamic_hw`/`window_reverse_dynamic_hw`, needed to
// unify the `dit_first`(f=6)/`dit_stream`(f=2) graph variants into ONE compiled graph -- `nf = f/wf`
// becomes a runtime `Divide`, mirroring how `nh`/`nw` are already derived from `h`/`w`. `dim`/`wf`/
// `wh`/`ww` stay compile-time `int64_t` (fixed config/window-shape constants). Kept alongside (not
// replacing) the `_dynamic_hw` overloads above, matching this file's established pattern of layering
// a fully-static, an h/w-dynamic, and now an f/h/w-dynamic variant side by side (see `forward` vs
// `forward_dynamic_hw`'s own doc comments for the precedent of keeping an earlier variant as a
// reference implementation rather than deleting it).
OV_PIPELINE_MODELING_API Tensor window_partition_dynamic_fhw(const Tensor& x5d,
                                                             const ov::Output<ov::Node>& f,
                                                             const ov::Output<ov::Node>& h,
                                                             const ov::Output<ov::Node>& w,
                                                             int64_t dim,
                                                             int64_t wf,
                                                             int64_t wh,
                                                             int64_t ww);
OV_PIPELINE_MODELING_API Tensor window_reverse_dynamic_fhw(const Tensor& windows,
                                                           const ov::Output<ov::Node>& f,
                                                           const ov::Output<ov::Node>& h,
                                                           const ov::Output<ov::Node>& w,
                                                           int64_t dim,
                                                           int64_t wf,
                                                           int64_t wh,
                                                           int64_t ww);

// `wan_video_dit.py::RMSNorm` -- last-axis RMSNorm (`x * rsqrt(mean(x^2,-1)+eps) * weight`). Distinct
// from `lq_proj_in`'s channel-first `FlashvsrChannelRMSNorm` -- do not conflate the two.
class OV_PIPELINE_MODELING_API FlashvsrRMSNorm : public Module {
public:
    FlashvsrRMSNorm(BuilderContext& ctx, const std::string& name, int32_t dim, float eps, Module* parent = nullptr);

    Tensor forward(const Tensor& x) const;

private:
    float eps_;
    WeightParameter* weight_ = nullptr;
};

// `wan_video_dit.py::SelfAttention` -- windowed, RoPE'd self-attention with the runtime top-k
// block-sparse mask and a windowed-block KV cache (NOT a per-token causal-LM cache).
// `forward(...)` always returns the streaming triple
// (`self.attn.forward(..., is_stream=True)` in the reference is unconditional for this family --
// the pipeline never calls it with `is_stream=False`).
class OV_PIPELINE_MODELING_API FlashvsrSelfAttention : public Module {
public:
    struct Output {
        Tensor hidden;
        Tensor cache_k;
        Tensor cache_v;
    };

    FlashvsrSelfAttention(BuilderContext& ctx, const std::string& name, const FlashvsrDitConfig& cfg, Module* parent);

    // `cos`/`sin`: [f*h*w, head_dim/2], from `build_flashvsr_rope_cos_sin`.
    // `pre_cache_k`/`pre_cache_v`: optional windowed KV cache from the previous chunk, each
    // `[kv_len*one_len, block_s, dim]` (`block_s = win[0]*win[1]*win[2]`, `one_len = base_h*base_w`
    // -- NOT `[kv_len, block_s, dim]`; see `FlashvsrDitHParams`' doc comment). Null for the
    // first-chunk (f=6) graph.
    // `seqlen`: `f / win[0]`; `topk`: the reference's raw pre-clamp top-k count.
    Output forward(const Tensor& x,
                   const Tensor& cos,
                   const Tensor& sin,
                   const Tensor* pre_cache_k,
                   const Tensor* pre_cache_v,
                   int64_t f,
                   int64_t h,
                   int64_t w,
                   int64_t topk,
                   int64_t kv_len,
                   int64_t local_range) const;

    // Dual-source (ring + cur) ring-buffer
    // counterpart of the single-source read-after-write scheme, wired into `create_flashvsr_dit_model`
    // in place of it -- still ONE compiled graph serving both the first-chunk (f=6) and steady-state
    // (f=2) shapes. `pre_cache_k`/`pre_cache_v` are the previous chunk's RING-ONLY history (never this
    // chunk's own new K/V), `[1, Lk_cache, num_heads, head_dim]` f16 -- `BlockSparseAttention`'s own
    // native `[B,L,H,D]` layout, so this Parameter connects to it with NO reshape node (see
    // `create_flashvsr_dit_model`'s doc comment for why that matters for write-back correctness);
    // `Lk_cache = num_slots*one_len*block_s` is a runtime value fixed for the whole streaming run
    // (`num_slots = kv_len`, a compile-time constant -- NOT `kv_len+1`: a dual-source read never needs
    // a spare slot for this chunk's own write-then-read-back, since this chunk never reads back its own
    // write) -- a plain `ov::op::v0::Parameter` output (`FlashvsrDitIO::kCacheKPrefix/kCacheVPrefix + i`),
    // host-bound via `FlashvsrRingCacheManager` to an external `USM_DEVICE_BUFFER` `RemoteTensor`. Never
    // null, always full shape; zero-init is a one-shot host-side step owned by `FlashvsrRingCacheManager`,
    // run once per fresh `InferRequest` -- see `create_flashvsr_dit_model`'s doc comment.
    //
    // `write_slot`/`valid_slots`: per-chunk runtime scalars (`[1]` i64, `FlashvsrDitIO::
    // kCacheWriteSlot`/`kCacheValidSlots`), computed host-side by `flashvsr_ring_buffer_write_slot`/
    // `flashvsr_ring_buffer_valid_slots` below and fed exactly like `rope_temporal_offset`. `valid_slots`
    // means "how many SLOTS of ring history exist BEFORE this chunk's write" (0 at chunk 0, `kv_len`
    // every chunk after) -- PagedAttention-style `past_lens`: `pre_cache_k`/`pre_cache_v` are NEVER
    // narrowed by a host-side `Slice` (the production `BlockSparse`+`CmKernel` path reads the FULL ring
    // every time; narrowing to a possibly-zero-length tensor crashes intel_gpu's kernel-argument binding
    // at chunk 0/warmup), `valid_slots` is instead passed straight through as a new
    // `ov::op::internal::DraftBlockMask` input, which uses it to keep not-yet-written ring windows out
    // of top-k consideration. This chunk's own new K/V (`k_new_groups_f16`/`v_new_groups_f16`) is read
    // as a second, independent "cur" source by `BlockSparseAttention`/`DraftBlockMask` -- the two
    // sources are never physically concatenated (except in the `Dense`/`HostF32` legacy branches, which
    // stay single-source at the op level by design and DO still narrow via `Slice`; see the `.cpp`
    // definition's doc comment). The ring write-back itself is fused directly into
    // `BlockSparseAttention`'s own execution (`write_to_cache=true`), dispatched as an internal kernel
    // stage strictly AFTER this chunk's attention compute: it scatters this chunk's `n_new = f/kWf` new
    // temporal groups into `slot_ids = (write_slot + arange(n_new)) % num_slots` (`num_slots = kv_len`
    // now) purely to persist them for the NEXT chunk's ring read. There is no separate write node and
    // no `.carry_out` `Result` -- `pre_cache_k`/`pre_cache_v` are simply real inputs (both the read
    // source and the write target -- `BlockSparseAttention` no longer has separate `cache_k`/`cache_v`
    // inputs, see that op's class doc comment) to a real, already-non-orphaned op (this chunk's own
    // attention), unlike the earlier, now-removed standalone `RingCacheWrite` op.
    //
    // `mode`/`local_mask`/`topk` (block-sparse-attention support): `local_mask`/`topk` are non-null
    // ONLY when `mode == FlashvsrAttentionMode::BlockSparse` -- the compiled graph only has the
    // `kLocalMask`/`kTopk` Parameters they read from in that case (see `create_flashvsr_dit_model`'s
    // doc comment). `local_mask`: `[1,1,n_q_blocks,n_kv_blocks]` f32 additive bias (0 kept, -1e9
    // masked -- same convention as `build_local_mask_constant`). `topk`: `[1]` i64 scalar.
    Output forward_dynamic_fhw(const Tensor& x,
                               const Tensor& cos,
                               const Tensor& sin,
                               const Tensor& pre_cache_k,
                               const Tensor& pre_cache_v,
                               const ov::Output<ov::Node>& f,
                               const ov::Output<ov::Node>& h,
                               const ov::Output<ov::Node>& w,
                               int64_t kv_len,
                               const ov::Output<ov::Node>& write_slot,
                               const ov::Output<ov::Node>& valid_slots,
                               FlashvsrAttentionMode mode = FlashvsrAttentionMode::BlockSparse,
                               FlashvsrBlockMaskBackend mask_backend = FlashvsrBlockMaskBackend::CmKernel,
                               FlashvsrCachePrecision cache_precision = FlashvsrCachePrecision::Fp16,
                               const Tensor* local_mask = nullptr,
                               const Tensor* topk = nullptr,
                               bool key_cache_by_channel = false) const;

    // Dynamic-`h`/`w`-only counterpart
    // of `forward` (`f` still a compile-time literal) -- kept as an intermediate reference variant
    // (see `forward` vs this function's own precedent), no longer wired into `create_flashvsr_dit_
    // model` (superseded by `forward_dynamic_fhw` above).
    //
    // `compatibility_mode`: unlike `forward` (kept as the legacy masked
    // reference implementation), this overload runs DENSE attention over the query block plus its
    // full windowed KV cache -- no local/top-k block mask, no `topk`/`local_mask` inputs, no
    // per-query-block `ov::op::v5::Loop`. See the `.cpp` definition's doc comment for the full
    // rationale and the accepted numerical-divergence risk.
    Output forward_dynamic_hw(const Tensor& x,
                              const Tensor& cos,
                              const Tensor& sin,
                              const Tensor* pre_cache_k,
                              const Tensor* pre_cache_v,
                              int64_t f,
                              const ov::Output<ov::Node>& h,
                              const ov::Output<ov::Node>& w,
                              int64_t kv_len,
                              bool needs_cache_slice) const;

private:
    int32_t num_heads_;
    int32_t head_dim_;
    int32_t dim_;
    float scale_;

    WeightParameter* q_weight_ = nullptr;
    WeightParameter* q_bias_ = nullptr;
    WeightParameter* k_weight_ = nullptr;
    WeightParameter* k_bias_ = nullptr;
    WeightParameter* v_weight_ = nullptr;
    WeightParameter* v_bias_ = nullptr;
    WeightParameter* o_weight_ = nullptr;
    WeightParameter* o_bias_ = nullptr;

    FlashvsrRMSNorm norm_q_;
    FlashvsrRMSNorm norm_k_;
};

// `wan_video_dit.py::CrossAttention` -- the frozen-text-encoder variant used by this family: unlike
// the reference's `init_cache(ctx)` (computed once at model-init time from a live text encoder),
// `cache_k`/`cache_v` are loaded directly as ordinary IR Constants from
// `$DATA/weights/cross_attn_kv.f32.safetensors`'s `block<NN>.cache_k`/`cache_v` (already the
// post-`norm_k(k(ctx))`/`v(ctx)` result -- this family has no live text encoder and no runtime
// context input). `q`/`o`/`norm_q` are still ordinary per-block weights.
//
// `cache_k`/`cache_v` live in a DIFFERENT source file (`cross_attn_kv.f32.safetensors`) than the
// rest of the block's weights (`dit.f32.safetensors`), under a DIFFERENT key scheme
// (`block<NN>.cache_k`, zero-padded, no `blocks.`/`cross_attn.` module-path segments) -- these two
// parameters use `WeightParameter::set_weight_loader` (keyed by `block_index`, not the module's
// auto-derived qualified path) to look them up directly by their real flat name, so the caller's
// single `source` (see `create_flashvsr_dit_model`) must expose the union of both files' keys
// under their own native names (a small loader-glue concern, not this Module's).
class OV_PIPELINE_MODELING_API FlashvsrCrossAttention : public Module {
public:
    FlashvsrCrossAttention(BuilderContext& ctx,
                           const std::string& name,
                           const FlashvsrDitConfig& cfg,
                           int32_t block_index,
                           Module* parent);

    Tensor forward(const Tensor& x) const;

private:
    int32_t num_heads_;
    int32_t head_dim_;
    float scale_;

    WeightParameter* q_weight_ = nullptr;
    WeightParameter* q_bias_ = nullptr;
    WeightParameter* o_weight_ = nullptr;
    WeightParameter* o_bias_ = nullptr;
    WeightParameter* cache_k_ = nullptr;
    WeightParameter* cache_v_ = nullptr;

    FlashvsrRMSNorm norm_q_;
};

// `wan_video_dit.py::DiTBlock`. Like cross-attention's KV cache, the AdaLN modulation values
// (`shift_msa`/`scale_msa`/`gate_msa`/`shift_mlp`/`scale_mlp`/`gate_mlp` -- i.e. `(self.modulation +
// t_mod).chunk(6, dim=1)`) are loaded directly as ordinary IR Constants from
// `$DATA/weights/time_embed.f32.safetensors`'s `block<NN>.*` tensors, rather than computed at
// runtime from a `timestep` input: `flashvsr_v1_1_tiny.json`'s `run.num_inference_steps == 1` means
// this is a single-step (DMD-distilled) denoiser with one fixed, baked-in timestep, so
// `time_embedding`/`time_projection`/the raw `self.modulation` parameter are never needed as graph
// ops (the cross-attention KV and the timestep constants are both frozen for this family).
//
// Like cross-attention's cache, the six modulation constants live in a different source file
// (`time_embed.f32.safetensors`, key `block<NN>.<name>`) than the rest of the block -- also wired
// via `set_weight_loader` keyed by `block_index` (see `FlashvsrCrossAttention`'s doc comment).
class OV_PIPELINE_MODELING_API FlashvsrDiTBlock : public Module {
public:
    struct Output {
        Tensor hidden;
        Tensor cache_k;
        Tensor cache_v;
    };

    FlashvsrDiTBlock(BuilderContext& ctx,
                     const std::string& name,
                     const FlashvsrDitConfig& cfg,
                     int32_t block_index,
                     Module* parent);

    Output forward(const Tensor& x,
                   const Tensor& cos,
                   const Tensor& sin,
                   const Tensor* pre_cache_k,
                   const Tensor* pre_cache_v,
                   int64_t f,
                   int64_t h,
                   int64_t w,
                   int64_t topk,
                   int64_t kv_len,
                   int64_t local_range) const;

    // Fully-dynamic counterpart of
    // `forward`, threading straight through to `FlashvsrSelfAttention::forward_dynamic_fhw` -- see
    // that function's doc comment for the fixed-capacity ring-buffer contract (`write_slot`/
    // `valid_slots`). `norm1`/`norm3`/`cross_attn`/`ffn` are all last-axis (`dim_`)-only ops,
    // unaffected by F/H/W becoming dynamic, so this wrapper is otherwise identical to `forward`.
    // Wired into `create_flashvsr_dit_model` in place of `forward_dynamic_hw` below.
    //
    // `mode`/`mask_backend`/`cache_precision`/`local_mask`/`topk`: threaded straight through to
    // `self_attn_.forward_dynamic_fhw` -- see that function's doc comment.
    //
    // The FFN honours `FlashvsrDitConfig::ffn_token_splits` (this overload only): with `S > 1` it is run on `S`
    // token slices and the `gate_mlp` multiply is applied ONCE, after the slices are concatenated. The gate
    // must not be applied per slice: in the GPU graph dump a `MatMul -> Add(bias) -> Multiply(const)` chain ends
    // up with a separate folded weight constant per MatMul, so `ffn.2`'s weight would exist `S` times (+2.3 GiB
    // host-visible memory at S=4 over 30 blocks) and cancel the memory saving of the split.
    Output forward_dynamic_fhw(const Tensor& x,
                               const Tensor& cos,
                               const Tensor& sin,
                               const Tensor& pre_cache_k,
                               const Tensor& pre_cache_v,
                               const ov::Output<ov::Node>& f,
                               const ov::Output<ov::Node>& h,
                               const ov::Output<ov::Node>& w,
                               int64_t kv_len,
                               const ov::Output<ov::Node>& write_slot,
                               const ov::Output<ov::Node>& valid_slots,
                               FlashvsrAttentionMode mode = FlashvsrAttentionMode::BlockSparse,
                               FlashvsrBlockMaskBackend mask_backend = FlashvsrBlockMaskBackend::CmKernel,
                               FlashvsrCachePrecision cache_precision = FlashvsrCachePrecision::Fp16,
                               const Tensor* local_mask = nullptr,
                               const Tensor* topk = nullptr,
                               bool key_cache_by_channel = false) const;

    // Dynamic-`h`/`w`-only counterpart of `forward` (`f` still
    // a compile-time literal) -- kept as an intermediate reference variant (see
    // `FlashvsrSelfAttention::forward_dynamic_hw`'s own precedent), no longer wired into
    // `create_flashvsr_dit_model` (superseded by `forward_dynamic_fhw` above).
    Output forward_dynamic_hw(const Tensor& x,
                              const Tensor& cos,
                              const Tensor& sin,
                              const Tensor* pre_cache_k,
                              const Tensor* pre_cache_v,
                              int64_t f,
                              const ov::Output<ov::Node>& h,
                              const ov::Output<ov::Node>& w,
                              int64_t kv_len,
                              bool needs_cache_slice) const;

private:
    // FFN branch `ffn.2(gelu(ffn.0(modulate(norm2(t)))))` of a token slice `t`, WITHOUT the final `gate_mlp`
    // multiply and residual add.
    Tensor ffn_branch(const Tensor& t) const;

    // `ffn_branch` over `ffn_token_splits_` token slices of `h1`, concatenated back. See
    // `FlashvsrDitConfig::ffn_token_splits`. Only used by `forward_dynamic_fhw`.
    Tensor ffn_branch_token_split(const Tensor& h1) const;

    float eps_;
    int32_t dim_;
    int32_t ffn_token_splits_;

    FlashvsrSelfAttention self_attn_;
    FlashvsrCrossAttention cross_attn_;

    WeightParameter* norm3_weight_ = nullptr;
    WeightParameter* norm3_bias_ = nullptr;

    WeightParameter* ffn0_weight_ = nullptr;
    WeightParameter* ffn0_bias_ = nullptr;
    WeightParameter* ffn2_weight_ = nullptr;
    WeightParameter* ffn2_bias_ = nullptr;

    // Per-block AdaLN modulation constants (see class doc); loaded from `time_embed.f32.safetensors`.
    WeightParameter* shift_msa_ = nullptr;
    WeightParameter* scale_msa_ = nullptr;
    WeightParameter* gate_msa_ = nullptr;
    WeightParameter* shift_mlp_ = nullptr;
    WeightParameter* scale_mlp_ = nullptr;
    WeightParameter* gate_mlp_ = nullptr;
};

// `wan_video_dit.py::Head` -- final affine-free LayerNorm + AdaLN-modulate + Linear. `shift`/`scale`
// (`(self.modulation + t_mod).chunk(2, dim=1)`) are, like the per-block modulation, loaded as
// constants from `time_embed.f32.safetensors`'s `head.shift`/`head.scale` (same fixed-timestep
// rationale as `FlashvsrDiTBlock`).
class OV_PIPELINE_MODELING_API FlashvsrHead : public Module {
public:
    FlashvsrHead(BuilderContext& ctx, const std::string& name, const FlashvsrDitConfig& cfg, Module* parent);

    Tensor forward(const Tensor& x) const;

private:
    float eps_;
    WeightParameter* head_weight_ = nullptr;
    WeightParameter* head_bias_ = nullptr;
    WeightParameter* shift_ = nullptr;
    WeightParameter* scale_ = nullptr;
};

// Builds the ONE `dit` graph that now
// serves both the first-chunk (`f=6`) and steady-state (`f=2`) shapes -- superseding the prior
// two-separate-compiled-graphs (`dit_first`/`dit_stream`) split, which held two independent copies
// of the ~2.48GB fp16 weight set resident simultaneously. `f` is no longer a build parameter: `x`'s
// temporal axis is `Dimension::dynamic()`, and the caller simply feeds a 6-frame or 2-frame tensor
// per chunk, exactly as it already fed different H/W per call. `cur_process_idx`/`is_stream` are
// also gone: the per-layer windowed KV cache is a plain `ov::op::v0::Parameter` bound to a host-owned
// `RemoteTensor` (see `FlashvsrDitIO::kCacheKPrefix`'s doc comment) that starts as an all-zero,
// not-yet-valid ring buffer on a freshly created `InferRequest` (that IS "first
// chunk") and auto-carries forward across `infer()` calls on
// the SAME request (that IS "steady state") -- the caller only needs to create one fresh
// `InferRequest` per independent streaming run (mirroring how `dit_first`'s `InferRequest` was
// already created fresh per run) and call `infer()` once per chunk on it, in order.
// `video_height`/`video_width` fix the compiled graph's spatial resolution the same way
// `lq_proj_in`'s factories do (128 for `tiny`, 768 for `prod`); `hparams` should come from
// `resolve_flashvsr_dit_hparams` unless the caller has its own verified values.
OV_PIPELINE_MODELING_API std::shared_ptr<ov::Model> create_flashvsr_dit_model(
    const FlashvsrConfig& cfg,
    ov::pipeline::modeling::weights::WeightSource& source,
    ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
    const ov::Core& core,  // creates the ve1 operations (BlockSparseAttention, DraftBlockMask)
    const FlashvsrDitHParams& hparams,
    int64_t video_height = 128,
    int64_t video_width = 128);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
