// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/visibility.hpp"

#include <cstdint>

namespace ov {
class Core;
class InferRequest;
}  // namespace ov

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Host-side "mini KVCacheManager" for the `dit` role's per-layer windowed KV ring cache, now that
// `cache_k.<i>`/`cache_v.<i>` are plain `ov::op::v0::Parameter`s (see `FlashvsrDitIO::kCacheKPrefix`'s
// doc comment in `modeling_flashvsr_dit.hpp`) rather than `ov::op::v6::ReadValue`/`Assign` `Variable`
// state. Performed ONCE per freshly created `ov::InferRequest` (i.e. once per independent streaming
// run):
//
//   1. Allocate one `USM_DEVICE_BUFFER` `ov::RemoteTensor` per `cache_k.<i>`/`cache_v.<i>` Parameter
//      (`compiled.get_context()`'s `RemoteContext`, GPU-only -- the `dit` graph's
//      `BlockSparseAttention`/`DraftBlockMask` CM kernels are GPU-only already, so there is no CPU
//      fallback to support here). `USM_DEVICE_BUFFER` is NOT optional: the default
//      `ov::RemoteContext::create_tensor()` allocation (`cl_mem`) is a confirmed numerical-corruption
//      source for a `RemoteTensor` carried across `CompiledModel`/`network` lifetimes (see
//      `causal_conv3d_carry_remote_tensor_carry_plan.md`'s root-cause writeup from the SeedVR2 VAE
//      decoder carry investigation) -- `USM_DEVICE_BUFFER` is the only allocation type verified correct
//      for this role.
//   2. Zero-fill every one of those RemoteTensors exactly once -- UNCONDITIONAL, including
//      `BlockSparse`/`cm_kernel` mode. That mode's own main attention compute never reads a
//      not-yet-written ring slot (`DraftBlockMask`'s `valid_slots` input forces every such window to a
//      masked, never-top-k-selected score, and `BlockSparseAttention`'s kernel skips (no load) any KV
//      block its block mask excludes -- see `flashvsr_ring_buffer_valid_slots`' doc comment
//      (`modeling_flashvsr_dit.hpp`) for the chunk-by-chunk accounting), BUT `DraftBlockMask`'s own
//      score computation runs BEFORE that masking exists: its pooling stage unconditionally mean-pools
//      EVERY physical cache window -- including ones beyond `valid_slots` -- to produce the very
//      scores `valid_slots` then masks. For an int8 cache this dequantizes that window's packed
//      (scale, zero-point) `half` pair; leaving that memory uninitialized risks a bit pattern landing
//      in `half`'s NaN/Inf range, which `-inf` masking cannot suppress after the fact
//      (`NaN + (-1e9) == NaN`), poisoning the whole attention row via softmax reduction rather than
//      just the masked-out window. `Dense` (compatibility_mode) and `BlockSparse`/`host_f32` have no
//      masking/skip guarantee at all -- `Dense` has no write-back and feeds `valid_slots`-many ring
//      rows straight into an UNMASKED dense softmax every steady-state chunk (see
//      `FlashvsrSelfAttention::forward_dynamic_fhw`'s `Dense` branch doc comment). A tiny, disposable
//      `ov::Model` (one `Broadcast(Constant(0, scalar), shape_param) -> Result` pair per RemoteTensor,
//      fed its tensor's real shape through `shape_param`'s runtime tensor rather than baking a
//      full-shape `Constant` -- the ring cache across all layers can be several GiB, and a full-shape
//      `Constant` would get materialized as host-resident model weights at compile time) is built and
//      compiled once, each Result's output is `set_tensor()`-bound to its RemoteTensor, and a single
//      `infer()` fills all of them in one call.
//   3. Bind each RemoteTensor to `request` via `ov::InferRequest::set_tensor(name, tensor)` -- ONE call
//      per cache tensor, the `cache_k.<i>`/`cache_v.<i>` Parameter INPUT port, never repeated for the
//      lifetime of `request`. There is no companion output port to bind any more: the ring write-back
//      is fused directly into each layer's own `ov::op::internal::BlockSparseAttention` op
//      (`write_to_cache=true`, scattering this chunk's new K/V into `cache_k.<i>`/`cache_v.<i>`'s own
//      physical buffer as an internal GPU kernel stage, dispatched strictly after that op's attention
//      compute -- see that op's class doc comment, and `modeling_flashvsr_dit.cpp`'s
//      `create_flashvsr_dit_model` doc comment for why this needs no `.carry_out` `Result` the way an
//      earlier revision of this design did). Persistence across chunks comes from the Parameter being
//      bound to the SAME RemoteTensor for every `infer()` call on this request: the next chunk's read
//      of `cache_k.<i>`/`cache_v.<i>` already observes the previous chunk's write. Re-binding mid-stream
//      (calling `set_tensor()` again with a different tensor) would break that invariant by pointing
//      the Parameter at fresh, un-written memory -- callers must NOT do this; `bind()` is meant to run
//      exactly once per `InferRequest`, immediately after it is created.
class OV_PIPELINE_MODELING_API FlashvsrRingCacheManager {
public:
    // `core`: used ONLY to compile the small one-shot zero-init helper model when zero-init is needed
    // (step 2 above) -- pass the SAME `ov::Core` the caller already used to compile the `dit` model
    // (sharing plugin/device state, not creating a second one). `request`: a FRESHLY created
    // `ov::InferRequest` off the compiled `dit` model (`ov::CompiledModel::create_infer_request()`),
    // not yet `infer()`-ed.
    // `ring_token_len`: the concrete value of the `dit` graph's dynamic `Lk_cache` axis for this
    // streaming run -- `cache_k.<i>`/`cache_v.<i>` are declared in `BlockSparseAttention`'s own native
    // `[1, Lk_cache, num_heads, head_dim]` layout (`f16`), or `[1, Lk_cache, num_heads,
    // packed_head_dim]` (`u8`) under `FlashvsrCachePrecision::Int8`'s packed scale/zero-point tail --
    // `packed_head_dim` is `ov::op::internal::BlockSparseAttention::get_packed_cache_last_dim()`'s
    // return value (value cache always BY_TOKEN; key cache follows `key_cache_quant_mode`) -- so
    // `cache_k.<i>`/`cache_v.<i>` can have DIFFERENT physical last dims when the key cache is
    // BY_CHANNEL, see `create_flashvsr_dit_model`'s doc comment. This class is intentionally
    // agnostic to any of this: `collect_cache_params()` below reads whatever `element_type()`/shape
    // the compiled model's Parameter actually declares, so neither dtype nor per-tensor width needs
    // special-casing here. `ring_token_len` itself is
    // `num_slots * FlashvsrBlockGrid::one_len * block_s` (NOT bare `one_len` -- an earlier
    // revision of this design declared the Parameter in a `[num_slots, one_len, block_s, dim]` layout
    // where `one_len` alone was the dynamic axis's value), fixed for the whole run but not known at
    // `dit` graph-build time, so it cannot be read off the compiled model's own (dynamic) Parameter
    // shapes and must be supplied here.
    //
    // Discovers every `cache_k.<i>`/`cache_v.<i>` Parameter on `request.get_compiled_model()` by name
    // prefix (see `FlashvsrDitIO::kCacheKPrefix`/`kCacheVPrefix`) -- the DiT block count is read off
    // the compiled graph itself, never passed in or hard-coded, so this can never disagree with the
    // bundle actually loaded. Throws `ov::Exception` if the compiled model exposes no such Parameters,
    // if `ring_token_len` is not positive, or if the backing device has no `RemoteContext` (i.e. is
    // not intel_gpu).
    static void bind(ov::Core& core, ov::InferRequest& request, int64_t ring_token_len);

    // Single source of truth for `bind()`'s `ring_token_len` argument, replacing the
    // `kv_len * flashvsr_block_grid(out_h, out_w).one_len * kFlashvsrBlockS` formula every caller
    // used to hand-write (production and tests alike -- some tests even re-derived `one_len`/
    // `kFlashvsrBlockS`'s 128x128 values as bare magic numbers). `out_h`/`out_w` are the `dit`
    // graph's own output geometry, the same pair passed to `create_flashvsr_dit_model`/
    // `resolve_flashvsr_dit_hparams`.
    static int64_t compute_ring_token_len(int64_t kv_len, int64_t out_h, int64_t out_w);
};

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
