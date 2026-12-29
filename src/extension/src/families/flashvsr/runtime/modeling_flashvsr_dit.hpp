// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Runtime subset of the FlashVSR `dit` modeling header: the constants, IO names and host-side schedule
// helpers the streaming runtime and the modules need. The graph builders live in the converter.

#pragma once

#include "modeling/visibility.hpp"

#include <cstdint>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Block-mask construction strategy for `BlockSparse` attention: `CmKernel` goes through
// `ov::op::internal::DraftBlockMask` (untiled rank-2 `local_mask`), `HostF32` is the pooled-score host
// graph (tiled rank-4 `local_mask`). Auto-detected from the compiled graph by the streaming runtime.
enum class FlashvsrBlockMaskBackend {
    CmKernel,
    HostF32,
};

// ======================= FlashVSR structural constants =======================
//
// The reference's `win = (2, 8, 8)` 3-D attention window, its patch folding, and its streaming
// chunk schedule. These are properties of the MODEL FAMILY, not of a checkpoint.
inline constexpr int64_t kFlashvsrWinF = 2;  // `win[0]` -- temporal window.
inline constexpr int64_t kFlashvsrWinH = 8;  // `win[1]` -- spatial window height.
inline constexpr int64_t kFlashvsrWinW = 8;  // `win[2]` -- spatial window width.
// Tokens per window block -- the reference's `block_s`, and `BlockSparseAttention`'s fixed
// `block_size_q == block_size_kv`.
inline constexpr int64_t kFlashvsrBlockS = kFlashvsrWinF * kFlashvsrWinH * kFlashvsrWinW;  // 128
// Pixels per patch-grid cell: VAE spatial stride 8 times `patch_size` 2.
inline constexpr int64_t kFlashvsrPatch = 16;
// Streaming chunk schedule: chunk 0 is the warm-up DiT call, every chunk after it advances the
// latent clock by 2.
inline constexpr int64_t kFlashvsrChunk0LatentFrames = 6;
inline constexpr int64_t kFlashvsrSteadyLatentFrames = 2;

// The ONLY `kv_len` this port's fixed-capacity ring-buffer KV-cache lowering implements (OUR
// restriction, not the model's): `flashvsr_ring_buffer_valid_slots`' two-branch form matches the
// reference's `attended(i) = min(g0 + i, kv_len + 1)` law IF AND ONLY IF `kv_len == g0`, and any other
// value breaks silently (degraded picture, no throw).
constexpr int64_t flashvsr_required_kv_len() {
    return kFlashvsrChunk0LatentFrames / kFlashvsrWinF;  // == 3
}

// The block-sparse spatial grid -- the SINGLE definition of `base_h`/`base_w`/`one_len`.
struct FlashvsrBlockGrid {
    int64_t base_h = 0;   // local-window grid height, `h / win[1]`.
    int64_t base_w = 0;   // local-window grid width, `w / win[2]`.
    int64_t one_len = 0;  // `base_h * base_w` -- the reference's `one_len` / `window_size`.
};

// From the PATCH grid (`h = video_height/16`, `w = video_width/16`).
OV_PIPELINE_MODELING_API FlashvsrBlockGrid flashvsr_block_grid_from_patch_grid(int64_t h, int64_t w);

// From the PIXEL resolution (multiples of 128) -- the form host runtime code holds.
OV_PIPELINE_MODELING_API FlashvsrBlockGrid flashvsr_block_grid(int64_t video_height, int64_t video_width);

// Host-side `topk` resolution, fed to `FlashvsrDitIO::kTopk` at inference time. Returns the reference's
// raw pre-clamp `topk`; the `min(n-1, topk)` clamp happens inside the graph.
OV_PIPELINE_MODELING_API int64_t flashvsr_resolve_topk(double sparse_ratio, int64_t video_height, int64_t video_width);

// Parameter/result tensor names for the `dit` role's single graph.
struct FlashvsrDitIO {
    static constexpr const char* kX = "x";                     // raw (pre-patchify) latent noise input.
    static constexpr const char* kLqLatent0 = "lq_latents.0";  // [1,f*h*w,dim]; added only to block 0.
    static constexpr const char* kOut = "noise_pred";
    // Per-block windowed KV cache Parameters (`cache_k.<i>`/`cache_v.<i>`), bound once per fresh
    // `InferRequest` by `FlashvsrRingCacheManager`; the ring write-back is fused into each layer's
    // `BlockSparseAttention` op, so there is no companion `Result`.
    static constexpr const char* kCacheKPrefix = "cache_k.";
    static constexpr const char* kCacheVPrefix = "cache_v.";
    // Present only in `BlockSparse`-mode graphs: host-computed local-window mask and the top-k count.
    static constexpr const char* kLocalMask = "local_mask";
    static constexpr const char* kTopk = "topk";
    // Runtime RoPE temporal offset for this streaming chunk (`rope_temporal_offset(cur_process_idx)`), `[1]` i64.
    static constexpr const char* kRopeTemporalOffset = "rope_temporal_offset";
    // Ring-buffer per-chunk runtime scalars (`[1]` i64 each).
    static constexpr const char* kCacheWriteSlot = "cache_write_slot";
    static constexpr const char* kCacheValidSlots = "cache_valid_slots";
};

// Host-side ring-buffer slot bookkeeping for `FlashvsrDitIO::kCacheWriteSlot`/`kCacheValidSlots`.
// Chunk 0 writes all `kv_len` slots (`write_slot=0`); every later chunk writes one slot cycling through
// the ring (`write_slot(i>=1) = (i-1) % kv_len`). `valid_slots` is the number of ring GROUPS that exist
// BEFORE this chunk's own write: 0 at chunk 0, `kv_len` afterwards.
OV_PIPELINE_MODELING_API int64_t flashvsr_ring_buffer_write_slot(int64_t chunk_index, int64_t kv_len);
OV_PIPELINE_MODELING_API int64_t flashvsr_ring_buffer_valid_slots(int64_t chunk_index, int64_t kv_len);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
