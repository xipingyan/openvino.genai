// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/modeling_flashvsr_legal_shape.hpp"

#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"

#include <openvino/core/except.hpp>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

// Matches `samples/config_yaml/flashvsr_v1_1_tiny/config.yaml`'s `video_preprocess.size_multiple`
// (the host-side preprocessing module's contract, maintainer-owned and out of scope for this
// provider); re-asserted here as the graph-side legal-shape rule
// it implies, not a second, independent source of truth.
constexpr int64_t kSizeMultiple = 128;

}  // namespace

int64_t flashvsr_process_total_num(int64_t num_frames) {
    OPENVINO_ASSERT(num_frames > 0, "flashvsr legal-shape: num_frames must be > 0, got num_frames=", num_frames);
    return (num_frames - 1) / 8 - 2;
}

void validate_flashvsr_legal_shape(const FlashvsrConfig& cfg, const FlashvsrLegalShapeInputs& in) {
    OPENVINO_ASSERT(in.batch == 1,
                    "flashvsr legal-shape: axis 'batch' must be 1 (this family never supports batch>1), got "
                    "batch=",
                    in.batch);

    OPENVINO_ASSERT(in.video_height > 0 && in.video_height % kSizeMultiple == 0,
                    "flashvsr legal-shape: axis 'video_height' must be a positive multiple of size_multiple=",
                    kSizeMultiple,
                    ", got video_height=",
                    in.video_height);
    OPENVINO_ASSERT(in.video_width > 0 && in.video_width % kSizeMultiple == 0,
                    "flashvsr legal-shape: axis 'video_width' must be a positive multiple of size_multiple=",
                    kSizeMultiple,
                    ", got video_width=",
                    in.video_width);

    // Derived VAE-latent grid (`dit`'s `h`,`w` -- see `resolve_flashvsr_dit_hparams`/
    // `create_flashvsr_dit_model`): must divide evenly by the window shape's height/width (window
    // partitioning, `modeling_flashvsr_dit.cpp::window_partition`) and by the patchify stride
    // (`patch_embedding`'s `Conv3d(stride=patch_size)`). Re-derived from `cfg`, not hardcoded 8/2,
    // so a future config change is still validated correctly even though it is implied by the
    // `size_multiple` check above for the real 128/(2,8,8)/(1,2,2) config.
    OPENVINO_ASSERT(cfg.window_attention.win.size() == 3,
                    "flashvsr legal-shape: cfg.window_attention.win must have exactly 3 entries, got ",
                    cfg.window_attention.win.size());
    OPENVINO_ASSERT(cfg.dit.patch_size.size() == 3,
                    "flashvsr legal-shape: cfg.dit.patch_size must have exactly 3 entries, got ",
                    cfg.dit.patch_size.size());
    const int64_t win_h = cfg.window_attention.win[1];
    const int64_t win_w = cfg.window_attention.win[2];
    const int64_t patch_h = cfg.dit.patch_size[1];
    const int64_t patch_w = cfg.dit.patch_size[2];

    const int64_t latent_h = in.video_height / 16;
    const int64_t latent_w = in.video_width / 16;
    OPENVINO_ASSERT(in.video_height % 16 == 0 && latent_h % win_h == 0,
                    "flashvsr legal-shape: axis 'video_height' (latent height = video_height/16 = ",
                    latent_h,
                    ") must be divisible by window_attention.win's height (",
                    win_h,
                    "), got video_height=",
                    in.video_height);
    OPENVINO_ASSERT(in.video_width % 16 == 0 && latent_w % win_w == 0,
                    "flashvsr legal-shape: axis 'video_width' (latent width = video_width/16 = ",
                    latent_w,
                    ") must be divisible by window_attention.win's width (",
                    win_w,
                    "), got video_width=",
                    in.video_width);

    OPENVINO_ASSERT(latent_h % patch_h == 0,
                    "flashvsr legal-shape: axis 'video_height' (latent height = ",
                    latent_h,
                    ") must be divisible by dit.patch_size's height (",
                    patch_h,
                    ")");
    OPENVINO_ASSERT(latent_w % patch_w == 0,
                    "flashvsr legal-shape: axis 'video_width' (latent width = ",
                    latent_w,
                    ") must be divisible by dit.patch_size's width (",
                    patch_w,
                    ")");

    if (in.num_frames > 0) {
        OPENVINO_ASSERT(in.num_frames % 4 == 1,
                        "flashvsr legal-shape: axis 'num_frames' (F) must satisfy F % 4 == 1 ($TORCH "
                        "flashvsr_tiny_long.py:324-325), got num_frames=",
                        in.num_frames);
        const int64_t process_total_num = flashvsr_process_total_num(in.num_frames);
        OPENVINO_ASSERT(process_total_num >= 1,
                        "flashvsr legal-shape: axis 'num_frames' (F=",
                        in.num_frames,
                        ") yields process_total_num=(F-1)//8-2=",
                        process_total_num,
                        ", which must be >= 1 (need at least one steady-state streaming chunk)");
    }

    if (in.latent_frames > 0) {
        OPENVINO_ASSERT(in.latent_frames == kFlashvsrChunk0LatentFrames ||
                            in.latent_frames == kFlashvsrSteadyLatentFrames,
                        "flashvsr legal-shape: axis 'latent_frames' (f, per-DiT-call latent frame count) "
                        "must be exactly ",
                        kFlashvsrChunk0LatentFrames,
                        " (first-chunk graph) or ",
                        kFlashvsrSteadyLatentFrames,
                        " (steady-state graph), got latent_frames=",
                        in.latent_frames);
    }

    if (in.kv_len > 0) {
        // NOT a model-level restriction: the reference's dynamic concat+trim KV cache accepts any
        // `kv_len` and upstream uses it as a quality knob. This is THIS PORT's fixed-capacity
        // ring-buffer lowering refusing the values it does not implement -- see
        // `flashvsr_required_kv_len`'s doc comment for the measured reference behavior and for what
        // lifting the restriction would involve.
        OPENVINO_ASSERT(in.kv_len == flashvsr_required_kv_len(),
                        "flashvsr legal-shape: axis 'kv_len' (windowed KV-cache carry depth) must be ",
                        flashvsr_required_kv_len(),
                        " -- chunk 0's latent frames (",
                        kFlashvsrChunk0LatentFrames,
                        ") divided by the temporal window (",
                        kFlashvsrWinF,
                        "), which is what this port's fixed-capacity ring buffer assumes; got kv_len=",
                        in.kv_len);
    }
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
