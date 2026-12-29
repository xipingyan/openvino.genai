// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "modeling/builder_context.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_config.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_lq_proj_in.hpp"
#include "modeling/module.hpp"
#include "modeling/ops/tensor.hpp"
#include "modeling/visibility.hpp"

#include <cstdint>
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

// Channel-first L2-normalization (`utils.py::RMS_norm(images=False)`), used only by `lq_proj_in`.
// Distinct from `wan_video_dit.py`'s last-axis `RMSNorm` (see the `dit`-role `FlashvsrRMSNorm`)
// -- these are NOT the same op despite
// the similar name. `forward(x)` computes `x * rsqrt(sum(x^2, axis=1) + eps) * sqrt(dim) * gamma`,
// where `gamma` has shape `(dim, 1, 1, 1)` (channel-first, broadcast over `(B, dim, F, H, W)`).
class OV_PIPELINE_MODELING_API FlashvsrChannelRMSNorm : public Module {
public:
    FlashvsrChannelRMSNorm(BuilderContext& ctx, const std::string& name, int32_t dim, Module* parent = nullptr);

    Tensor forward(const Tensor& x) const;

private:
    const Tensor& gamma() const;

    WeightParameter* gamma_param_ = nullptr;
    float scale_ = 1.0f;  // sqrt(dim), precomputed at construction time.
};

// `Causal_LQ4x_Proj` (`$DATA/torch_ref/utils.py:166`) -- the `lq_proj_in` role. Two causal-conv3d +
// channel-RMSNorm + SiLU stages, followed by `layer_num` independent `Linear(hidden_dim2, out_dim)`
// heads (one addable side-conditioning tensor per DiT block; `layer_num=1` for `flashvsr_v1_1_tiny`).
//
// ONE graph (was a `lq_proj_in_warmup` + `lq_proj_in` pair holding two independent fp16 copies of
// conv1/norm1's weights, ~109 MB of pure duplication). Three independent simplifications collapse
// the reference's `stream_forward` `clip_idx==0` / `else` split into a single structural form:
//
//  1. conv1's history needs NO state tensor. `PixelShuffle3d(ff=1, ...)` is a per-frame reshape, so
//     `ps(concat(frames)) == concat(ps(frames))`, i.e. the reference's `cache['conv1']` is nothing
//     but a reshape of the two source frames preceding the current chunk -- and the host schedule
//     (`run_flashvsr_streaming_chunks`) marches over CONTIGUOUS 4-frame clips, so those two frames
//     are always available. `video_clip` is therefore a `kInputFrames`(=6)-frame WINDOW
//     `lq_video[s-2 : s+4]` and conv1 runs with temporal pad 0; its actual convolution input is the
//     same 6 pixel-shuffled frames as before, so the conv cost is unchanged and the `Concat`/temporal
//     `Pad` nodes disappear.
//  2. conv2's history IS genuine state (a non-linear function of all past frames), so it becomes an
//     `ov::op::v6::ReadValue`/`Assign` `Variable` (`FlashvsrLqProjInIO::kCacheConv2State`) that never
//     leaves device memory. Its shape is fixed at `(1, kHiddenDim1, kCacheT, h, w)` -- `act1` is
//     exactly `kCacheT` frames wide, so `Assign` takes `act1` whole, with no slice: that both avoids
//     a redundant buffer AND lets `intel_gpu` share the `Assign` buffer with the `Concat` that also
//     consumes `act1` (the dead-end-buffer pitfall documented in `FlashvsrSelfAttention::
//     forward_dynamic_fhw`).
//  3. The reference's warm-up branch is then a plain special case, not a structural variant: feeding
//     `video_clip = frame0 repeated kInputFrames times` reproduces `clip_idx==0` BIT-EXACTLY (its
//     4-frame prepend plus conv1's 2-frame replicate pad is six copies of frame 0), leaving the
//     conv2 state correctly primed. That first call's `lq_latents` are garbage (the Variable is
//     still at its zero init) and the host discards them.
class OV_PIPELINE_MODELING_API FlashvsrLqProjInModule : public Module {
public:
    FlashvsrLqProjInModule(BuilderContext& ctx,
                     const FlashvsrLqProjInConfig& cfg,
                     int64_t video_height,
                     int64_t video_width,
                     Module* parent = nullptr);

    // `video_clip`: the `kInputFrames`-frame source window (see reason 1 above -- it already
    // carries conv1's history, so no temporal padding/prepend happens here). `cache2_in`: the
    // `ReadValue` output for `kCacheConv2State`. Writes the next conv2 state to `cache2_out` (for
    // the caller's `Assign`) and one `lq_latents` tensor per `layer_num` linear head.
    void forward(const Tensor& video_clip,
                 const Tensor& cache2_in,
                 Tensor* cache2_out,
                 std::vector<Tensor>* lq_latents) const;

    int32_t layer_num() const { return cfg_.layer_num; }

    // Fixed geometry constants from `Causal_LQ4x_Proj.__init__` (ff=1, hh=16, ww=16); not part of
    // the JSON config (the reference hardcodes them). Public so the factory function can size the
    // `kCacheConv2State` Variable and the `video_clip` Parameter without duplicating magic numbers.
    // Shared with the streaming runtime (runtime/modeling_flashvsr_lq_proj_in.hpp).
    static constexpr int32_t kPixelShuffleFf = FlashvsrLqProjIn::kPixelShuffleFf;
    static constexpr int32_t kPixelShuffleHh = FlashvsrLqProjIn::kPixelShuffleHh;
    static constexpr int32_t kPixelShuffleWw = FlashvsrLqProjIn::kPixelShuffleWw;
    static constexpr int32_t kHiddenDim1 = FlashvsrLqProjIn::kHiddenDim1;
    static constexpr int32_t kHiddenDim2 = FlashvsrLqProjIn::kHiddenDim2;
    static constexpr int32_t kCacheT = FlashvsrLqProjIn::kCacheT;
    static constexpr int32_t kConvKernelT = FlashvsrLqProjIn::kConvKernelT;
    static constexpr int32_t kConvKernelHw = FlashvsrLqProjIn::kConvKernelHw;
    static constexpr int32_t kInputFrames = FlashvsrLqProjIn::kInputFrames;

private:
    Tensor pixel_shuffle(const Tensor& video) const;

    FlashvsrLqProjInConfig cfg_;

    WeightParameter* conv1_weight_ = nullptr;
    WeightParameter* conv1_bias_ = nullptr;
    WeightParameter* conv2_weight_ = nullptr;
    WeightParameter* conv2_bias_ = nullptr;

    FlashvsrChannelRMSNorm norm1_;
    FlashvsrChannelRMSNorm norm2_;

    std::vector<WeightParameter*> linear_weight_params_;
    std::vector<WeightParameter*> linear_bias_params_;
};

// `video_height`/`video_width` are only a *nominal* build-time profile used for D1's legal-shape
// sanity check (see D2 note above the class); since D2, the `video_clip` `Parameter` and the
// `kCacheConv2State` Variable declare dynamic `H`/`W` (and derived `hh`/`ww`) dims, so the SAME
// compiled model runs at any input resolution that is a multiple of `kPixelShuffleHh`/
// `kPixelShuffleWw` -- not just the one passed here at build time (128 for the `tiny` capture
// profile, 768 for `prod`).
//
// The produced graph has exactly ONE Parameter (`video_clip`, `(1, in_dim, kInputFrames, H, W)`),
// `layer_num` Results (`lq_latents.<i>`) and one `Assign` sink. Callers MUST drive a whole
// streaming run through a single `ov::InferRequest` (the conv2 Variable auto-carries across
// `infer()` calls) and MUST start an unrelated run from a FRESH request (or `reset_state()`), the
// same contract the `dit` role's own cache Variables already impose.
OV_PIPELINE_MODELING_API std::shared_ptr<ov::Model> create_flashvsr_lq_proj_in_model(
    const FlashvsrConfig& cfg,
    ov::pipeline::modeling::weights::WeightSource& source,
    ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
    int64_t video_height = 128,
    int64_t video_width = 128);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
