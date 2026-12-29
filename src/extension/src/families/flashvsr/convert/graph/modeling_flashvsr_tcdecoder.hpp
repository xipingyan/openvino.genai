// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "modeling/builder_context.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_config.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_tcdecoder.hpp"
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

// `TAEHV.decode_video(parallel=False)` (`$DATA/torch_ref/TCDecoder.py`) -- the `tc_decoder` role.
// Driven directly from `config/tcdecoder_layers.json`'s resolved 27-op schedule;
// never re-derives the procedurally-deepened topology from
// scratch. Reproduces `apply_model_with_memblocks`'s depth-first work-queue traversal (the
// reference's `insert(0, ...)` + `pop(0)` is a LIFO stack, NOT a FIFO queue -- see the .cpp's
// design note) at GRAPH-BUILD time, not runtime, since the number of input latent timesteps `T` is
// a static, per-compiled-graph constant (mirrors the `dit` role's own two-graph-per-shape
// decision).
class OV_PIPELINE_MODELING_API FlashvsrTcDecoder : public Module {
public:
    FlashvsrTcDecoder(BuilderContext& ctx, const FlashvsrTcDecoderConfig& cfg, Module* parent = nullptr);

    // `latents_chunk`: (1, latent_channels, T, h, w), NCTHW -- same layout as `dit`'s own
    // `cur_latents` output (the reference's `decode_video` caller does the NCTHW->NTCHW transpose
    // itself right before the call; done internally here instead, so this role's input matches
    // what `dit` already produces without an extra pipeline-glue transpose).
    // `cond_video`: (1, 3, F_cond, H, W), NCTHW, raw LQ video slice; `F_cond` MUST equal
    // `T * pixel_shuffle_ff` exactly (=32 for T=8 at the tiny profile) -- the reference's
    // `PixelShuffle3d` has an `F % ff != 0` replicate-pad fallback for a misaligned `F_cond`, which
    // is intentionally NOT implemented here (no golden capture exercises it; see the .cpp for the
    // scope note) -- callers must pre-align `F_cond` themselves.
    // `mem_in`: nullptr for the very first call after a fresh `clean_mem()` (matches
    // `TAEHV.__init__`'s `self.mem = [None] * len(self.decoder)`; every recurrent op's `past`
    // starts at zero, and `frames_to_trim` is applied to the output -- matches
    // `decode_video`'s own `trim_flag = self.mem[-8] is None` check). Otherwise must point at
    // exactly `cfg.mem_state_indices.size()` entries (one per recurrent op, schedule order), each
    // the previous call's corresponding `mem_out` entry; no trimming is applied in this case.
    // `mem_out` must be non-null; appends exactly `cfg.mem_state_indices.size()` freshly-written
    // mem tensors (schedule order).
    Tensor forward(const Tensor& latents_chunk,
                   const Tensor& cond_video,
                   const std::vector<Tensor>* mem_in,
                   std::vector<Tensor>* mem_out) const;

    // Static (channels, H, W) shape per mem slot (schedule order), derived by walking the schedule
    // and tracking the cumulative `Upsample` spatial scale up to each `MemBlock` -- used by the
    // factory functions below for each mem slot's channel count and for the published
    // `kRtInfoMemStateSpatialScale`, rather than leaving the consumer to re-walk the schedule.
    std::vector<ov::Shape> mem_state_shapes(int64_t latent_height, int64_t latent_width) const;

private:
    struct LayerSpec {
        std::string cls;
        int32_t mem_slot = -1;  // index into cfg_.mem_state_indices / mem_in/mem_out; -1 if N/A.
        int32_t in_channels = 0;
        int32_t out_channels = 0;
        int32_t kernel = 3;
        int32_t padding = 1;
        bool has_bias = false;
        int32_t tgrow_or_upsample_scale = 1;
        bool mem_has_skip_conv = false;
    };

    Tensor pixel_shuffle_cond(const Tensor& cond, int64_t num_latent_frames) const;
    Tensor apply_memblock(size_t layer_index, const Tensor& x, const Tensor& past) const;
    Tensor apply_tgrow(size_t layer_index, const Tensor& x) const;
    // One `.chunk(stride, dim=1)` slice of `apply_tgrow`'s output, produced directly by convolving
    // with the matching slice of the TGrow weight's OUTPUT-channel axis (see the .cpp).
    Tensor apply_tgrow_chunk(size_t layer_index, const Tensor& x, int32_t chunk) const;
    Tensor apply_simple(size_t layer_index, const Tensor& x) const;

    FlashvsrTcDecoderConfig cfg_;
    std::vector<LayerSpec> layers_;

    // Populated per-layer only for the classes that use them (see .cpp constructor).
    std::vector<WeightParameter*> weight_;        // Conv2d/IdentityConv2d/TGrow weight; MemBlock's conv.0.weight
    std::vector<WeightParameter*> bias_;          // Conv2d bias (if any); MemBlock's conv.0.bias
    std::vector<WeightParameter*> conv2_weight_;  // MemBlock only
    std::vector<WeightParameter*> conv2_bias_;
    std::vector<WeightParameter*> conv4_weight_;
    std::vector<WeightParameter*> conv4_bias_;
    std::vector<WeightParameter*> skip_weight_;  // MemBlock only, when mem_has_skip_conv
};

// `num_latent_frames`/`latent_height`/`latent_width` fix the compiled graph's shapes at trace time
// (the DFS unrolling below needs `num_latent_frames` as a static constant, not a runtime shape
// query -- see the class doc comment). Builds the "first call" graph: no incoming mem state
// (every recurrent op starts from zero, matching a fresh `clean_mem()`), `frames_to_trim` applied,
// and the outgoing state exposed as plain `mem_state_out.*` `Result`s.
OV_PIPELINE_MODELING_API std::shared_ptr<ov::Model> create_flashvsr_tc_decoder_first_model(
    const FlashvsrConfig& cfg,
    ov::pipeline::modeling::weights::WeightSource& source,
    ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
    int64_t num_latent_frames,
    int64_t latent_height,
    int64_t latent_width);

// Builds the "steady state" graph: the mem state of each recurrent op (in
// `cfg.tc_decoder.mem_state_indices` order) is a stateful `Variable` named
// `FlashvsrTcDecoderIO::kMemStateVariablePrefix + slot`, so the graph has only `latents_chunk` /
// `cond_video` as inputs and only `frames` as an output. No trimming is applied (matches
// `decode_video`'s own `trim_flag` being false on every call after the first).
//
// The caller MUST seed every state with correctly-shaped zeros before the first inference of a
// clip (`ov::InferRequest::query_state()` + `VariableState::set_state`), exactly as
// `prime_lq_proj_in` does for the `lq_proj_in` role. The `ReadValue` initializers here are 1x1
// spatial PLACEHOLDERS, not usable values -- see the .cpp for why they cannot be
// `ShapeOf`-derived. An unseeded run fails loudly on a spatial-dim mismatch inside the first
// `MemBlock`'s `Concat` rather than silently decoding from garbage.
OV_PIPELINE_MODELING_API std::shared_ptr<ov::Model> create_flashvsr_tc_decoder_model(
    const FlashvsrConfig& cfg,
    ov::pipeline::modeling::weights::WeightSource& source,
    ov::pipeline::modeling::weights::WeightFinalizer& finalizer,
    int64_t num_latent_frames,
    int64_t latent_height,
    int64_t latent_width);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
