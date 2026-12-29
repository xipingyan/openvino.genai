// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/visibility.hpp"

#include <cstdint>
#include <memory>
#include <openvino/openvino.hpp>
#include <string>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Parameter/result tensor names for the standalone "clamped temporal gather" graph (see
// `create_flashvsr_time_gather_model`).
struct FlashvsrTimeGatherIO {
    // `(N, C, F, H, W)`, NCTHW, any float element type (fixed per compiled graph, see the factory's
    // `element_type` argument); every dim is dynamic.
    static constexpr const char* kVideo = "video";
    // `(out_frames)`, i64. Source frame index per OUTPUT frame, ALREADY clamped into `[0, F)` by
    // the host (`make_clamped_frame_index`) -- the graph itself performs NO clamping, so an
    // out-of-range entry is an out-of-range `Gather`, not a replicate.
    static constexpr const char* kFrameIndex = "frame_index";
    // `(N, C, out_frames, H, W)` -- `video` with its temporal axis replaced by the gathered one.
    static constexpr const char* kVideoOut = "video_out";
};

// The device-side half of the "gather frames along the temporal axis with replicate-clamped
// indices" operation that `flashvsr`'s streaming runtime (the `lq_proj_in` source window and the
// priming window) and its `tc_decoder` module (the per-call `cond_video` window) both need:
// output frame `i` is source frame `clamp(start + i, 0, F-1)` of an NCTHW tensor.
//
// WHY A GRAPH AND NOT A HOST LOOP: both call sites previously open-coded the same `std::memcpy`
// per-frame loop, which forces `src.data<float>()` -- i.e. a HOST pointer. That is fatal for a
// device-resident source (an `ov::RemoteTensor` produced by the preceding compiled model on GPU):
// it would have to be copied to host and back purely to reorder frames. Expressing the operation
// as a one-op compiled model lets the same tensor stay in device memory, and collapses the two
// duplicated host implementations into a single one whose clamping semantics cannot drift apart.
//
// The graph is FULLY dynamic (rank-5 `video` with all dims dynamic, rank-1 `frame_index`), so ONE
// compilation serves every resolution, batch/channel count, source frame count and window length --
// there is no per-shape rebuild, and no shape-dependent state, so a single compiled model can be
// shared across an entire streaming run (and across runs).
//
// Body: a single `ov::op::v8::Gather(video, frame_index, axis=2)` plus its `Result`. Model friendly
// name: `"flashvsr_time_gather"`.
OV_PIPELINE_MODELING_API std::shared_ptr<ov::Model> create_flashvsr_time_gather_model(
    const ov::element::Type& element_type = ov::element::f32);

// The source->target pixel transform that `create_flashvsr_source_gather_model` folds in after the
// temporal gather. Every field is in OUTPUT pixel space and is fixed for a whole run, which is why
// they are baked into the graph as Constants rather than exposed as Parameters.
struct FlashvsrResizeGeometry {
    int64_t up_h = 0;       // bicubic target height, BEFORE the centre crop
    int64_t up_w = 0;       // bicubic target width, BEFORE the centre crop
    int64_t crop_top = 0;   // centre-crop origin inside the (up_h, up_w) image
    int64_t crop_left = 0;  //
    int64_t out_h = 0;      // cropped, i.e. final, height -- `out_h + crop_top <= up_h`
    int64_t out_w = 0;      // cropped, i.e. final, width  -- `out_w + crop_left <= up_w`

    bool valid() const {
        return up_h > 0 && up_w > 0 && out_h > 0 && out_w > 0 && crop_top >= 0 && crop_left >= 0 &&
               crop_top + out_h <= up_h && crop_left + out_w <= up_w;
    }
};

// "Gather a window out of the RAW u8 source clip and upscale just that window."
//
// Same clamped temporal gather as `create_flashvsr_time_gather_model`, but the input is the
// SOURCE-resolution u8 clip rather than an already-upscaled f32 one, and the bicubic upscale +
// `[-1,1]` normalization + centre crop that `VideoPreprocessModule_FlashVSR` used to apply to the
// WHOLE clip are applied here, to the window only.
//
// WHY: the upscaled f32 clip is the single largest allocation in the flashvsr pipeline (~3.2 GB at
// 1920x1152x121, vs ~50 MB for the 480x288 u8 source it is derived from) and it stays resident for
// the entire run because both `denoiser_loop` and `vae_decoder` hold it. Yet NO consumer ever reads
// more than a 4-6 frame window of it at a time -- every one of them goes through this graph. Doing
// the upscale per window instead of once up front therefore removes the whole clip from the peak,
// at the cost of re-upscaling frames that appear in overlapping windows (~2.8x the pixel work of
// the single up-front pass, which is negligible next to the DiT).
//
// NUMERICS: `ov::op::v11::Interpolate` only touches the H/W axes, so it is completely independent
// across frames -- upscaling a gathered window is bit-identical to upscaling the whole clip and
// then gathering, and the op chain below is deliberately the same one, in the same order, that
// `VideoPreprocessModule_FlashVSR::compile_resize_model()` applies (`Convert` -> NCHW -> CUBIC
// `Interpolate` with PYTORCH_HALF_PIXEL / cube_coeff -0.75 -> `Clamp(0,255)` -> `(x-127.5)/127.5`
// -> centre-crop `StridedSlice`). The only reordering is that the `Gather` moved from AFTER the
// crop to BEFORE the `Convert`, which is pure frame selection either way.
//
// IO: `kVideo` is `(N, C, F, H, W)` u8 NCTHW at SOURCE resolution (all dims dynamic), `kFrameIndex`
// is the same pre-clamped i64 index vector, and `kVideoOut` is `(N, C, out_frames, out_h, out_w)`
// f32 in `[-1, 1]`. `geometry` must satisfy `FlashvsrResizeGeometry::valid()`. Model friendly name:
// `"flashvsr_source_gather"`.
//
// Unlike the plain gather above, this graph is NOT geometry-agnostic: the resize/crop constants are
// baked in, so one compilation serves one output geometry. That is the right trade here because the
// geometry is fixed for a whole run, and it keeps the runtime call signature identical.
OV_PIPELINE_MODELING_API std::shared_ptr<ov::Model> create_flashvsr_source_gather_model(
    const FlashvsrResizeGeometry& geometry);

// The host-side half, shared by every call site so the clamping rule exists exactly ONCE: returns
// `count` indices where entry `i` is `clamp(start + i, 0, src_frames - 1)`.
//
// `start` MAY be negative (and the whole window may lie entirely outside `[0, src_frames)`): a
// negative index replicates frame 0, which is precisely the reference's `mode='replicate'` leading
// temporal pad -- `PixelShuffle3d.forward`'s cond-video pad in `utils/TCDecoder.py`, and the
// streaming runtime's priming window `[-kInputFrames, 0)` (equivalent to the reference's
// `first_frame.repeat(...)` prepend). An index past the end replicates the LAST frame the same way.
//
// Asserts `count > 0 && src_frames > 0`; those are the only real constraints, since every index is
// clamped afterwards.
OV_PIPELINE_MODELING_API std::vector<int64_t> make_clamped_frame_index(int64_t start,
                                                                       int64_t count,
                                                                       int64_t src_frames);

// `make_clamped_frame_index` packed into an `element::i64` `ov::Tensor` of shape `{count}`, ready to
// hand to `FlashvsrTimeGatherIO::kFrameIndex` via `InferRequest::set_tensor`. Same preconditions.
OV_PIPELINE_MODELING_API ov::Tensor make_clamped_frame_index_tensor(int64_t start, int64_t count, int64_t src_frames);

// Owns the compiled clamped-temporal-gather graph plus its infer request -- the ONE runtime entry
// point every `flashvsr` call site uses instead of its own host `memcpy` loop (see the factory's
// doc comment above for why the host loops had to go).
//
// Because the graph is fully dynamic, a single instance serves every window length and every
// resolution for an entire run (and across runs): construct it once next to the compiled model it
// feeds, then call `gather()` per window.
//
// Default-constructed instances are unusable (no compiled model); `gather()` asserts on them. That
// exists only so the class can be a plain member of a type whose real construction happens later
// in its own constructor body.
class OV_PIPELINE_MODELING_API FlashvsrTimeGather {
public:
    FlashvsrTimeGather() = default;
    // `device`/`compile_properties` should be the SAME ones used for the model this gather feeds,
    // so the window never has to cross a device boundary on its way to the next `set_tensor`.
    FlashvsrTimeGather(ov::Core& core,
                       const std::string& device,
                       const ov::AnyMap& compile_properties = {},
                       const ov::element::Type& element_type = ov::element::f32);

    // Upscaling variant: compiles `create_flashvsr_source_gather_model(geometry)` instead, so
    // `gather()` takes a SOURCE-resolution u8 clip and returns an upscaled, normalized, cropped f32
    // window. See that factory's doc comment for why this exists. `geometry` must be `valid()`.
    FlashvsrTimeGather(ov::Core& core,
                       const std::string& device,
                       const FlashvsrResizeGeometry& geometry,
                       const ov::AnyMap& compile_properties = {});

    // Decoder-only path: compile the source gather in its consumer's GPU context.
    FlashvsrTimeGather(ov::Core& core,
                       const ov::RemoteContext& context,
                       const FlashvsrResizeGeometry& geometry,
                       const ov::AnyMap& compile_properties = {});

    // Returns a fresh `(N, C, count, H, W)` tensor holding frames `clamp(start + i, 0, F-1)` of
    // `src` (NCTHW, rank 5). `start` MAY be negative, and the whole window may lie outside
    // `[0, F)` -- see `make_clamped_frame_index`. In the upscaling variant the result is instead
    // `(N, C, count, geometry.out_h, geometry.out_w)` f32, whatever `src`'s spatial size.
    //
    // The result is OWNED BY THE CALLER and never aliases this object's infer-request memory, so it
    // can be handed straight to another `InferRequest::set_tensor` and stay valid across the next
    // `gather()` call -- exactly the guarantee the host `memcpy` helpers this replaces gave by
    // construction.
    ov::Tensor gather(const ov::Tensor& src, int64_t start, int64_t count);

    // Returns caller-owned device memory. The caller must keep the result alive through the
    // consumer infer; host readers must explicitly copy it to an ordinary tensor first.
    ov::Tensor gather_remote(const ov::Tensor& src, int64_t start, int64_t count);

    // False for a default-constructed instance (see the class comment).
    bool is_valid() const;

    // True when this instance was built with the upscaling variant, i.e. `gather()` expects a
    // source-resolution u8 clip and returns a target-resolution f32 window.
    bool upscales() const;

    // The output geometry `gather()` produces. Only meaningful when `upscales()`.
    const FlashvsrResizeGeometry& geometry() const;

private:
    ov::CompiledModel m_model;
    ov::InferRequest m_request;
    ov::RemoteContext m_remote_context;
    FlashvsrResizeGeometry m_geometry;
    bool m_upscales = false;
};

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
