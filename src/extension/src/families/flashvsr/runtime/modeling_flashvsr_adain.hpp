// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "modeling/visibility.hpp"

#include <memory>

namespace ov {
class Model;
}  // namespace ov

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Parameter/result tensor names for the `adain_color_fix` role's SINGLE graph (see
// `create_flashvsr_adain_color_fix_model`).
//
// There is no `clip_lo`/`clip_hi` Parameter pair: both bounds are baked into the graph as
// `ov::op::v0::Clamp` attributes at build time (the only call site uses the reference's own
// `clip_range=(-1, 1)`), so a runtime change of the clip range needs a rebuild -- a deliberate
// trade, since a `Clamp` with constant attributes fuses into the preceding elementwise chain on
// both `intel_cpu` and `intel_gpu` while a pair of `Minimum`/`Maximum` fed by Parameters does not.
struct FlashvsrAdainIO {
    static constexpr const char* kContent = "content";  // (1, C, T, H, W) f32
    // (1, C, S, H, W) f32 with `S >= T`; only the LEADING `T` frames are read -- the graph slices
    // the prefix itself (see the factory's doc comment), so the caller hands over the whole
    // `lq_video` rather than materializing a full-size leading-frames copy of it.
    static constexpr const char* kStyle = "style";
    static constexpr const char* kOut = "out";  // (1, C, T, H, W) f32
};

// GRAPH form of `flashvsr_adain_color_fix` (`flashvsr_streaming_runtime.hpp`), i.e. of
// `frames_pre_color_fix.py::TorchColorCorrectorWavelet.forward(..., method="adain")` /
// `flashvsr_tiny.py::_adain`+`_calc_mean_std`. Semantics are identical to that host function: for
// every `(frame, channel)` pair independently, the `content` plane is re-standardized to the
// matching `style` plane's spatial statistics,
//   `out = clamp((content - c_mean) / sqrt(c_var + 1e-5) * sqrt(s_var + 1e-5) + s_mean,
//                clip_lo, clip_hi)`,
// with `c_mean`/`c_var` and `s_mean`/`s_var` the mean and POPULATION variance over the trailing
// `(H, W)` plane only (each frame gets its own statistics pair -- they are never shared across the
// clip).
//
// WHY THIS EXISTS AT ALL, given the host function already does the same thing: the host version
// dereferences `style.data<float>()`, which forces the `style` tensor -- the full `lq_video`, ~3.2
// GB at production resolutions -- onto the host, purely to compute two scalars per plane. As a
// graph, `style` stays in device memory and only the compiled reduction ever touches it.
//
// NUMERIC DIFFERENCE FROM THE HOST REFERENCE (documented per the honesty requirement, and covered
// by an explicit tolerance in `tests/cpp/modeling/modeling_flashvsr_adain.cpp` rather than papered
// over): the host function accumulates its means and variances in `double`; this graph accumulates
// in `f32` throughout, because a graph-level `f64` reduction would defeat the whole point (it costs
// a `Convert` of the very tensor we are trying not to materialize, and `f64` is not a first-class
// device type on either plugin). The two therefore agree only to an `atol + rtol*|expected|`
// tolerance, not bit-exactly. The residual is ordinary reduction-rounding noise and is NOT
// amplified in the normal case (`c_std` and `s_std` are of comparable magnitude, so the mean errors
// largely divide out); it IS amplified, by `s_std / sqrt(1e-5)` ~= 300x for unit-scale `style`, on
// planes whose content variance is far below the `1e-5` epsilon -- see the test's own
// near-constant-plane case for the measured budget there.
//
// The variance is computed in the reference's own TWO-PASS form (`var = mean((x - mean)^2)`), NOT
// the algebraically equivalent one-pass `E[x^2] - E[x]^2`: the latter cancels two large, nearly
// equal quantities and in `f32` loses most of the significand for small-variance planes -- and can
// even produce a slightly NEGATIVE variance, which `Sqrt` would then turn into a NaN that the
// `+1e-5` epsilon is too small to prevent. The extra pass costs one more reduction over a tensor
// that is already resident on the device.
//
// The produced graph has exactly TWO Parameters (`kContent`, `kStyle`) and ONE Result (`kOut`),
// no weights and no `Variable`/`Assign` state, so a single `ov::InferRequest` can be reused freely
// across unrelated runs (unlike the `lq_proj_in`/`dit` roles' stateful graphs). BOTH Parameters
// declare a fully dynamic rank-5 shape, so ONE compilation serves every resolution and frame count:
// `T` is derived from `ShapeOf(content)` at graph level and drives an `ov::op::v8::Slice` that
// takes `style`'s leading `T` frames along axis 2. `clip_lo`/`clip_hi` default to the reference's
// `clip_range=(-1, 1)`, matching the host function's own defaults.
OV_PIPELINE_MODELING_API std::shared_ptr<ov::Model> create_flashvsr_adain_color_fix_model(float clip_lo = -1.0f,
                                                                                          float clip_hi = 1.0f);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
