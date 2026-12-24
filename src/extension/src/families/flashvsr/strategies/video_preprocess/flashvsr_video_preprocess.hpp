// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// FlashVSR strategy of the `VideoPreprocessModule` capability (model_type `flashvsr`).
//
// Converts the canonical decoded-video layout (`[F, H, W, 3]` u8 RGB) into the NCTHW clip the denoiser and
// tc_decoder consume -- `(1, 3, F', H, W)` u8, still at SOURCE resolution -- plus the `video_geometry` vector that
// tells those consumers how to upscale it (bicubic target, centre crop). The upscale itself is applied per window
// by each consumer's gather graph, so the multi-GB upscaled clip never exists:
//   1. compute the upscale geometry -- bicubic target from `scale` (or `target_width`/`target_height` when both are
//      set), then the centre crop to the largest `size_multiple` grid that fits,
//   2. repeat the last frame `tail_repeat` times and truncate the frame count to `frame_multiple * n + 1`,
//   3. stack into `(1, 3, F', H, W)` u8 (layout change and frame alignment only).

#pragma once

#include "capabilities/capability.hpp"
#include "engine/schema/module_spec.hpp"

#include <cstddef>
#include <utility>

namespace ov {
namespace pipeline {
namespace flashvsr {

class FlashvsrVideoPreprocess final : public CapabilityStrategy {
public:
    static constexpr const char* kModelType = "flashvsr";

    /// Everything FlashVSR adds to the capability's common spec.
    static void extend_spec(ModuleSpec& spec);

    explicit FlashvsrVideoPreprocess(ModuleHost& host);
    ~FlashvsrVideoPreprocess() override;

    /// Resolves/validates params only; this module owns no model.
    bool initialize() override;

    /// `raw_data` is allocated and filled by this module and no compiled model is involved, so the engine's detach
    /// clone would only duplicate the source clip.
    bool outputs_need_detach() const override;

    void run() override;

private:
    /// Pre-crop upscaled size for a `[src_h, src_w]` frame: a non-zero `requested_*` (runtime `out_w`/`out_h`) wins,
    /// then `target_width`/`target_height` when both are set, otherwise `scale` applied to `src_h`/`src_w`.
    std::pair<size_t, size_t> compute_upscaled_size(size_t src_h,
                                                    size_t src_w,
                                                    size_t requested_h,
                                                    size_t requested_w) const;

    /// Optional `out_w`/`out_h` inputs of this run as `{out_h, out_w}`; absent, empty and 0 mean "YAML default" and
    /// yield `{0, 0}`. Throws on a negative value, on only one of the two being non-zero, and on a value that is not
    /// a multiple of `size_multiple`.
    std::pair<size_t, size_t> read_requested_output_size();

    /// `[F, H, W, 3]` u8 RGB -> `(1, 3, out_frames, H, W)` u8 NCTHW, replicating the last source frame for every
    /// output frame past the end.
    static ov::Tensor build_source_clip(const ov::Tensor& frames, size_t out_frames);

    void clear_outputs();

    ModuleHost& m_host;
    double m_scale = 4.0;
    size_t m_target_width = 0;   // 0 == unset; use `scale` instead
    size_t m_target_height = 0;  // 0 == unset; use `scale` instead
    size_t m_size_multiple = 128;
    size_t m_frame_multiple = 8;
    size_t m_tail_repeat = 4;
    size_t m_min_frames = 33;
};

}  // namespace flashvsr
}  // namespace pipeline
}  // namespace ov
