// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The `video_geometry` port contract, shared by every consumer of
// `VideoPreprocessModule_FlashVSR::raw_data`.
//
// Since the bicubic upscale moved out of the preprocess module and into each consumer's
// `FlashvsrTimeGather` (see `create_flashvsr_source_gather_model` for why), `raw_data` carries a
// SOURCE-resolution u8 clip and the transform needed to turn one of its windows into the pixels the
// models expect travels alongside it, on the `video_geometry` port. This header is the single place
// that knows the packing, so `denoiser_loop` and `vae_decoder` cannot drift apart on it.

#pragma once

#include "families/flashvsr/runtime/modeling_flashvsr_time_gather.hpp"

#include <cstdint>
#include <openvino/core/except.hpp>
#include <string>
#include <vector>

namespace ov::pipeline::flashvsr {

/// Field order of the `video_geometry` VecInt64 port, as produced by
/// `VideoPreprocessModule_FlashVSR::run_video()`.
enum class VideoGeometryField : size_t {
    UP_H = 0,
    UP_W = 1,
    CROP_TOP = 2,
    CROP_LEFT = 3,
    OUT_H = 4,
    OUT_W = 5,
    COUNT = 6,
};

/// Unpacks the port payload, rejecting a malformed one at the module boundary rather than letting a
/// nonsensical geometry reach a graph builder. `module_name` only shapes the error message.
inline modeling::models::FlashvsrResizeGeometry parse_video_geometry(const std::vector<int64_t>& packed,
                                                                     const std::string& module_name) {
    OPENVINO_ASSERT(packed.size() == static_cast<size_t>(VideoGeometryField::COUNT),
                    "Module[",
                    module_name,
                    "] (flashvsr): 'video_geometry' must hold exactly ",
                    static_cast<size_t>(VideoGeometryField::COUNT),
                    " entries {up_h, up_w, crop_top, crop_left, out_h, out_w}, got ",
                    packed.size());
    modeling::models::FlashvsrResizeGeometry geometry;
    geometry.up_h = packed[static_cast<size_t>(VideoGeometryField::UP_H)];
    geometry.up_w = packed[static_cast<size_t>(VideoGeometryField::UP_W)];
    geometry.crop_top = packed[static_cast<size_t>(VideoGeometryField::CROP_TOP)];
    geometry.crop_left = packed[static_cast<size_t>(VideoGeometryField::CROP_LEFT)];
    geometry.out_h = packed[static_cast<size_t>(VideoGeometryField::OUT_H)];
    geometry.out_w = packed[static_cast<size_t>(VideoGeometryField::OUT_W)];
    OPENVINO_ASSERT(geometry.valid(),
                    "Module[",
                    module_name,
                    "] (flashvsr): 'video_geometry' is inconsistent -- up=",
                    geometry.up_w,
                    "x",
                    geometry.up_h,
                    ", crop origin=",
                    geometry.crop_left,
                    ",",
                    geometry.crop_top,
                    ", out=",
                    geometry.out_w,
                    "x",
                    geometry.out_h);
    return geometry;
}

/// Human-readable form for the one-line summary each consumer logs.
inline std::string describe(const modeling::models::FlashvsrResizeGeometry& geometry) {
    return std::to_string(geometry.up_w) + "x" + std::to_string(geometry.up_h) + " upscale, crop +" +
           std::to_string(geometry.crop_left) + "," + std::to_string(geometry.crop_top) + " -> " +
           std::to_string(geometry.out_w) + "x" + std::to_string(geometry.out_h);
}

}  // namespace ov::pipeline::flashvsr
