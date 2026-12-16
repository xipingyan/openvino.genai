// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
// Single source of truth for the FlashVSR IR bundle's file stems and generated metadata
// filenames. The exporter (the `ovmx_model_convert` flashvsr exporter)
// and the runtime consumers (`FlashvsrDenoiser`,
// `FlashvsrTcDecoder`) reference THIS header, so a stem can never drift between producer and
// consumer.
//
// These values are part of the on-disk bundle contract: renaming one invalidates every previously
// exported bundle.
#pragma once
#include <string_view>
namespace ov::pipeline::modeling::models {
// <bundle>/<stem>.xml + <bundle>/<stem>.bin
inline constexpr std::string_view kFlashvsrIrStemLqProjIn = "lq_proj_in";
inline constexpr std::string_view kFlashvsrIrStemDit = "dit";
inline constexpr std::string_view kFlashvsrIrStemTcDecoder = "tc_decoder";

// Generated (not copied) bundle metadata, emitted alongside the three IRs.
inline constexpr std::string_view kFlashvsrBundleConfigJson = "config.json";
inline constexpr std::string_view kFlashvsrBundleTcDecoderLayersJson = "tcdecoder_layers.json";
inline constexpr std::string_view kFlashvsrBundleRopeFreqs = "rope_freqs.f32.safetensors";
}  // namespace ov::pipeline::modeling::models
