// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "families/flashvsr/runtime/modeling_flashvsr_config.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <map>
#include <openvino/runtime/tensor.hpp>
#include <string>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

// Everything an IR exporter needs, assembled directly from the ORIGINAL upstream FlashVSR
// v1.1 checkpoint directory -- no Python pre-conversion pass.
//
// The released checkpoint only ships three weight files
//     diffusion_pytorch_model_streaming_dmd.safetensors   (the DiT, 825 keys, already f32)
//     LQ_proj_in.ckpt                                     (torch zip+pickle)
//     TCDecoder.ckpt                                      (torch zip+pickle)
// plus a 30-byte `config.json` that carries nothing but `{"model_type": "flashvsr"}`. The four
// remaining inputs the graph builders expect are all DERIVED rather than stored:
//
//   * `time_embed` (`block<NN>.{shift,scale,gate}_{msa,mlp}`, `head.{shift,scale}`) -- this family
//     is a one-step DMD denoiser with a fixed `timestep=1000`, so the AdaLN modulation collapses to
//     constants: `t = time_embedding(sinusoidal_embedding_1d(freq_dim, 1000))`,
//     `t_mod = time_projection(t)`, then `(block.modulation + t_mod).chunk(6)` per block and
//     `(head.modulation + t.unsqueeze(1)).chunk(2)` for the head.
//   * `cross_attn_kv` (`block<NN>.cache_k`/`cache_v`) -- the prompt is fixed, so every block's
//     cross-attention K/V is a constant too: `ctx = text_embedding(posi_prompt)`, then
//     `cache_k = norm_k(k(ctx))`, `cache_v = v(ctx)`. `posi_prompt.pth` lives OUTSIDE the
//     checkpoint directory in the upstream layout (`examples/WanVSR/prompt_tensor/`), so it is
//     searched for next to and one level above `<model_dir>`, or supplied explicitly.
//   * `rope_freqs` -- pure math (`precompute_freqs_cis_3d(head_dim=128)`), no weights involved.
//   * `tcdecoder_layers.json` -- the decoder's 27-op schedule is fully determined by
//     `build_tcdecoder(new_channels=[512,256,128,128], new_latent_channels=784)`; it is generated
//     here rather than read from disk.
//
// All tensors are returned as f32 except `rope`, which stays f64 to match the bundle contract
// (`FlashvsrDenoiser` asserts the rope table is f64 and casts on load).
// These offline-only helpers are linked from the static pipeline_checkpoint_io library, not the modeling SDK DLL.

// The weight-free part of the assembly. Everything here is synthesized from compiled-in constants
// (the checkpoint's own config.json is only a `{"model_type": "flashvsr"}` stub), so it is safe to build
// during an exporter's planning phase (which must not touch weights, build graphs, or query devices).
struct FlashvsrOriginalMetadata {
    FlashvsrConfig config;
    nlohmann::json config_json;    // written to <bundle>/config.json
    nlohmann::json schedule_json;  // written to <bundle>/tcdecoder_layers.json
};

// True when `model_dir` holds the upstream released DiT checkpoint
// (`diffusion_pytorch_model_streaming_dmd.safetensors`). Only that file is checked; the other inputs are
// validated per sub-model by the exporter's plan().
bool is_original_checkpoint_layout(const std::filesystem::path& model_dir);

// Weight-free; safe to call from an exporter's planning phase.
FlashvsrOriginalMetadata build_flashvsr_original_metadata();

// Pure math (`precompute_freqs_cis_3d(head_dim=128)`); no weights are read. f64, per the bundle
// contract.
std::map<std::string, ov::Tensor> build_flashvsr_original_rope_tables();

// Locates `posi_prompt.pth`. A non-empty `override_path` must exist and is returned as is; otherwise the
// usual upstream locations next to / one level above `model_dir` are searched. Throws (naming the
// candidates tried and the `--prompt` / `-D prompt_path` escape hatch) when nothing is found. Only checks
// existence -- the file is not read, so it is safe to call from an exporter's planning phase.
std::filesystem::path resolve_flashvsr_original_prompt_tensor(const std::filesystem::path& model_dir,
                                                              const std::filesystem::path& override_path);

// The DiT's own 825 keys plus the derived AdaLN (`time_embed`) and cross-attention K/V constants.
// `prompt_tensor_override` may be empty, in which case the usual upstream locations are searched.
std::map<std::string, ov::Tensor> load_flashvsr_original_dit_weights(
    const std::filesystem::path& model_dir, const std::filesystem::path& prompt_tensor_override);

std::map<std::string, ov::Tensor> load_flashvsr_original_lq_proj_in_weights(const std::filesystem::path& model_dir);

std::map<std::string, ov::Tensor> load_flashvsr_original_tc_decoder_weights(const std::filesystem::path& model_dir);

// Minimal safetensors writer (8-byte little-endian header length, JSON header, packed data), used
// to emit the derived rope table into the bundle. Only f32/f64 are supported, which is all this
// family needs.
void write_safetensors(const std::map<std::string, ov::Tensor>& tensors, const std::filesystem::path& path);

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
