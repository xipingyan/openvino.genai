// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/convert/graph/flashvsr_original_checkpoint.hpp"

#include "families/flashvsr/runtime/modeling_flashvsr_rope.hpp"
#include "safetensors_utils/safetensors_loader.hpp"
#include "safetensors_utils/safetensors_weight_source.hpp"
#include "safetensors_utils/torch_pickle_loader.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <openvino/core/except.hpp>
#include <vector>

namespace fs = std::filesystem;
namespace st = ov::pipeline::safetensors;

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

// ============================== upstream config constants ==============================
//
// Verbatim from the upstream reference (`diffsynth/models/wan_video_dit.py`'s `WanModel` args as
// instantiated by `FlashVSRTinyPipeline`, `utils/utils.py::Causal_LQ4x_Proj`,
// `utils/TCDecoder.py::build_tcdecoder`, and `infer_flashvsr_v1.1_tiny.py`'s call arguments). The
// released checkpoint's own `config.json` carries only `{"model_type": "flashvsr"}`, so these are
// not recoverable from the files and have to be pinned here.
constexpr int64_t kDitDim = 1536;
constexpr int64_t kDitNumHeads = 12;
constexpr int64_t kDitNumLayers = 30;
constexpr int64_t kDitFreqDim = 256;
constexpr int64_t kDitTextDim = 4096;
constexpr float kDitEps = 1e-6f;

nlohmann::json build_config_json() {
    return nlohmann::json{
        {"dit",
         {{"has_image_input", false},
          {"patch_size", {1, 2, 2}},
          {"in_dim", 16},
          {"dim", kDitDim},
          {"ffn_dim", 8960},
          {"freq_dim", kDitFreqDim},
          {"text_dim", kDitTextDim},
          {"out_dim", 16},
          {"num_heads", kDitNumHeads},
          {"num_layers", kDitNumLayers},
          {"eps", kDitEps}}},
        {"lq_proj_in", {{"in_dim", 3}, {"out_dim", kDitDim}, {"layer_num", 1}}},
        {"tc_decoder", {{"new_channels", {512, 256, 128, 128}}, {"new_latent_channels", 784}}},
        // NOTE: deliberately no "topk_ratio_formula" here. The topk derivation is ALGORITHM, not
        // per-checkpoint DATA -- it is identical for every FlashVSR checkpoint and is defined once,
        // executably, by `flashvsr_resolve_topk()` (modeling_flashvsr_dit.cpp). Mirroring it as a
        // JSON string would be an unexecutable, uncheckable second copy that silently rots when the
        // real function changes (the string this replaced had already drifted: it spelled out only
        // topk_ratio, omitting the `int(square_num * topk_ratio) - 1` / `max(.., 1)` tail).
        // The rule used throughout this bundle: values that VARY per checkpoint live in the JSON
        // (`sparse_ratio`/`local_range`/`kv_ratio` -- the denoiser module reads them back from it);
        // logic that is INVARIANT lives only in code.
        {"window_attention",
         {{"win", {2, 8, 8}}, {"block_tokens", 128}, {"local_range", 11}, {"kv_ratio", 3.0}, {"sparse_ratio", 2.0}}},
        {"run",
         {{"seed", 0},
          {"scale", 2.0},
          {"dtype", "bfloat16"},
          {"cfg_scale", 1.0},
          {"num_inference_steps", 1},
          {"sigma_shift", 5.0},
          {"is_full_block", false},
          {"if_buffer", true},
          {"kv_ratio", 3.0},
          {"local_range", 11},
          {"color_fix", true},
          {"color_fix_method", "adain"}}},
    };
}

// ============================== tc_decoder schedule generation ==============================
//
// Reproduces `TAEHV.__init__`'s `nn.Sequential` plus `_apply_identity_deepen(how_many_each=1, k=3)`
// (`utils/TCDecoder.py`) for `channels=[512,256,128,128]`, `latent_channels=784`,
// `decoder_time_upscale=(True,True)`, `decoder_space_upscale=(True,True,True)`. The deepening pass
// inserts an `(IdentityConv2d(k=3), ReLU)` pair after every `ReLU`, which turns the 23-op base
// sequence into the 27-op one the real checkpoint's `decoder.<i>.*` keys are numbered against.
nlohmann::json build_schedule_json() {
    const std::vector<int64_t> n_f{512, 256, 128, 128};
    constexpr int64_t kLatentChannels = 784;
    constexpr int64_t kImageChannels = 3;

    nlohmann::json ops = nlohmann::json::array();
    auto add = [&ops](const char* cls, nlohmann::json args, bool carries_mem_state = false) {
        ops.push_back(nlohmann::json{{"class", cls}, {"args", std::move(args)}, {"mem", carries_mem_state}});
    };
    auto conv = [&add](int64_t in_c, int64_t out_c, bool bias) {
        add("Conv2d",
            nlohmann::json{{"in_channels", in_c},
                           {"out_channels", out_c},
                           {"kernel_size", {3, 3}},
                           {"stride", {1, 1}},
                           {"padding", {1, 1}},
                           {"bias", bias}});
    };
    // `_apply_identity_deepen`: every ReLU is followed by an identity conv + another ReLU.
    auto relu_deepened = [&add](int64_t channels) {
        add("ReLU", nlohmann::json{{"inplace", true}});
        add("IdentityConv2d",
            nlohmann::json{{"channels", channels},
                           {"kernel_size", {3, 3}},
                           {"padding", {1, 1}},
                           {"bias", false},
                           {"init", "dirac"}});
        add("ReLU", nlohmann::json{{"inplace", true}});
    };
    auto mem_block = [&add](int64_t c) {
        add("MemBlock", nlohmann::json{{"n_in", c}, {"n_out", c}, {"has_skip_conv", false}}, /*mem=*/true);
    };
    auto upsample = [&add]() { add("Upsample", nlohmann::json{{"scale_factor", 2.0}}); };
    auto tgrow = [&add](int64_t c, int64_t stride) { add("TGrow", nlohmann::json{{"n_f", c}, {"stride", stride}}); };

    add("Clamp", nlohmann::json::object());
    conv(kLatentChannels, n_f[0], /*bias=*/true);
    relu_deepened(n_f[0]);
    for (int i = 0; i < 3; ++i) {
        mem_block(n_f[0]);
    }
    upsample();
    tgrow(n_f[0], /*stride=*/1);
    conv(n_f[0], n_f[1], /*bias=*/false);
    for (int i = 0; i < 3; ++i) {
        mem_block(n_f[1]);
    }
    upsample();
    tgrow(n_f[1], /*stride=*/2);  // decoder_time_upscale[0]
    conv(n_f[1], n_f[2], /*bias=*/false);
    for (int i = 0; i < 3; ++i) {
        mem_block(n_f[2]);
    }
    upsample();
    tgrow(n_f[2], /*stride=*/2);  // decoder_time_upscale[1]
    conv(n_f[2], n_f[3], /*bias=*/false);
    relu_deepened(n_f[3]);
    conv(n_f[3], kImageChannels, /*bias=*/true);

    nlohmann::json schedule = nlohmann::json::array();
    nlohmann::json mem_indices = nlohmann::json::array();
    for (size_t i = 0; i < ops.size(); ++i) {
        const bool mem = ops[i].at("mem").get<bool>();
        if (mem) {
            mem_indices.push_back(static_cast<int64_t>(i));
        }
        schedule.push_back(nlohmann::json{{"index", static_cast<int64_t>(i)},
                                          {"class", ops[i].at("class")},
                                          {"weight_key_prefix", "decoder." + std::to_string(i)},
                                          {"carries_mem_state", mem},
                                          {"args", ops[i].at("args")}});
    }

    return nlohmann::json{
        {"frames_to_trim", 3},  // 2**sum(decoder_time_upscale) - 1
        {"pixel_shuffle",
         {{"ff", 4},
          {"hh", 8},
          {"ww", 8},
          {"out_channels", kImageChannels * 4 * 8 * 8},
          {"concat_with_latent_channels", 16},
          {"total_concat_channels", kLatentChannels}}},
        {"num_layers", static_cast<int64_t>(schedule.size())},
        {"mem_state_indices", mem_indices},
        {"schedule", schedule},
    };
}

// ============================== host math on f32 tensors ==============================

const ov::Tensor& must_get(const std::map<std::string, ov::Tensor>& m, const std::string& key) {
    auto it = m.find(key);
    OPENVINO_ASSERT(it != m.end(), "flashvsr original checkpoint: missing weight '", key, "'");
    return it->second;
}

// `y = x @ W^T + b`. `x`: [..., in]; `W`: [out, in]; `b`: [out] or null.
ov::Tensor linear(const ov::Tensor& x, const ov::Tensor& w, const ov::Tensor* b) {
    const auto& xs = x.get_shape();
    const auto& ws = w.get_shape();
    OPENVINO_ASSERT(ws.size() == 2 && xs.back() == ws[1], "flashvsr original checkpoint: linear shape mismatch");
    const size_t in_dim = ws[1];
    const size_t out_dim = ws[0];
    const size_t rows = x.get_size() / in_dim;

    ov::Shape out_shape = xs;
    out_shape.back() = out_dim;
    ov::Tensor out(ov::element::f32, out_shape);

    const float* xp = x.data<float>();
    const float* wp = w.data<float>();
    const float* bp = (b != nullptr) ? b->data<float>() : nullptr;
    float* op = out.data<float>();

    for (size_t r = 0; r < rows; ++r) {
        const float* xr = xp + r * in_dim;
        float* orow = op + r * out_dim;
        for (size_t o = 0; o < out_dim; ++o) {
            const float* wr = wp + o * in_dim;
            float acc = (bp != nullptr) ? bp[o] : 0.0f;
            for (size_t i = 0; i < in_dim; ++i) {
                acc += xr[i] * wr[i];
            }
            orow[o] = acc;
        }
    }
    return out;
}

void silu_inplace(ov::Tensor& x) {
    float* p = x.data<float>();
    for (size_t i = 0; i < x.get_size(); ++i) {
        p[i] = p[i] / (1.0f + std::exp(-p[i]));
    }
}

// `nn.GELU(approximate='tanh')`.
void gelu_tanh_inplace(ov::Tensor& x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    float* p = x.data<float>();
    for (size_t i = 0; i < x.get_size(); ++i) {
        const float v = p[i];
        p[i] = 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
    }
}

// `wan_video_dit.py::RMSNorm.forward`: `x * rsqrt(mean(x^2, -1) + eps) * weight`, computed in f32.
ov::Tensor rms_norm_last(const ov::Tensor& x, const ov::Tensor& weight, float eps) {
    const size_t dim = x.get_shape().back();
    OPENVINO_ASSERT(weight.get_size() == dim, "flashvsr original checkpoint: rms_norm weight size mismatch");
    const size_t rows = x.get_size() / dim;
    ov::Tensor out(ov::element::f32, x.get_shape());
    const float* xp = x.data<float>();
    const float* wp = weight.data<float>();
    float* op = out.data<float>();
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = xp + r * dim;
        float* orow = op + r * dim;
        double sum_sq = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            sum_sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + eps));
        for (size_t i = 0; i < dim; ++i) {
            orow[i] = xr[i] * inv * wp[i];
        }
    }
    return out;
}

std::string block_key(int64_t index, const char* suffix) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "block%02d.%s", static_cast<int>(index), suffix);
    return std::string(buf);
}

// ============================== derived constants ==============================

// `sinusoidal_embedding_1d(dim, position)` for a single scalar position, in float64 exactly as the
// reference does before casting back.
ov::Tensor sinusoidal_embedding_1d(int64_t dim, double position) {
    const int64_t half = dim / 2;
    ov::Tensor out(ov::element::f32, ov::Shape{1, static_cast<size_t>(dim)});
    float* p = out.data<float>();
    for (int64_t i = 0; i < half; ++i) {
        const double freq = std::pow(10000.0, -static_cast<double>(i) / static_cast<double>(half));
        const double v = position * freq;
        p[i] = static_cast<float>(std::cos(v));
        p[half + i] = static_cast<float>(std::sin(v));
    }
    return out;
}

// `(a + b).chunk(n, dim=1)` for `a`/`b` shaped `[1, n, dim]` / `[1, n_or_1, dim]`.
void add_and_chunk(const ov::Tensor& modulation,
                   const ov::Tensor& t_mod,
                   const std::vector<const char*>& names,
                   int64_t block_index,
                   bool head,
                   std::map<std::string, ov::Tensor>& out) {
    const size_t n = names.size();
    const size_t dim = modulation.get_shape().back();
    OPENVINO_ASSERT(modulation.get_size() == n * dim, "flashvsr original checkpoint: modulation size mismatch");
    const float* mp = modulation.data<float>();
    const float* tp = t_mod.data<float>();
    const bool t_broadcast = (t_mod.get_size() == dim);
    for (size_t c = 0; c < n; ++c) {
        ov::Tensor chunk(ov::element::f32, ov::Shape{1, 1, dim});
        float* cp = chunk.data<float>();
        const float* trow = t_broadcast ? tp : tp + c * dim;
        for (size_t i = 0; i < dim; ++i) {
            cp[i] = mp[c * dim + i] + trow[i];
        }
        out[head ? (std::string("head.") + names[c]) : block_key(block_index, names[c])] = std::move(chunk);
    }
}

void derive_time_embed(const std::map<std::string, ov::Tensor>& dit, std::map<std::string, ov::Tensor>& out) {
    // `timestep = 1000` is the only value this one-step DMD denoiser ever sees
    // (`init_cross_kv`: `self.timestep = torch.tensor([1000.])`).
    ov::Tensor emb = sinusoidal_embedding_1d(kDitFreqDim, 1000.0);
    ov::Tensor t = linear(emb, must_get(dit, "time_embedding.0.weight"), &must_get(dit, "time_embedding.0.bias"));
    silu_inplace(t);
    t = linear(t, must_get(dit, "time_embedding.2.weight"), &must_get(dit, "time_embedding.2.bias"));  // [1, dim]

    ov::Tensor t_act(ov::element::f32, t.get_shape());
    std::memcpy(t_act.data(), t.data(), t.get_byte_size());
    silu_inplace(t_act);
    ov::Tensor t_mod =
        linear(t_act, must_get(dit, "time_projection.1.weight"), &must_get(dit, "time_projection.1.bias"));
    // `unflatten(1, (6, dim))`
    t_mod.set_shape(ov::Shape{1, 6, static_cast<size_t>(kDitDim)});

    const std::vector<const char*> block_names{
        "shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"};
    for (int64_t i = 0; i < kDitNumLayers; ++i) {
        add_and_chunk(must_get(dit, "blocks." + std::to_string(i) + ".modulation"),
                      t_mod,
                      block_names,
                      i,
                      /*head=*/false,
                      out);
    }
    // `Head.forward`: `(self.modulation + t_mod).chunk(2, dim=1)` where the head is called with the
    // raw `t` (`x = dit.head(x, t)`), broadcast over the 2-chunk axis.
    add_and_chunk(must_get(dit, "head.modulation"), t, {"shift", "scale"}, /*block_index=*/0, /*head=*/true, out);
}

void derive_cross_attn_kv(const std::map<std::string, ov::Tensor>& dit,
                          const ov::Tensor& posi_prompt_f32,
                          std::map<std::string, ov::Tensor>& out) {
    // `WanModel.reinit_cross_kv`: `ctx = text_embedding(new_context)`, then per block
    // `cache_k = norm_k(k(ctx))`, `cache_v = v(ctx)`.
    ov::Tensor ctx =
        linear(posi_prompt_f32, must_get(dit, "text_embedding.0.weight"), &must_get(dit, "text_embedding.0.bias"));
    gelu_tanh_inplace(ctx);
    ctx = linear(ctx, must_get(dit, "text_embedding.2.weight"), &must_get(dit, "text_embedding.2.bias"));

    for (int64_t i = 0; i < kDitNumLayers; ++i) {
        const std::string p = "blocks." + std::to_string(i) + ".cross_attn.";
        ov::Tensor k = linear(ctx, must_get(dit, p + "k.weight"), &must_get(dit, p + "k.bias"));
        out[block_key(i, "cache_k")] = rms_norm_last(k, must_get(dit, p + "norm_k.weight"), kDitEps);
        out[block_key(i, "cache_v")] = linear(ctx, must_get(dit, p + "v.weight"), &must_get(dit, p + "v.bias"));
    }
}

// `precompute_freqs_cis(dim, end, theta)` split into real cos/sin tables, f64 (the bundle contract:
// `FlashvsrDenoiser` asserts f64 and casts on load).
void add_rope_axis(
    const char* cos_name, const char* sin_name, int64_t dim, int64_t rows, std::map<std::string, ov::Tensor>& out) {
    const int64_t band = dim / 2;
    ov::Tensor cos_t(ov::element::f64, ov::Shape{static_cast<size_t>(rows), static_cast<size_t>(band)});
    ov::Tensor sin_t(ov::element::f64, ov::Shape{static_cast<size_t>(rows), static_cast<size_t>(band)});
    double* cp = cos_t.data<double>();
    double* sp = sin_t.data<double>();
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t j = 0; j < band; ++j) {
            const double freq = 1.0 / std::pow(10000.0, static_cast<double>(2 * j) / static_cast<double>(dim));
            const double angle = static_cast<double>(r) * freq;
            cp[r * band + j] = std::cos(angle);
            sp[r * band + j] = std::sin(angle);
        }
    }
    out[cos_name] = std::move(cos_t);
    out[sin_name] = std::move(sin_t);
}

std::map<std::string, ov::Tensor> build_rope_tables() {
    // `precompute_freqs_cis_3d(head_dim)`: f gets `dim - 2*(dim//3)`, h/w get `dim//3` each.
    constexpr int64_t kMaxPositions = models::kFlashvsrRopeTableRows;  // temporal rows: F <= 4104 frames
    const int64_t head_dim = kDitDim / kDitNumHeads;
    const int64_t third = head_dim / 3;
    std::map<std::string, ov::Tensor> out;
    add_rope_axis("f_cos", "f_sin", head_dim - 2 * third, kMaxPositions, out);
    add_rope_axis("h_cos", "h_sin", third, kMaxPositions, out);
    add_rope_axis("w_cos", "w_sin", third, kMaxPositions, out);
    return out;
}

std::map<std::string, ov::Tensor> load_safetensors_as_f32(const fs::path& path) {
    OPENVINO_ASSERT(fs::exists(path), "flashvsr original checkpoint: missing '", path.string(), "'");
    auto data = st::load_safetensors_file(path);
    st::SafetensorsWeightSource source(std::move(data));
    std::map<std::string, ov::Tensor> out;
    for (const auto& key : source.keys()) {
        out[key] = st::torch_tensor_to_f32(source.get_tensor(key));
    }
    return out;
}

std::map<std::string, ov::Tensor> load_torch_ckpt_as_f32(const fs::path& path) {
    OPENVINO_ASSERT(fs::exists(path), "flashvsr original checkpoint: missing '", path.string(), "'");
    auto raw = st::load_torch_checkpoint(path);
    std::map<std::string, ov::Tensor> out;
    for (auto& [key, tensor] : raw) {
        out[key] = st::torch_tensor_to_f32(tensor);
    }
    return out;
}

}  // namespace

fs::path resolve_flashvsr_original_prompt_tensor(const fs::path& model_dir, const fs::path& override_path) {
    if (!override_path.empty()) {
        OPENVINO_ASSERT(fs::exists(override_path),
                        "flashvsr original checkpoint: prompt tensor '",
                        override_path.string(),
                        "' (from -D prompt_path / --prompt) does not exist");
        return override_path;
    }
    // Upstream keeps the prompt tensor OUTSIDE the checkpoint directory
    // (`examples/WanVSR/prompt_tensor/posi_prompt.pth`, i.e. one level above `FlashVSR-v1.1/`).
    // Normalize first: a trailing slash would otherwise make `parent_path()` a no-op.
    const fs::path base = fs::weakly_canonical(model_dir);
    const std::vector<fs::path> candidates{
        base / "posi_prompt.pth",
        base / "prompt_tensor" / "posi_prompt.pth",
        base.parent_path() / "prompt_tensor" / "posi_prompt.pth",
        base.parent_path() / "posi_prompt.pth",
    };
    for (const auto& c : candidates) {
        if (fs::exists(c)) {
            return c;
        }
    }
    std::string tried;
    for (const auto& c : candidates) {
        tried += "\n  " + c.string();
    }
    OPENVINO_THROW(
        "flashvsr original checkpoint: could not find posi_prompt.pth (needed to derive every "
        "block's frozen cross-attention K/V; it is not part of the Hugging Face checkpoint, upstream keeps it in "
        "examples/WanVSR/prompt_tensor/). Tried:",
        tried,
        "\nPass it explicitly with --prompt <path/to/posi_prompt.pth> (or -D prompt_path=<path>).");
}

bool is_original_checkpoint_layout(const fs::path& model_dir) {
    return fs::exists(model_dir / "diffusion_pytorch_model_streaming_dmd.safetensors");
}

FlashvsrOriginalMetadata build_flashvsr_original_metadata() {
    FlashvsrOriginalMetadata meta;
    meta.config_json = build_config_json();
    meta.schedule_json = build_schedule_json();
    meta.config = parse_flashvsr_config(meta.config_json);
    parse_flashvsr_tcdecoder_schedule(meta.schedule_json, meta.config);
    meta.config.tc_decoder.validate();
    return meta;
}

std::map<std::string, ov::Tensor> build_flashvsr_original_rope_tables() {
    return build_rope_tables();
}

std::map<std::string, ov::Tensor> load_flashvsr_original_dit_weights(const fs::path& model_dir,
                                                                     const fs::path& prompt_tensor_override) {
    std::map<std::string, ov::Tensor> dit =
        load_safetensors_as_f32(model_dir / "diffusion_pytorch_model_streaming_dmd.safetensors");
    OPENVINO_ASSERT(dit.count("blocks.0.self_attn.q.weight") != 0,
                    "flashvsr original checkpoint: '",
                    model_dir.string(),
                    "' does not look like a FlashVSR DiT checkpoint (no blocks.0.self_attn.q.weight)");

    derive_time_embed(dit, dit);

    const auto prompt_path = resolve_flashvsr_original_prompt_tensor(model_dir, prompt_tensor_override);
    auto prompt = load_torch_ckpt_as_f32(prompt_path);
    auto prompt_it = prompt.find("");
    OPENVINO_ASSERT(prompt_it != prompt.end(),
                    "flashvsr original checkpoint: '",
                    prompt_path.string(),
                    "' is expected to hold a single bare tensor");
    derive_cross_attn_kv(dit, prompt_it->second, dit);
    return dit;
}

std::map<std::string, ov::Tensor> load_flashvsr_original_lq_proj_in_weights(const fs::path& model_dir) {
    return load_torch_ckpt_as_f32(model_dir / "LQ_proj_in.ckpt");
}

std::map<std::string, ov::Tensor> load_flashvsr_original_tc_decoder_weights(const fs::path& model_dir) {
    return load_torch_ckpt_as_f32(model_dir / "TCDecoder.ckpt");
}

void write_safetensors(const std::map<std::string, ov::Tensor>& tensors, const fs::path& path) {
    nlohmann::json header = nlohmann::json::object();
    size_t offset = 0;
    for (const auto& [name, tensor] : tensors) {
        std::string dtype;
        if (tensor.get_element_type() == ov::element::f32) {
            dtype = "F32";
        } else if (tensor.get_element_type() == ov::element::f64) {
            dtype = "F64";
        } else {
            OPENVINO_THROW("write_safetensors: unsupported element type ", tensor.get_element_type().get_type_name());
        }
        nlohmann::json shape = nlohmann::json::array();
        for (size_t d : tensor.get_shape()) {
            shape.push_back(d);
        }
        const size_t bytes = tensor.get_byte_size();
        header[name] = nlohmann::json{{"dtype", dtype}, {"shape", shape}, {"data_offsets", {offset, offset + bytes}}};
        offset += bytes;
    }

    std::string header_str = header.dump();
    // The spec requires the data section to start 8-byte aligned; pad the header with spaces.
    while ((8 + header_str.size()) % 8 != 0) {
        header_str.push_back(' ');
    }

    std::ofstream out(path, std::ios::binary);
    OPENVINO_ASSERT(out.is_open(), "write_safetensors: cannot create '", path.string(), "'");
    const uint64_t header_len = header_str.size();
    out.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
    out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
    for (const auto& [name, tensor] : tensors) {
        (void)name;
        out.write(static_cast<const char*>(tensor.data()), static_cast<std::streamsize>(tensor.get_byte_size()));
    }
    OPENVINO_ASSERT(out.good(), "write_safetensors: failed writing '", path.string(), "'");
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
