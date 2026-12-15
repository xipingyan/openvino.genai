// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/modules/denoiser_loop_module.hpp"

#include "engine/core/logger.hpp"
#include "engine/utils/compile_cache_resolver.hpp"
#include "engine/utils/model_path_resolver.hpp"
#include "engine/utils/profiler.hpp"
#include "engine/utils/safetensors_reader.hpp"
#include "engine/utils/type_conversion.hpp"
#include "families/flashvsr/runtime/flashvsr_ring_cache_manager.hpp"
#include "families/flashvsr/runtime/flashvsr_streaming_runtime.hpp"
#include "families/flashvsr/runtime/ir_stems.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_config.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_legal_shape.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_lq_proj_in.hpp"
#include "families/flashvsr/runtime/video_geometry.hpp"

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/runtime/properties.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <fstream>
#include <optional>
#include <random>
#include <string_view>
#include <tuple>

namespace ov::pipeline::flashvsr {

namespace {

namespace models = ov::pipeline::modeling::models;

// `dit` graph Parameter name -> `rope_freqs.f32.safetensors` key.
const std::vector<std::pair<std::string, std::string>> kRopeInputs{{"rope_f_cos", "f_cos"},
                                                                   {"rope_f_sin", "f_sin"},
                                                                   {"rope_h_cos", "h_cos"},
                                                                   {"rope_h_sin", "h_sin"},
                                                                   {"rope_w_cos", "w_cos"},
                                                                   {"rope_w_sin", "w_sin"}};

// `rope_freqs.f32.safetensors` stores the tables as float64 (see `modeling_flashvsr_rope.cpp`'s file header);
// the `dit` graph's `rope_*_cos`/`rope_*_sin` Parameters are f32 -- cast on load.
ov::Tensor cast_f64_to_f32(const ov::Tensor& src) {
    OPENVINO_ASSERT(src.get_element_type() == ov::element::f64, "flashvsr rope table: expected f64 input");
    ov::Tensor out(ov::element::f32, src.get_shape());
    const double* s = src.data<double>();
    float* d = out.data<float>();
    for (size_t i = 0; i < src.get_size(); ++i) {
        d[i] = static_cast<float>(s[i]);
    }
    return out;
}

void set_real_rope_inputs(ov::InferRequest& request,
                          const std::vector<std::pair<std::string, ov::Tensor>>& rope_inputs) {
    for (const auto& [param_name, tensor] : rope_inputs) {
        request.set_tensor(param_name, tensor);
    }
}

// Collects the `num_slots` attribute of a `DraftBlockMask` node. The op class is not linked into this library (G6:
// extension ops are only reached through IR), so the attribute is read through the generic visit_attributes() API.
class NumSlotsVisitor : public ov::AttributeVisitor {
public:
    std::optional<int64_t> num_slots;

    void on_adapter(const std::string&, ov::ValueAccessor<void>&) override {}
    void on_adapter(const std::string& name, ov::ValueAccessor<int64_t>& adapter) override {
        if (name == "num_slots") {
            num_slots = adapter.get();
        }
    }
};

// Reads the ring-buffer capacity (`num_slots`) `dit_model` was built with: it lives only as an attribute of the
// `DraftBlockMask` op (the 7-input `valid_slots` form, i.e. the `CmKernel` backend production bundles use), not in
// any Parameter shape. Returns `std::nullopt` when the graph has no such op -- that op is GPU-only, so the tiny CPU
// test bundles never carry one and there is nothing to cross-check.
std::optional<int64_t> dit_model_kv_num_slots(const ov::Model& dit_model) {
    for (const auto& node : dit_model.get_ordered_ops()) {
        if (std::string_view(node->get_type_info().name) != "DraftBlockMask" || node->get_input_size() != 7) {
            continue;
        }
        NumSlotsVisitor visitor;
        node->visit_attributes(visitor);
        if (visitor.num_slots) {
            return visitor.num_slots;
        }
    }
    return std::nullopt;
}

// Reads the bundle's own `window_attention` block out of `<bundle_dir>/config.json` -- the single
// source of truth for `sparse_ratio`/`local_range`/`kv_ratio`. That file is not a second copy of
// those values: the `ovmx_model_convert` flashvsr exporter generates it from its built-in constants
// (the checkpoint's own config.json is only a `{"model_type": "flashvsr"}` stub), builds `dit.xml` from
// the very same parsed document, and writes that document into the bundle, so bundle config and bundle
// graph are two views of one source.
//
// Only `parse_flashvsr_config()` (the single-document entry point) is used, NOT
// `parse_flashvsr_configs()`: the latter additionally requires `tcdecoder_layers.json`, which
// belongs to VAEDecoderModule's half of the bundle and is irrelevant to the denoiser.
//
// The three fields are required explicitly rather than left to `read_json_param`'s
// "absent key keeps the current value" behaviour. Letting them fall back to
// `FlashvsrWindowAttentionConfig`'s own member initializers would reintroduce exactly the bug this
// function exists to remove: a hardcoded 2.0/11/3.0 silently standing in for a bundle whose real
// values differ, which degrades output quality with no error (both are pure host-side runtime
// constants the graph never sees). A bundle that cannot state them is rejected instead.
models::FlashvsrWindowAttentionConfig read_window_attention_config(const std::filesystem::path& bundle_dir) {
    const auto config_path = bundle_dir / std::string(models::kFlashvsrBundleConfigJson);
    std::ifstream stream(config_path);
    OPENVINO_ASSERT(stream.is_open(),
                    "FlashvsrDenoiser: missing bundle config '",
                    config_path.string(),
                    "' -- window_attention (sparse_ratio/local_range/kv_ratio) is read from the "
                    "bundle itself; there is no YAML override and no default fallback");
    nlohmann::json data;
    try {
        stream >> data;
    } catch (const std::exception& e) {
        OPENVINO_THROW("FlashvsrDenoiser: failed to parse '", config_path.string(), "': ", e.what());
    }
    OPENVINO_ASSERT(data.contains("window_attention") && data.at("window_attention").is_object(),
                    "FlashvsrDenoiser: '",
                    config_path.string(),
                    "' has no 'window_attention' object");
    const auto& window_attention_json = data.at("window_attention");
    for (const char* key : {"sparse_ratio", "local_range", "kv_ratio"}) {
        OPENVINO_ASSERT(window_attention_json.contains(key),
                        "FlashvsrDenoiser: '",
                        config_path.string(),
                        "' is missing window_attention.",
                        key,
                        " -- it is required, not defaulted, so a bundle can never silently run with a "
                        "value its own IR was not exported with");
    }
    auto window_attention = models::parse_flashvsr_config(data).window_attention;
    window_attention.validate();
    return window_attention;
}

}  // namespace

FlashvsrDenoiser::FlashvsrDenoiser(const std::filesystem::path& bundle_dir,
                                   const std::string& device,
                                   std::shared_ptr<ov::Core> core,
                                   const ov::AnyMap& compile_properties,
                                   int64_t target_video_height,
                                   int64_t target_video_width)
    : m_core(std::move(core)) {
    OPENVINO_ASSERT(m_core, "FlashvsrDenoiser: null ov::Core");

    // Single source of truth: the bundle's own config.json, never a caller argument or YAML param.
    const auto window_attention = read_window_attention_config(bundle_dir);
    m_sparse_ratio = static_cast<double>(window_attention.sparse_ratio);
    m_local_range = window_attention.local_range;
    m_kv_len = static_cast<int64_t>(window_attention.kv_ratio);
    OPENVINO_ASSERT(m_kv_len > 0,
                    "FlashvsrDenoiser: bundle config.json's window_attention.kv_ratio must resolve to a "
                    "positive kv_len, got kv_ratio=",
                    window_attention.kv_ratio);
    // Only `int(kv_ratio)` is ever consumed -- the windowed cache holds whole groups -- so a
    // fractional value would silently become a DIFFERENT capacity than the one written in the
    // config. Reject it here rather than truncating it.
    OPENVINO_ASSERT(window_attention.kv_ratio == static_cast<float>(m_kv_len),
                    "FlashvsrDenoiser: bundle config.json's window_attention.kv_ratio must be a whole number "
                    "(only int(kv_ratio) is used, as the windowed-cache group count), got kv_ratio=",
                    window_attention.kv_ratio);
    // Fail at bundle-load time with a message that names the real cause, rather than letting a
    // non-3 `kv_len` reach the runtime and degrade silently (an under-large value makes chunk 0's
    // ring write-back drop a group via a `slot_ids` collision, corrupting later chunks' ring reads;
    // an over-large one leaves some ring slots never written by chunk 0 while `valid_slots` already
    // reports the cache full from chunk 1 onward, so those chunks attend never-written all-zero
    // slots, which softmax happily weights -- see `flashvsr_required_kv_len`'s doc comment for the
    // full derivation). This is OUR lowering's limit, not the model's.
    OPENVINO_ASSERT(m_kv_len == models::flashvsr_required_kv_len(),
                    "FlashvsrDenoiser: bundle config.json's window_attention.kv_ratio=",
                    window_attention.kv_ratio,
                    " gives kv_len=",
                    m_kv_len,
                    ", but this port's fixed-capacity ring-buffer KV cache only implements kv_len==",
                    models::flashvsr_required_kv_len(),
                    ". Upstream FlashVSR treats kv_ratio as a quality knob (its cache is a dynamic "
                    "concat+trim and accepts any value); supporting another value here is a code "
                    "change to the ring-buffer lowering and its warm-up ramp, not a config edit");

    // `dit`'s IR may carry the BlockSparseAttention/DraftBlockMask extension ops; resolving them needs the OpenVINO
    // runtime extension library, which the user loads on the host core (`ov::genai::add_extension`).
    m_bundle_dir = bundle_dir;
    m_device = device;
    m_compile_properties = compile_properties;

    compile_lq_proj_in(target_video_height, target_video_width);
    compile_dit_and_load_rope(window_attention.kv_ratio);
}

// Reads `lq_proj_in.xml`, optionally reshapes it to a static `video_clip` H/W, compiles it into
// `m_lq_proj_in_model` and records the resolution it was compiled for. Used by the constructor and,
// when the output resolution changes between runs, by `ensure_video_resolution()`.
void FlashvsrDenoiser::compile_lq_proj_in(int64_t target_video_height, int64_t target_video_width) {
    const auto& bundle_dir = m_bundle_dir;
    const auto& device = m_device;
    const auto& compile_properties = m_compile_properties;

    auto read = [&](const char* stem) {
        auto xml = bundle_dir / (std::string(stem) + ".xml");
        OPENVINO_ASSERT(std::filesystem::exists(xml), "FlashvsrDenoiser: missing IR '", xml.string(), "'");
        return m_core->read_model(xml);
    };

    // ONE compiled `lq_proj_in` model (was `lq_proj_in_warmup`+`lq_proj_in`, two independent fp16
    // copies of conv1/norm1's weights) and ONE compiled `dit` model (was `dit_first`+`dit_stream`).
    // No persistent `InferRequest` for either: `run()` creates a fresh pair per call, because
    // `lq_proj_in` carries its conv2 cache as a `ReadValue`/`Assign` `Variable` and `dit` carries its
    // per-layer KV ring-buffer as RemoteTensor-bound `Parameter`s -- both must start empty/zero-inited
    // for an independent run.
    auto lq_proj_in_model = read("lq_proj_in");
    OPENVINO_ASSERT(
        (target_video_height > 0) == (target_video_width > 0),
        "FlashvsrDenoiser: target_video_height and target_video_width must be set together (got target_video_height=",
        target_video_height,
        ", target_video_width=",
        target_video_width,
        ")");
    if (target_video_height > 0 && target_video_width > 0) {
        OPENVINO_ASSERT(target_video_height % models::FlashvsrLqProjIn::kPixelShuffleHh == 0 &&
                            target_video_width % models::FlashvsrLqProjIn::kPixelShuffleWw == 0,
                        "FlashvsrDenoiser: target_video_height/target_video_width must be multiples of ",
                        models::FlashvsrLqProjIn::kPixelShuffleHh,
                        "/",
                        models::FlashvsrLqProjIn::kPixelShuffleWw,
                        ", got ",
                        target_video_height,
                        "x",
                        target_video_width);
        // Reshaping `video_clip`'s otherwise-dynamic H/W to a concrete shape here (BEFORE
        // compiling) is what lets the GPU plugin fold conv1/conv2's weights into their optimal
        // layout at compile time instead of the lazy, double-buffered runtime path -- see this
        // constructor's own doc comment in `flashvsr.hpp`.
        //
        // The `cache_conv2` `ReadValue`/`Assign` Variable's declared shape is SEPARATE metadata
        // that `ov::Model::reshape()` does not touch: `ReadValue::validate_and_infer_types()`
        // always takes its output shape straight from `Variable::get_info().data_shape`, never from
        // ordinary shape propagation off `video_clip` (`src/core/src/op/read_value.cpp`). Left
        // as-is, the Assign/ReadValue nodes would stay dynamic and `compile_model()` would fail deep
        // inside the plugin ("Can't reorder data with dynamic shapes") -- it must be updated
        // in-place, BEFORE `reshape()` re-runs shape inference below.
        const int64_t cache_h = target_video_height / models::FlashvsrLqProjIn::kPixelShuffleHh;
        const int64_t cache_w = target_video_width / models::FlashvsrLqProjIn::kPixelShuffleWw;
        bool found_cache_variable = false;
        for (const auto& variable : lq_proj_in_model->get_variables()) {
            if (variable->get_info().variable_id == models::FlashvsrLqProjInIO::kCacheConv2State) {
                variable->update_data_shape(ov::PartialShape{
                    1, models::FlashvsrLqProjIn::kHiddenDim1, models::FlashvsrLqProjIn::kCacheT, cache_h, cache_w});
                found_cache_variable = true;
                break;
            }
        }
        OPENVINO_ASSERT(found_cache_variable,
                        "FlashvsrDenoiser: lq_proj_in model exposes no '",
                        models::FlashvsrLqProjInIO::kCacheConv2State,
                        "' Variable to reshape");

        // The `ReadValue`'s init-value input is a `(1, kHiddenDim1, kCacheT, 1, 1)` placeholder
        // Constant (see `create_flashvsr_lq_proj_in_model`'s comment: an `intel_cpu`
        // graph-validation requirement, not meaningful data -- the run's first real `infer()`
        // always overwrites the state via `set_state()` before this value could ever be read, see
        // `prime_lq_proj_in`). With the Variable's declared shape now fully static above,
        // `ReadValue::validate_and_infer_types()`'s `variable_shape.relaxes(initial_shape)` check
        // requires this placeholder's shape to match exactly (a static Variable shape does not
        // "relax" a differently-sized static init shape) -- it must be swapped for a same-dtype
        // zero Constant of the real `(cache_h, cache_w)`, not left at its `(1, 1)` placeholder size.
        bool found_read_value = false;
        for (const auto& node : lq_proj_in_model->get_ops()) {
            auto read_value = ov::as_type_ptr<ov::op::v6::ReadValue>(node);
            if (!read_value ||
                read_value->get_variable()->get_info().variable_id != models::FlashvsrLqProjInIO::kCacheConv2State) {
                continue;
            }
            const size_t hidden_dim1 = static_cast<size_t>(models::FlashvsrLqProjIn::kHiddenDim1);
            const size_t cache_t = static_cast<size_t>(models::FlashvsrLqProjIn::kCacheT);
            auto new_init = std::make_shared<ov::op::v0::Constant>(
                ov::element::f32,
                ov::Shape{1, hidden_dim1, cache_t, static_cast<size_t>(cache_h), static_cast<size_t>(cache_w)},
                std::vector<float>(hidden_dim1 * cache_t * static_cast<size_t>(cache_h) * static_cast<size_t>(cache_w),
                                   0.0f));
            read_value->input(0).replace_source_output(new_init->output(0));
            found_read_value = true;
            break;
        }
        OPENVINO_ASSERT(found_read_value,
                        "FlashvsrDenoiser: lq_proj_in model exposes no ReadValue for '",
                        models::FlashvsrLqProjInIO::kCacheConv2State,
                        "'");

        auto shape = lq_proj_in_model->input(std::string(models::FlashvsrLqProjInIO::kVideoClip)).get_partial_shape();
        OPENVINO_ASSERT(shape.rank().is_static() && shape.size() == 5,
                        "FlashvsrDenoiser: lq_proj_in's '",
                        models::FlashvsrLqProjInIO::kVideoClip,
                        "' input must be a 5D NCTHW shape, got ",
                        shape);
        shape[3] = target_video_height;
        shape[4] = target_video_width;
        lq_proj_in_model->reshape({{std::string(models::FlashvsrLqProjInIO::kVideoClip), shape}});
    }
    m_lq_proj_in_model = m_core->compile_model(lq_proj_in_model, device, compile_properties);
    m_lq_proj_in_height = target_video_height;
    m_lq_proj_in_width = target_video_width;
}

// Reads/compiles `dit` and loads the rope table -- everything that does not depend on the output
// resolution. `kv_ratio` is `config.json`'s window_attention.kv_ratio, only used in the error message
// of the bundle-integrity cross-check below.
void FlashvsrDenoiser::compile_dit_and_load_rope(float kv_ratio) {
    const auto& bundle_dir = m_bundle_dir;
    const auto& device = m_device;
    const auto& compile_properties = m_compile_properties;

    auto read = [&](const char* stem) {
        auto xml = bundle_dir / (std::string(stem) + ".xml");
        OPENVINO_ASSERT(std::filesystem::exists(xml), "FlashvsrDenoiser: missing IR '", xml.string(), "'");
        return m_core->read_model(xml);
    };

    auto dit_model = read("dit");
    // Bundle-integrity cross-check. Unlike `local_range`/`sparse_ratio` (pure host-side runtime
    // constants the graph never sees), `kv_len` is baked into `dit`'s cache Parameter shape at
    // export time. Both sides of this comparison now come from the SAME bundle -- config.json and
    // dit.xml -- so a mismatch can no longer mean "the user passed the wrong number": it means the
    // bundle is internally inconsistent (a partially re-exported / hand-edited directory, where
    // config.json and dit.xml came from different runs). Left undetected, every
    // `flashvsr_ring_buffer_write_slot`/`valid_slots` call inside `run()` would address the wrong
    // ring-buffer slot and silently corrupt the windowed KV cache. Checked here, before compiling,
    // rather than at first `run()`, so such a bundle fails at load time.
    //
    // Skipped (not failed) when `dit_model` has no `DraftBlockMask` op at all: that op is GPU-only
    // (see `dit_model_kv_num_slots`'s doc comment), so a bundle without it is not a production export
    // this cross-check applies to -- there is simply nothing in the graph to compare `m_kv_len`
    // against.
    const std::optional<int64_t> compiled_kv_num_slots = dit_model_kv_num_slots(*dit_model);
    OPENVINO_ASSERT(!compiled_kv_num_slots.has_value() || *compiled_kv_num_slots == m_kv_len,
                    "FlashvsrDenoiser: inconsistent bundle at '",
                    bundle_dir.string(),
                    "': its config.json says window_attention.kv_ratio=",
                    kv_ratio,
                    " (kv_len=",
                    m_kv_len,
                    ", ring-buffer capacity ",
                    m_kv_len,
                    "), but its own dit.xml's DraftBlockMask op was exported with num_slots=",
                    *compiled_kv_num_slots,
                    " -- config.json and dit.xml do not come from the same export; re-export the bundle");
    m_dit_model = m_core->compile_model(dit_model, device, compile_properties);

    // The gather graph that cuts and upscales every per-call `lq_proj_in` source window out of
    // `lq_video` is NOT compiled here: it bakes in the `video_geometry` that only reaches this
    // class through `run()`. Remember the device, and build it there.
    //
    // It runs on the SAME device as `lq_proj_in`, which is both the fast choice (the window it
    // produces is consumed there, so it never crosses a device boundary) and the numerically
    // required one: CPU and GPU bicubic `Interpolate` do not agree bit-for-bit, and this graph
    // inherited the upscale that `VideoPreprocessModule` used to run on this same device.
    // Pinning it to CPU instead measurably shifts the final pixels.
    //
    // The multi-GB staging problem that used to force a CPU gather is gone with it: `lq_video` is
    // now the ~64x smaller source-resolution u8 clip (~50 MB at 480x288x121, versus ~3.2 GB for the
    // upscaled f32 clip that once exhausted shared system memory with `CL_OUT_OF_RESOURCES`).
    m_gather_device = device;

    const auto rope_path = bundle_dir / "rope_freqs.f32.safetensors";
    OPENVINO_ASSERT(std::filesystem::exists(rope_path),
                    "FlashvsrDenoiser: missing rope table '",
                    rope_path.string(),
                    "' (see the ovmx_model_convert flashvsr bundle layout)");
    const auto rope_tables = utils::read_safetensors(rope_path);
    for (const auto& [param_name, file_key] : kRopeInputs) {
        const auto it = rope_tables.find(file_key);
        OPENVINO_ASSERT(it != rope_tables.end(),
                        "FlashvsrDenoiser: rope table '",
                        rope_path.string(),
                        "' has no tensor '",
                        file_key,
                        "'");
        m_rope_inputs.emplace_back(param_name, cast_f64_to_f32(it->second));
    }
}

bool FlashvsrDenoiser::ensure_video_resolution(int64_t video_height, int64_t video_width) {
    // A fully dynamic `lq_proj_in` ((0, 0)) takes any resolution as is.
    if (m_lq_proj_in_model &&
        (m_lq_proj_in_height == 0 || (m_lq_proj_in_height == video_height && m_lq_proj_in_width == video_width))) {
        return false;
    }
    // The old compiled model is released BEFORE the new one is compiled so two static-shape copies
    // never coexist on the device.
    m_chunk_lq_proj_in_req = ov::InferRequest();
    m_lq_proj_in_model = ov::CompiledModel();
    compile_lq_proj_in(video_height, video_width);
    return true;
}

void FlashvsrDenoiser::ensure_time_gather(const models::FlashvsrResizeGeometry& geometry) {
    // Compiled here rather than in the constructor: `geometry` comes off an input port, which the
    // engine only fills after `acquire_weights()` (see the header). Rebuilt only if a later run
    // actually asks for a different output geometry.
    if (!m_time_gather.is_valid() || m_gather_geometry.out_h != geometry.out_h ||
        m_gather_geometry.out_w != geometry.out_w || m_gather_geometry.up_h != geometry.up_h ||
        m_gather_geometry.up_w != geometry.up_w || m_gather_geometry.crop_top != geometry.crop_top ||
        m_gather_geometry.crop_left != geometry.crop_left) {
        m_time_gather = models::FlashvsrTimeGather(*m_core, m_gather_device, geometry);
        m_gather_geometry = geometry;
    }
}

ov::Tensor FlashvsrDenoiser::make_noise(const ov::Tensor& lq_video,
                                        const models::FlashvsrResizeGeometry& geometry,
                                        uint32_t seed) const {
    // Noise shape is derived from the video's own `(F,H,W)` extent
    // instead of being hard-coded to the `tiny` profile's `(1, 16, 8, 16, 16)` -- `f_total = 4 +
    // 2*process_total_num` (`run_flashvsr_streaming_chunks`'s own formula, reused via
    // `flashvsr_process_total_num` rather than re-derived a third way here) and the latent spatial
    // extent `H/8`x`W/8` (matching `resolve_flashvsr_dit_hparams`'s own downsample chain). `(8,
    // 16, 16)` for the tiny `F=33`/128x128 case, unchanged from before.
    //
    // `H`/`W` come from `geometry`, NOT from `lq_video`: since the upscale moved into the gather
    // graph, `lq_video` carries source-resolution pixels and its own H/W are ~4x too small.
    const int64_t f_total = 4 + 2 * process_total_num(lq_video);
    const int64_t latent_h = geometry.out_h / 8;
    const int64_t latent_w = geometry.out_w / 8;
    ov::Tensor noise(
        ov::element::f32,
        ov::Shape{1, 16, static_cast<size_t>(f_total), static_cast<size_t>(latent_h), static_cast<size_t>(latent_w)});
    // Filled in LINEAR MEMORY ORDER, i.e. channel-major over the frame axis. `run_chunk()` relies
    // on this: a chunk's frames are 16 strided ranges of this stream, not a contiguous prefix, so
    // the tensor has to be drawn whole and kept -- see that method's doc comment.
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    float* p = noise.data<float>();
    for (size_t i = 0; i < noise.get_size(); ++i) {
        p[i] = dist(rng);
    }
    return noise;
}

int64_t FlashvsrDenoiser::process_total_num(const ov::Tensor& lq_video) {
    const auto& lq_shape = lq_video.get_shape();
    OPENVINO_ASSERT(lq_shape.size() == 5 && lq_shape[0] == 1 && lq_shape[1] == 3,
                    "FlashvsrDenoiser: lq_video must be (1,3,F,H,W)");
    return models::flashvsr_process_total_num(static_cast<int64_t>(lq_shape[2]));
}

void FlashvsrDenoiser::reset_stream_state() {
    m_chunk_lq_proj_in_req = ov::InferRequest();
    m_chunk_dit_req = ov::InferRequest();
    m_noise = ov::Tensor();
    m_next_chunk_idx = 0;
}

ov::Tensor FlashvsrDenoiser::run(const ov::Tensor& lq_video,
                                 const models::FlashvsrResizeGeometry& geometry,
                                 uint32_t seed) {
    OPENVINO_ASSERT(geometry.valid(),
                    "FlashvsrDenoiser::run: invalid video_geometry (up=",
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
                    geometry.out_h,
                    ")");
    ensure_time_gather(geometry);
    ensure_video_resolution(geometry.out_h, geometry.out_w);
    auto noise = make_noise(lq_video, geometry, seed);

    // A fresh `InferRequest` per `run()`
    // call (mirroring the old `dit_first` request's own per-run lifetime) -- `lq_proj_in`'s conv2
    // cache is `ReadValue`/`Assign` state that has never been `Assign`ed on a fresh request, so it
    // starts from the graph's zero init subgraph, i.e. "first chunk," for this independent streaming
    // run. Cheap: the compiled models' weights are already resident and shared; only per-request
    // activation/state buffers are allocated here.
    //
    // Deliberately LOCAL, not the `m_chunk_*` members: this whole-clip path owns a complete run
    // start to finish, so it neither reads nor disturbs a `run_chunk()` sequence in progress.
    ov::InferRequest lq_proj_in_req = m_lq_proj_in_model.create_infer_request();
    ov::InferRequest dit_req = m_dit_model.create_infer_request();
    set_real_rope_inputs(dit_req, m_rope_inputs);
    // `cache_k.<i>`/`cache_v.<i>` are plain Parameters now (not `ReadValue`/`Assign` Variable state --
    // see `FlashvsrDitIO::kCacheKPrefix`'s doc comment): a fresh `InferRequest` needs its per-layer
    // ring-buffer RemoteTensors allocated, unconditionally zero-initialized, and bound exactly once,
    // here, at the same "new independent streaming run" moment the old Variable scheme's empty-state
    // fallback used to resolve for free (see `FlashvsrRingCacheManager`'s header doc comment for why
    // the zero-init is unconditional across every attention mode).
    models::FlashvsrRingCacheManager::bind(
        *m_core,
        dit_req,
        models::FlashvsrRingCacheManager::compute_ring_token_len(m_kv_len, geometry.out_h, geometry.out_w));

    models::FlashvsrStreamingRequests reqs;
    reqs.lq_proj_in = &lq_proj_in_req;
    reqs.dit = &dit_req;
    reqs.time_gather = &m_time_gather;

    return models::run_flashvsr_streaming_chunks(reqs, lq_video, noise, m_sparse_ratio, m_local_range, m_kv_len);
}

ov::Tensor FlashvsrDenoiser::run_chunk(const ov::Tensor& lq_video,
                                       const models::FlashvsrResizeGeometry& geometry,
                                       uint32_t seed,
                                       int64_t cur_process_idx) {
    OPENVINO_ASSERT(geometry.valid(),
                    "FlashvsrDenoiser::run_chunk: invalid video_geometry (up=",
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
                    geometry.out_h,
                    ")");
    ensure_time_gather(geometry);

    if (cur_process_idx == 0) {
        // A new clip may come with a new output resolution: re-point `lq_proj_in` BEFORE its fresh
        // request is created below. Later chunks continue the stream state of this compiled model, so
        // they can never change it (checked after this block).
        ensure_video_resolution(geometry.out_h, geometry.out_w);
        // Start of a run. Fresh `lq_proj_in` request so its conv2 `Variable` begins from the graph's
        // zero init subgraph, and a fresh whole-clip noise draw -- identical in both respects to what
        // the whole-clip `run()` above does at the top of its own run. The `dit` request's own cache
        // state is handled separately below (`cache_k.<i>`/`cache_v.<i>` are plain Parameters, not a
        // `Variable`).
        m_chunk_lq_proj_in_req = m_lq_proj_in_model.create_infer_request();
        m_chunk_dit_req = m_dit_model.create_infer_request();
        set_real_rope_inputs(m_chunk_dit_req, m_rope_inputs);
        // See the whole-clip `run()`'s identical call above for why this runs here: a freshly created
        // `InferRequest` needs its per-layer ring-buffer RemoteTensors allocated, unconditionally
        // zero-inited, and bound exactly once, and `cur_process_idx == 0` is precisely "new
        // independent streaming run".
        models::FlashvsrRingCacheManager::bind(
            *m_core,
            m_chunk_dit_req,
            models::FlashvsrRingCacheManager::compute_ring_token_len(m_kv_len, geometry.out_h, geometry.out_w));
        m_noise = make_noise(lq_video, geometry, seed);
        m_next_chunk_idx = 0;
    }

    // The output resolution is fixed for the whole clip: `lq_proj_in` was (re)compiled for it at chunk 0
    // and every later chunk continues that compiled model's stream state.
    OPENVINO_ASSERT(m_lq_proj_in_height == 0 ||
                        (m_lq_proj_in_height == geometry.out_h && m_lq_proj_in_width == geometry.out_w),
                    "FlashvsrDenoiser::run_chunk: the output resolution changed to ",
                    geometry.out_w,
                    "x",
                    geometry.out_h,
                    " in the middle of a clip (chunk ",
                    cur_process_idx,
                    "); it can only change at chunk 0");

    // Out-of-order or gapped indices would silently restart / skip part of the causal stream, so
    // they are rejected rather than tolerated. A caller that means to start over must pass 0.
    OPENVINO_ASSERT(cur_process_idx == m_next_chunk_idx,
                    "FlashvsrDenoiser::run_chunk: expected chunk index ",
                    m_next_chunk_idx,
                    " but got ",
                    cur_process_idx,
                    ". Chunks of one run must arrive in ascending order starting at 0; lq_proj_in's "
                    "conv2 Variable and dit's RemoteTensor-bound KV-cache Parameters carry the stream "
                    "state, so a skipped or repeated index cannot be reconstructed.");

    models::FlashvsrStreamingRequests reqs;
    reqs.lq_proj_in = &m_chunk_lq_proj_in_req;
    reqs.dit = &m_chunk_dit_req;
    reqs.time_gather = &m_time_gather;

    auto chunk = models::run_flashvsr_streaming_one_chunk(
        reqs, lq_video, m_noise, cur_process_idx, m_sparse_ratio, m_local_range, m_kv_len);
    ++m_next_chunk_idx;
    return chunk;
}

// ---------------------------------------------------------------------------------------------
// DenoiserLoopModule
// ---------------------------------------------------------------------------------------------

namespace {

ModuleSpec build_spec() {
    ModuleSpec spec("DenoiserLoopModule", "denoiser_loop");
    spec.add_input("seed", {DataType::Int}, true, "noise generator seed (default 0)");
    spec.add_output("video_latents",
                    {DataType::OVTensor},
                    true,
                    "streamed target-video latents (whole clip, or one chunk in per-chunk mode), feeds "
                    "VAEDecoderModule");
    spec.add_param("model_path", "model", false, "Path to the model file or directory containing the model");
    spec.add_input("lq_video",
                   {DataType::OVTensor},
                   true,
                   "[FlashVSR only] SOURCE-resolution u8 LQ pixel video, (1,3,F,H,W), F>=33 for the tiny "
                   "2-chunk schedule; upscaled per window using 'video_geometry'");
    spec.add_input("video_geometry",
                   {DataType::VecInt64},
                   true,
                   "[FlashVSR only] VideoPreprocessModule's companion output for 'lq_video': "
                   "{up_h, up_w, crop_top, crop_left, out_h, out_w}");
    spec.add_input("cur_process_idx",
                   {DataType::Int},
                   true,
                   "[FlashVSR only] streaming chunk index to run, i.e. the reference's "
                   "'cur_process_idx'. WIRING THIS PORT SWITCHES THE MODULE TO PER-CHUNK MODE: "
                   "each run() denoises exactly one chunk and 'video_latents' carries only that "
                   "chunk (6 latent frames for index 0, 2 afterwards). Leave it unwired (or empty, "
                   "which means 0) to keep the whole-clip behaviour, where one run() processes "
                   "every chunk and 'video_latents' is the full clip. Intended to be driven by a "
                   "LoopModule via loop_carried from this module's own 'next_process_idx'.");
    spec.add_output("latent_frame_offset",
                    {DataType::Int},
                    true,
                    "[FlashVSR per-chunk mode] global latent-frame index at which this run's "
                    "'video_latents' starts (0, 6, 8, 10, ...). Feeds VAEDecoderModule's port of "
                    "the same name so it can place the chunk on the clip's latent timeline; always "
                    "0 in whole-clip mode.");
    spec.add_output("next_process_idx",
                    {DataType::Int},
                    true,
                    "[FlashVSR per-chunk mode] 'cur_process_idx' + 1, for a LoopModule's "
                    "loop_carried feedback edge back into 'cur_process_idx'.");
    spec.add_output("has_more_chunks",
                    {DataType::Int},
                    true,
                    "[FlashVSR per-chunk mode] 1 while further chunks remain, 0 on the last one -- "
                    "wire to a LoopModule's continue_output. Always 0 in whole-clip mode, which "
                    "finishes every chunk in a single run().");
    spec.add_param("cache_dir",
                   "ov_cache_dir/<module name>",
                   true,
                   "[FlashVSR only] OpenVINO compiled-model cache directory (ov::cache_dir); "
                   "speeds up repeated compiles. Default: \"ov_cache_dir/<module name>\".");
    spec.add_param("target_video_height",
                   "0",
                   true,
                   "[FlashVSR only] Target upscaled video height, must be "
                   "set together with target_video_width -- lets lq_proj_in compile at a concrete shape "
                   "instead of staying fully dynamic so the GPU plugin can fold its Convolution "
                   "weights into their optimal layout at compile time. A static lq_proj_in follows the "
                   "output resolution of the video_geometry input: these values are only the INITIAL "
                   "resolution, and lq_proj_in is recompiled (only when it changed) at the start of a clip "
                   "(chunk 0 in per-chunk mode; a change in the middle of a clip is an error). "
                   "Default 0 (fully dynamic).");
    spec.add_param("target_video_width",
                   "0",
                   true,
                   "[FlashVSR only] Target upscaled video width, must be "
                   "set together with target_video_height. Default 0 (fully dynamic).");

    // NOTE: there is deliberately no `num_dit_layers` param. The DiT block count is read off the
    // compiled `dit` graph's own cache_k.<i> Variables, so it can never disagree with the bundle.
    //
    // NOTE: for the same reason there are deliberately no `sparse_ratio`/`local_range`/`kv_ratio`
    // params. They are structural properties of the exported FlashVSR bundle, not deployment
    // preferences, so they are read straight from `<model_path>/config.json`'s `window_attention`
    // object -- the very document the IR-export tool used to build `dit.xml`. Exposing them as
    // overridable YAML params could only ever let a deployment contradict its own bundle:
    // `sparse_ratio`/`local_range` are pure host-side constants, so a wrong value silently
    // degrades output quality with no error. This matches how the two neighbouring fields of the
    // same JSON object (`attention_mode`/`block_mask_backend`) are already resolved by
    // introspecting the compiled graph rather than by asking the user.
    return spec;
}

}  // namespace

const ModuleSpec& DenoiserLoopModule::get_spec() {
    static const ModuleSpec spec = build_spec();
    return spec;
}

DenoiserLoopModule::DenoiserLoopModule(const IBaseModuleDesc::CONST_PTR& desc,
                                       const PipelineDesc::CONST_PTR& pipeline_desc,
                                       PipelineRuntimeContext::PTR runtime_ctx,
                                       std::shared_ptr<ov::Core> core)
    : IBaseModule(desc, pipeline_desc, runtime_ctx, std::move(core)) {
    OPENVINO_ASSERT(desc->model_type.empty() || desc->model_type == "flashvsr",
                    "DenoiserLoopModule[",
                    desc->name,
                    "]: unsupported model_type '",
                    desc->model_type,
                    "' (only 'flashvsr')");
    check_module_spec(*module_desc, get_spec(), /*allow_undeclared_ports=*/false);
}

DenoiserLoopModule::~DenoiserLoopModule() = default;

bool DenoiserLoopModule::initialize() {
    // `model_path` names the pre-exported IR bundle directory produced by ovmx_model_convert
    // (lq_proj_in.xml, dit.xml, rope_freqs.f32.safetensors, config.json) -- see this file's header.
    // No single "transformer" IR file / scheduler class applies, which is why this override never
    // calls the base implementation.
    //
    // NOTE: `sparse_ratio`/`local_range`/`kv_ratio` are deliberately NOT read here (and are not
    // YAML params at all). They describe the bundle, not the deployment, so `FlashvsrDenoiser`
    // reads them off `m_bundle_dir`'s own config.json in acquire_weights() -- the same reasoning
    // behind the absent `num_dit_layers` param, which comes from the compiled graph itself.
    m_bundle_dir = utils::resolve_model_path(*module_desc, "model_path");
    m_device = module_desc->device.empty() ? "CPU" : module_desc->device;
    m_last_video_height = 0;
    m_last_video_width = 0;
    if (module_desc->params.find("target_video_height") != module_desc->params.end()) {
        m_target_video_height = static_cast<int64_t>(
            utils::str_to_size_t(get_optional_param("target_video_height"), "target_video_height"));
    }
    if (module_desc->params.find("target_video_width") != module_desc->params.end()) {
        m_target_video_width =
            static_cast<int64_t>(utils::str_to_size_t(get_optional_param("target_video_width"), "target_video_width"));
    }
    // The compiled-model blob cache is what makes a per-run reload affordable, so resolve it here
    // and reuse the very same properties on every acquire.
    //
    // Both `lq_proj_in` and `dit` are driven one chunk at a time through a single
    // `ov::InferRequest` each, with hard sequential data dependencies (every chunk depends on the
    // previous chunk's cache state) -- there is never more than one request in flight for either
    // graph. LATENCY is therefore the correct hint, and it also caps the GPU plugin's per-network
    // weight-reorder cache capacity at its 1-stream floor instead of whatever throughput-oriented
    // stream count it would otherwise auto-select (see `network::calculate_weights_cache_capacity()`
    // in the intel_gpu plugin, which scales that cache by `num_streams`).
    m_compile_properties = utils::with_cache_dir_property(
        *module_desc, ov::AnyMap{{ov::hint::performance_mode.name(), ov::hint::PerformanceMode::LATENCY}});
    return true;
}

bool DenoiserLoopModule::supports_dynamic_weights() const {
    // Per-chunk mode (the 'cur_process_idx' input port is wired) deliberately opts OUT: the causal
    // stream state that makes chunk i+1 a continuation of chunk i -- lq_proj_in's conv2 cache and
    // dit's per-layer KV ring buffer -- lives inside the compiled models, so the release the engine
    // performs after every run() would silently restart the stream at every chunk boundary. The
    // port surface is fixed in the YAML, so this is knowable here, before any weights are acquired.
    // Reporting it through this hook (rather than throwing) matches the engine's documented policy:
    // `enable_dynamic_weights: true` on a module that cannot honour it warns and keeps the eager
    // lifetime, so a YAML that sets the knob across a whole module set stays portable.
    return !module_desc->has_input("cur_process_idx");
}

const char* DenoiserLoopModule::dynamic_weights_unsupported_reason() const {
    return "this FlashVSR module runs in per-chunk mode ('cur_process_idx' is wired), where the "
           "lq_proj_in conv cache Variable and the dit RemoteTensor-bound KV-cache Parameters must "
           "survive between run() calls; releasing weights per run would reset the stream at every "
           "chunk boundary";
}

bool DenoiserLoopModule::acquire_weights() {
    if (m_denoiser) {
        return true;  // idempotent: already resident
    }
    // A module that follows the geometry reloads for the resolution it was last run at, not for the
    // YAML initial one that the next run() would immediately replace.
    const bool resume_last = m_last_video_height > 0;
    try {
        m_denoiser = std::make_unique<FlashvsrDenoiser>(m_bundle_dir,
                                                        m_device,
                                                        m_core,
                                                        m_compile_properties,
                                                        resume_last ? m_last_video_height : m_target_video_height,
                                                        resume_last ? m_last_video_width : m_target_video_width);
    } catch (const std::exception& e) {
        // The engine treats a failed acquire as "the module owns nothing" and will not call
        // release_weights(), so a half-built bundle has to be dropped right here.
        m_denoiser.reset();
        PIPELINE_ERR("DenoiserLoopModule[%s]: failed to load FlashVSR bundle: %s", module_desc->name.c_str(), e.what());
        return false;
    }
    return true;
}

void DenoiserLoopModule::release_weights() {
    // Must not throw. Dropping the unique_ptr destroys both ov::CompiledModel members; no
    // InferRequest outlives run() (FlashvsrDenoiser::run() creates and drops its own).
    m_denoiser.reset();
}

bool DenoiserLoopModule::outputs_need_detach() const {
    // The single published tensor port is `video_latents`, and in BOTH modes it is a freshly
    // allocated host ov::Tensor: whole-clip mode ends in `concat_time()`, which memcpy's the
    // per-chunk results into a new buffer, and per-chunk mode publishes one chunk's `subtract()`
    // allocation directly. Either way the `dit` request's `get_tensor()` output is read but never
    // aliased, so the published tensor already outlives the compiled models without help and the
    // engine's clone is pure waste (~66 MB / ~21 ms at 1920x1152, measured).
    //
    // Deliberately not keyed on supports_dynamic_weights(): per-chunk mode turns offload OFF (see
    // that hook) but does not change who owns the output buffer.
    return false;
}

void DenoiserLoopModule::run() {
    {
        PROFILE(pm, "prepare_inputs");
        prepare_inputs();
    }

    PIPELINE_INFO("Running module: %s", module_desc->name.c_str());
    OPENVINO_ASSERT(
        exists_input("lq_video"), "DenoiserLoopModule[", module_desc->name, "]: 'lq_video' input not found");
    OPENVINO_ASSERT(exists_input("video_geometry"),
                    "DenoiserLoopModule[",
                    module_desc->name,
                    "]: 'video_geometry' input not found -- wire it to the same VideoPreprocessModule that "
                    "feeds 'lq_video' (see samples/config_yaml/flashvsr_v1_1_tiny/config.yaml)");
    const auto lq_video = this->inputs["lq_video"].data.as<ov::Tensor>();
    const auto geometry = flashvsr::parse_video_geometry(this->inputs["video_geometry"].data.as<std::vector<int64_t>>(),
                                                         module_desc->name);
    const uint32_t seed = exists_input("seed") ? static_cast<uint32_t>(this->inputs["seed"].data.as<int>()) : 0u;

    // Per-chunk mode is selected structurally, by the presence of the 'cur_process_idx' input port
    // -- not by a param -- so a config that does not declare it keeps the whole-clip behaviour
    // bit-for-bit. An empty value on a declared port means 0: a LoopModule seeds its loop_carried
    // destinations with an explicit empty ov::Any before the first iteration.
    if (exists_input("cur_process_idx")) {
        const ov::Any& idx_any = this->inputs["cur_process_idx"].data;
        const int64_t cur_process_idx = idx_any.empty() ? 0 : static_cast<int64_t>(idx_any.as<int>());
        const int64_t total = FlashvsrDenoiser::process_total_num(lq_video);
        OPENVINO_ASSERT(cur_process_idx >= 0 && cur_process_idx < total,
                        "DenoiserLoopModule[",
                        module_desc->name,
                        "]: 'cur_process_idx' must be in [0, ",
                        total,
                        "), got ",
                        cur_process_idx);

        const bool has_more_chunks = (cur_process_idx + 1 < total);
        this->outputs["video_latents"].data = denoiser_chunk(lq_video, geometry, seed, cur_process_idx);
        set_optional_int_output("latent_frame_offset", models::flashvsr_chunk_latent_offset(cur_process_idx));
        set_optional_int_output("next_process_idx", cur_process_idx + 1);
        set_optional_int_output("has_more_chunks", has_more_chunks ? 1 : 0);
        if (!has_more_chunks) {
            // The streaming run just ended, so drop the state that linked its chunks together --
            // both InferRequests and the whole-clip noise. This is a MEMORY release, not a
            // correctness one (the next run's chunk 0 recreates all of it regardless), and it is
            // the only point where that release can happen in per-chunk mode: this mode reports
            // supports_dynamic_weights()==false, so the engine never calls release_weights()
            // between runs, and LoopModule's `reset_between_calls` only rebuilds the body at the
            // START of the next run() -- the old body (including the `dit` request's multi-GB
            // windowed KV ring buffer) otherwise stays resident until then, and is briefly held
            // alongside the freshly built one during that rebuild.
            //
            // Done AFTER `video_latents` has been published, which is safe because that tensor is a
            // freshly allocated host buffer, never an alias of the request's own output -- the same
            // property outputs_need_detach() relies on.
            m_denoiser->reset_stream_state();
        }
        return;
    }

    this->outputs["video_latents"].data = denoiser_loop(lq_video, geometry, seed);
    // Whole-clip mode finishes every chunk in this one run(), so the loop-driving outputs describe
    // a complete, non-continuable result.
    set_optional_int_output("latent_frame_offset", 0);
    set_optional_int_output("next_process_idx", FlashvsrDenoiser::process_total_num(lq_video));
    set_optional_int_output("has_more_chunks", 0);
}

ov::Tensor DenoiserLoopModule::denoiser_loop(const ov::Tensor& lq_video,
                                                      const models::FlashvsrResizeGeometry& geometry,
                                                      uint32_t seed) {
    OPENVINO_ASSERT(m_denoiser,
                    "DenoiserLoopModule[",
                    module_desc->name,
                    "]: FlashVSR weights are not loaded (acquire_weights() did not run or "
                    "release_weights() already dropped them)");
    PROFILE(pm, "DenoiserLoopModule::denoiser_loop infer");
    auto latents = m_denoiser->run(lq_video, geometry, seed);
    remember_video_resolution();
    return latents;
}

ov::Tensor DenoiserLoopModule::denoiser_chunk(const ov::Tensor& lq_video,
                                                       const models::FlashvsrResizeGeometry& geometry,
                                                       uint32_t seed,
                                                       int64_t cur_process_idx) {
    OPENVINO_ASSERT(m_denoiser,
                    "DenoiserLoopModule[",
                    module_desc->name,
                    "]: FlashVSR weights are not loaded (acquire_weights() did not run or "
                    "release_weights() already dropped them)");
    PROFILE(pm, "DenoiserLoopModule::denoiser_chunk infer");
    auto latents = m_denoiser->run_chunk(lq_video, geometry, seed, cur_process_idx);
    remember_video_resolution();
    return latents;
}

void DenoiserLoopModule::remember_video_resolution() {
    // The next acquire_weights() compiles `lq_proj_in` for the resolution the last run used instead of the
    // YAML initial one, so a per-run reload (enable_dynamic_weights) does not compile a model that run()
    // would immediately replace. A fully dynamic model reports (0, 0), which resumes at the YAML value.
    if (!m_denoiser) {
        return;
    }
    std::tie(m_last_video_height, m_last_video_width) = m_denoiser->compiled_video_resolution();
}

void DenoiserLoopModule::set_optional_int_output(const std::string& port_name, int64_t value) {
    auto it = this->outputs.find(port_name);
    if (it != this->outputs.end()) {
        it->second.data = static_cast<int>(value);
    }
}

}  // namespace ov::pipeline::flashvsr
