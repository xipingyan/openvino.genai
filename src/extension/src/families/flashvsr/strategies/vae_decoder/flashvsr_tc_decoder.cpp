// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "families/flashvsr/strategies/vae_decoder/flashvsr_tc_decoder.hpp"

#include "engine/core/logger.hpp"
#include "engine/utils/profiler.hpp"
#include "engine/utils/tensor_utils.hpp"
#include "engine/utils/type_conversion.hpp"
#include "families/flashvsr/runtime/flashvsr_streaming_runtime.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_tcdecoder.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <openvino/core/except.hpp>
#include <openvino/core/graph_util.hpp>
#include <openvino/core/rt_info.hpp>
#include <openvino/op/read_value.hpp>
#include <openvino/runtime/remote_tensor.hpp>
#include <string>
#include <vector>

namespace ov::pipeline::flashvsr {

namespace {
namespace models = ov::pipeline::modeling::models;

// tc_decoder's PixelShuffle3d(4,8,8): one latent pixel decodes to an 8x8 block of output pixels.
constexpr int64_t kLatentSpatialScale = 8;

// Copies `count` pixel-frames starting at `start` from `src`'s temporal axis (axis 2 of an NCTHW
// tensor) into a fresh, contiguous tensor. Used to carve the per-call latent chunk out of
// `latents_total_cat`; the (much larger) pixel-domain `cond_video` window is cut by the compiled
// `flashvsr_time_gather` graph (`m_cond_gather`) instead, so `lq_video` is never dereferenced on
// the host here.
ov::Tensor slice_frame_range(const ov::Tensor& src, int64_t start, int64_t count) {
    const auto shape = src.get_shape();
    OPENVINO_ASSERT(shape.size() == 5, "flashvsr slice_frame_range: expected NCTHW, got rank ", shape.size());
    OPENVINO_ASSERT(start >= 0 && count > 0 && start + count <= static_cast<int64_t>(shape[2]),
                    "flashvsr slice_frame_range: source has only ",
                    shape[2],
                    " frames, need [",
                    start,
                    ", ",
                    start + count,
                    ")");
    ov::Shape out_shape = shape;
    out_shape[2] = static_cast<size_t>(count);
    ov::Tensor out(src.get_element_type(), out_shape);
    const size_t frame_stride = shape[3] * shape[4];
    const float* s = src.data<float>();
    float* d = out.data<float>();
    for (size_t b = 0; b < shape[0]; ++b) {
        for (size_t c = 0; c < shape[1]; ++c) {
            const float* s_bc = s + (b * shape[1] + c) * shape[2] * frame_stride + start * frame_stride;
            float* d_bc = d + (b * out_shape[1] + c) * out_shape[2] * frame_stride;
            std::memcpy(d_bc, s_bc, static_cast<size_t>(count) * frame_stride * sizeof(float));
        }
    }
    return out;
}

// Parses the comma-separated per-slot list published under
// `FlashvsrTcDecoderIO::kRtInfoMemStateSpatialScale`.
std::vector<int64_t> parse_int_csv(const std::string& csv, const std::string& what) {
    std::vector<int64_t> out;
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string token = csv.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        OPENVINO_ASSERT(!token.empty(), "flashvsr tc_decoder: empty entry in ", what, " ('", csv, "')");
        out.push_back(static_cast<int64_t>(utils::str_to_size_t(token, what)));
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out;
}

}  // namespace

FlashvsrTcDecoder::FlashvsrTcDecoder(const std::filesystem::path& bundle_dir,
                                     const std::string& device,
                                     std::shared_ptr<ov::Core> core,
                                     const ov::AnyMap& compile_properties,
                                     int64_t expected_chunk_latent_frames,
                                     int64_t target_video_height,
                                     int64_t target_video_width)
    : m_bundle_dir(bundle_dir), m_expected_chunk_latent_frames(expected_chunk_latent_frames) {
    OPENVINO_ASSERT(core, "FlashvsrTcDecoder: null ov::Core");
    load_decoder(bundle_dir,
                 device,
                 std::move(core),
                 compile_properties,
                 expected_chunk_latent_frames,
                 target_video_height,
                 target_video_width);
}

// Reads `tc_decoder.xml`, optionally reshapes it to static `target_video_height` x `target_video_width`
// and compiles it into `m_tc_decoder_req`. Used by the constructor and, when the output resolution
// changes between clips, by `ensure_video_resolution()`.
void FlashvsrTcDecoder::load_decoder(const std::filesystem::path& bundle_dir,
                                     const std::string& device,
                                     std::shared_ptr<ov::Core> core,
                                     const ov::AnyMap& compile_properties,
                                     int64_t expected_chunk_latent_frames,
                                     int64_t target_video_height,
                                     int64_t target_video_width) {
    m_mem_channels.clear();
    m_mem_spatial_scale.clear();
    m_mem_seeded = false;
    OPENVINO_ASSERT((target_video_height == 0) == (target_video_width == 0),
                    "FlashvsrTcDecoder: target_video_height and target_video_width must be set together");
    OPENVINO_ASSERT(target_video_height == 0 || (target_video_height > 0 && target_video_width > 0 &&
                                                 target_video_height % kLatentSpatialScale == 0 &&
                                                 target_video_width % kLatentSpatialScale == 0),
                    "FlashvsrTcDecoder: static target_video_height/target_video_width must be positive multiples of ",
                    kLatentSpatialScale);
    const auto xml = bundle_dir / "tc_decoder.xml";
    OPENVINO_ASSERT(std::filesystem::exists(xml),
                    "FlashvsrTcDecoder: missing IR '",
                    xml.string(),
                    "'. Bundles exported before the streaming tc_decoder switch contain the one-shot "
                    "'tc_decoder_first.xml' instead and must be re-exported with genai-cli export --extension.");
    auto model = core->read_model(xml);

    // The per-call chunk is the (static) temporal dim of `latents_chunk`; H/W are dynamic since D2.
    const auto& latents_shape = model->input(models::FlashvsrTcDecoderIO::kLatentsChunk).get_partial_shape();
    OPENVINO_ASSERT(latents_shape.rank().is_static() && latents_shape.rank().get_length() == 5 &&
                        latents_shape[2].is_static(),
                    "FlashvsrTcDecoder: '",
                    models::FlashvsrTcDecoderIO::kLatentsChunk,
                    "' must be a rank-5 input with a static temporal dim, got ",
                    latents_shape.to_string());
    m_chunk_latent_frames = latents_shape[2].get_length();
    OPENVINO_ASSERT(expected_chunk_latent_frames <= 0 || expected_chunk_latent_frames == m_chunk_latent_frames,
                    "FlashvsrTcDecoder: '",
                    xml.string(),
                    "' was exported with tc_decoder_chunk_latent_frames=",
                    m_chunk_latent_frames,
                    " but the pipeline config expects ",
                    expected_chunk_latent_frames,
                    ". The FlashVSR exporter fixes the tc_decoder chunk at 1 latent frame: re-export the bundle "
                    "with it or set tc_decoder_chunk_latent_frames to ",
                    m_chunk_latent_frames,
                    " (or 0 to accept any).");

    // Pre-stateful bundles carried the mem state as `mem_state_in.*` Parameters. Detect that here
    // rather than letting the Variable scan below come up empty and report the much less helpful
    // "this is a one-shot graph".
    for (const auto& input : model->inputs()) {
        OPENVINO_ASSERT(input.get_any_name().rfind(models::FlashvsrTcDecoderIO::kLegacyMemStateInPrefix, 0) != 0,
                        "FlashvsrTcDecoder: '",
                        xml.string(),
                        "' exposes the mem state as '",
                        models::FlashvsrTcDecoderIO::kLegacyMemStateInPrefix,
                        "*' Parameters. That bundle predates the stateful tc_decoder and must be "
                        "re-exported with genai-cli export --extension.");
    }

    // Mem-slot geometry: channel counts come from the mem-state `Variable`s, the spatial scales
    // from rt_info (the Variables' own H/W are dynamic) -- see kRtInfoMemStateSpatialScale.
    for (const auto& variable : model->get_variables()) {
        const auto& info = variable->get_info();
        if (info.variable_id.rfind(models::FlashvsrTcDecoderIO::kMemStateVariablePrefix, 0) != 0) {
            continue;
        }
        const auto& shape = info.data_shape;
        OPENVINO_ASSERT(shape.rank().is_static() && shape.rank().get_length() == 5 && shape[1].is_static(),
                        "FlashvsrTcDecoder: state '",
                        info.variable_id,
                        "' must be rank-5 (1,C,1,H,W) with a static channel dim, got ",
                        shape.to_string());
        const size_t slot =
            utils::str_to_size_t(info.variable_id.substr(strlen(models::FlashvsrTcDecoderIO::kMemStateVariablePrefix)),
                                 "flashvsr mem state slot");
        if (m_mem_channels.size() <= slot) {
            m_mem_channels.resize(slot + 1, 0);
        }
        m_mem_channels[slot] = shape[1].get_length();
    }
    OPENVINO_ASSERT(!m_mem_channels.empty(),
                    "FlashvsrTcDecoder: '",
                    xml.string(),
                    "' has no '",
                    models::FlashvsrTcDecoderIO::kMemStateVariablePrefix,
                    "*' state Variables -- it is a one-shot graph, not the streaming ('steady "
                    "state') one.");
    for (size_t slot = 0; slot < m_mem_channels.size(); ++slot) {
        OPENVINO_ASSERT(m_mem_channels[slot] > 0,
                        "FlashvsrTcDecoder: '",
                        xml.string(),
                        "' has no state Variable for mem slot ",
                        slot,
                        " -- the '",
                        models::FlashvsrTcDecoderIO::kMemStateVariablePrefix,
                        "<slot>' ids must be a gapless 0..N-1 range.");
    }

    const bool has_rt = model->has_rt_info(models::FlashvsrTcDecoderIO::kRtInfoNamespace,
                                           models::FlashvsrTcDecoderIO::kRtInfoMemStateSpatialScale) &&
                        model->has_rt_info(models::FlashvsrTcDecoderIO::kRtInfoNamespace,
                                           models::FlashvsrTcDecoderIO::kRtInfoFramesToTrim);
    OPENVINO_ASSERT(has_rt,
                    "FlashvsrTcDecoder: '",
                    xml.string(),
                    "' is missing the '",
                    models::FlashvsrTcDecoderIO::kRtInfoNamespace,
                    "' rt_info entries -- re-export the bundle with genai-cli export --extension.");
    m_mem_spatial_scale =
        parse_int_csv(model->get_rt_info<std::string>(models::FlashvsrTcDecoderIO::kRtInfoNamespace,
                                                      models::FlashvsrTcDecoderIO::kRtInfoMemStateSpatialScale),
                      models::FlashvsrTcDecoderIO::kRtInfoMemStateSpatialScale);
    m_frames_to_trim = static_cast<int64_t>(
        utils::str_to_size_t(model->get_rt_info<std::string>(models::FlashvsrTcDecoderIO::kRtInfoNamespace,
                                                             models::FlashvsrTcDecoderIO::kRtInfoFramesToTrim),
                             models::FlashvsrTcDecoderIO::kRtInfoFramesToTrim));
    OPENVINO_ASSERT(m_mem_spatial_scale.size() == m_mem_channels.size(),
                    "FlashvsrTcDecoder: rt_info lists ",
                    m_mem_spatial_scale.size(),
                    " mem-slot spatial scales but the IR has ",
                    m_mem_channels.size(),
                    " mem-state Variables");

    if (target_video_height > 0) {
        const int64_t latent_height = target_video_height / kLatentSpatialScale;
        const int64_t latent_width = target_video_width / kLatentSpatialScale;
        for (const auto& variable : model->get_variables()) {
            const auto& info = variable->get_info();
            if (info.variable_id.rfind(models::FlashvsrTcDecoderIO::kMemStateVariablePrefix, 0) != 0) {
                continue;
            }
            const size_t slot = utils::str_to_size_t(
                info.variable_id.substr(strlen(models::FlashvsrTcDecoderIO::kMemStateVariablePrefix)),
                "flashvsr mem state slot");
            variable->update_data_shape(ov::PartialShape{1,
                                                         m_mem_channels[slot],
                                                         1,
                                                         latent_height * m_mem_spatial_scale[slot],
                                                         latent_width * m_mem_spatial_scale[slot]});
        }
        // The IR's ReadValue initializers are 1x1 placeholders that no longer fit the static Variable
        // shape. Drop them rather than baking full-size zero Constants into the model (~1.5 GB f32
        // at 1152x1920, paid in host memory, device memory and the cache blob): on GPU,
        // seed_mem_state() resets each state and an init-less ReadValue clears it on first use.
        for (const auto& node : model->get_ops()) {
            const auto read = ov::as_type_ptr<ov::op::v6::ReadValue>(node);
            if (!read || read->get_input_size() == 0 ||
                read->get_variable()->get_info().variable_id.rfind(models::FlashvsrTcDecoderIO::kMemStateVariablePrefix,
                                                                   0) != 0) {
                continue;
            }
            const auto replacement = std::make_shared<ov::op::v6::ReadValue>(read->get_variable());
            replacement->set_friendly_name(read->get_friendly_name());
            ov::copy_runtime_info(read, replacement);
            ov::replace_node(read, replacement);
        }
        auto latents_static = latents_shape;
        latents_static[3] = latent_height;
        latents_static[4] = latent_width;
        auto cond_static = model->input(models::FlashvsrTcDecoderIO::kCondVideo).get_partial_shape();
        cond_static[3] = target_video_height;
        cond_static[4] = target_video_width;
        model->reshape({{models::FlashvsrTcDecoderIO::kLatentsChunk, latents_static},
                        {models::FlashvsrTcDecoderIO::kCondVideo, cond_static}});
    }

    PIPELINE_INFO("FlashvsrTcDecoder: xml = %s\n", xml.string().c_str());
    PIPELINE_INFO("FlashvsrTcDecoder: device = %s\n", device.c_str());
    PIPELINE_INFO("FlashvsrTcDecoder: streaming chunk = %d latent frames, %d mem slots, frames_to_trim = %d\n",
                  static_cast<int>(m_chunk_latent_frames),
                  static_cast<int>(m_mem_channels.size()),
                  static_cast<int>(m_frames_to_trim));
    m_tc_decoder_req = core->compile_model(model, device, compile_properties).create_infer_request();
    // Committed only after the compile succeeded, so a failed recompile never reports a resolution
    // that is not the one compiled (`ensure_video_resolution()` then retries on the next call).
    m_target_video_height = target_video_height;
    m_target_video_width = target_video_width;
    // `m_cond_gather` is NOT compiled here: it bakes in the `video_geometry` that only reaches this
    // class through `decode()`. Keep the core and device so it can be built there.
    m_core = std::move(core);
    m_device = device;
    m_compile_properties = compile_properties;
}

bool FlashvsrTcDecoder::ensure_video_resolution(int64_t video_height, int64_t video_width) {
    // A fully dynamic decoder ((0, 0)) takes any resolution as is.
    if (m_tc_decoder_req && (m_target_video_height == 0 ||
                             (m_target_video_height == video_height && m_target_video_width == video_width))) {
        return false;
    }
    // The old compiled model (and its mem-state Variables) is released BEFORE the new one is compiled so
    // two static-shape decoders never coexist on the device. Everything bound to its context goes too.
    m_remote_source = {};
    m_remote_gather = false;
    m_cond_gather = models::FlashvsrTimeGather();
    m_cond_geometry = models::FlashvsrResizeGeometry();
    m_tc_decoder_req = ov::InferRequest();
    load_decoder(m_bundle_dir,
                 m_device,
                 m_core,
                 m_compile_properties,
                 m_expected_chunk_latent_frames,
                 video_height,
                 video_width);
    return true;
}

void FlashvsrTcDecoder::seed_mem_state(int64_t latent_height, int64_t latent_width) {
    auto states = m_tc_decoder_req.query_state();
    for (size_t slot = 0; slot < m_mem_channels.size(); ++slot) {
        const std::string var_id =
            std::string(models::FlashvsrTcDecoderIO::kMemStateVariablePrefix) + std::to_string(slot);
        auto it = std::find_if(states.begin(), states.end(), [&var_id](const ov::VariableState& state) {
            return state.get_name() == var_id;
        });
        OPENVINO_ASSERT(it != states.end(),
                        "FlashvsrTcDecoder: the compiled tc_decoder exposes no state named '",
                        var_id,
                        "' -- re-export the bundle with genai-cli export --extension.");
        if (m_target_video_height > 0 && m_device.rfind("GPU", 0) == 0) {
            // The static Variable has its full shape already; an init-less GPU ReadValue clears
            // an unset state in device memory on the next infer, without a host zero tensor/upload.
            it->reset();
            continue;
        }
        // Allocated INSIDE the loop and released at the end of each iteration: the nine slots
        // together are ~1.4 GiB of f32 at the production geometry, but only one has to exist at a
        // time, so the transient host cost is just the largest single slot.
        //
        // Rank 5 with a singleton axis 2 -- the shape the Variable is declared with, for the
        // intel_gpu layout reason documented in `create_flashvsr_tc_decoder_model`.
        const ov::Shape shape{1,
                              static_cast<size_t>(m_mem_channels[slot]),
                              1,
                              static_cast<size_t>(latent_height * m_mem_spatial_scale[slot]),
                              static_cast<size_t>(latent_width * m_mem_spatial_scale[slot])};
        ov::Tensor zeros(ov::element::f32, shape);
        std::memset(zeros.data(), 0, zeros.get_byte_size());
        it->set_state(zeros);
    }
    m_mem_latent_height = latent_height;
    m_mem_latent_width = latent_width;
    m_mem_seeded = true;
}

ov::Tensor FlashvsrTcDecoder::decode(const ov::Tensor& latents_total_cat,
                                     const ov::Tensor& lq_video,
                                     const models::FlashvsrResizeGeometry& geometry,
                                     int64_t latent_frame_offset,
                                     const FrameSink* on_frames) {
    OPENVINO_ASSERT(geometry.valid(), "FlashvsrTcDecoder::decode: invalid video_geometry");
    if (m_target_video_height > 0) {
        if (latent_frame_offset == 0) {
            // A new clip may come with a new output resolution.
            ensure_video_resolution(geometry.out_h, geometry.out_w);
        } else {
            OPENVINO_ASSERT(m_target_video_height == geometry.out_h && m_target_video_width == geometry.out_w,
                            "FlashvsrTcDecoder::decode: the output resolution changed to ",
                            geometry.out_w,
                            "x",
                            geometry.out_h,
                            " in the middle of a clip (latent_frame_offset=",
                            latent_frame_offset,
                            "); it can only change at the start of a clip");
        }
    }
    OPENVINO_ASSERT(
        m_target_video_height == 0 ||
            (geometry.out_h == m_target_video_height && geometry.out_w == m_target_video_width &&
             latents_total_cat.get_shape().size() == 5 &&
             latents_total_cat.get_shape()[3] == static_cast<size_t>(m_target_video_height / kLatentSpatialScale) &&
             latents_total_cat.get_shape()[4] == static_cast<size_t>(m_target_video_width / kLatentSpatialScale)),
        "FlashvsrTcDecoder::decode: input geometry does not match static target_video_height/target_video_width (",
        m_target_video_height,
        "x",
        m_target_video_width,
        ")");
    OPENVINO_ASSERT(latent_frame_offset >= 0,
                    "FlashvsrTcDecoder::decode: latent_frame_offset must be >= 0, got ",
                    latent_frame_offset);
    // `latent_frame_offset == 0` starts a clip; anything else continues one. See the header.
    const bool starts_clip = (latent_frame_offset == 0);
    // Compiled here rather than in the constructor: `geometry` comes off an input port, which the
    // engine only fills after `acquire_weights()`. Rebuilt only if a later call actually asks for a
    // different output geometry. Same device as the decoder -- see `m_cond_gather`'s declaration.
    if (!m_cond_gather.is_valid() || m_cond_geometry.out_h != geometry.out_h ||
        m_cond_geometry.out_w != geometry.out_w || m_cond_geometry.up_h != geometry.up_h ||
        m_cond_geometry.up_w != geometry.up_w || m_cond_geometry.crop_top != geometry.crop_top ||
        m_cond_geometry.crop_left != geometry.crop_left) {
        m_remote_gather = false;
        m_remote_source = {};
        if (m_device.rfind("GPU", 0) == 0) {
            try {
                m_cond_gather = models::FlashvsrTimeGather(
                    *m_core, m_tc_decoder_req.get_compiled_model().get_context(), geometry, m_compile_properties);
                m_remote_gather = true;
            } catch (const ov::Exception& ex) {
                PIPELINE_WARN("FlashvsrTcDecoder: remote gather unavailable (%s); using host tensors", ex.what());
            }
        }
        if (!m_remote_gather) {
            m_cond_gather = models::FlashvsrTimeGather(*m_core, m_device, geometry, m_compile_properties);
        }
        m_cond_geometry = geometry;
    }

    // `_pipeline_driver.py`/`flashvsr_tiny.py::__call__` feed `cond = LQ_video[:, :, :LQ_cur_idx]`
    // where `LQ_cur_idx = cur_process_idx*8 + 21` for the LAST chunk -- which is exactly
    // `4*T - 3` for `T` accumulated latent frames (29 for the `tiny` T=8 profile, 85 for a
    // 9-chunk T=22 run; verified against a real 768x768 capture, `$DUMP/manifest.json`:
    // `cond_shape=[1,3,85,768,768]`).
    //
    // `TAEHV.decode_video` then calls `PixelShuffle3d(4,8,8)` on it, whose `forward` PREPENDS
    // `ff - F%ff` copies of the FIRST frame when `F % ff != 0` (`(4T-3) % 4 == 1` -> 3 copies):
    //     cond_padded = [f0, f0, f0, f0, f1, ..., f_{4T-4}]        // 4T frames
    // i.e. `cond_padded[i] == lq_video[max(i - cond_pad, 0)]`. The compiled graph takes `4*T_chunk`
    // already-padded frames (`cond_f` is structural), so each call needs the
    // `[4*t, 4*t + 4*T_chunk)` window of that mapping -- which is gathered straight out of
    // `lq_video` below (`FlashvsrTimeGather::gather`'s negative `start` reproduces the
    // replicate-pad). Materializing the padded clip first, as this used to, cost a full extra copy
    // of `lq_video` (~1.1 GiB at 1280x640x121) that stayed alive for the whole decode.
    const auto& lat_shape = latents_total_cat.get_shape();
    OPENVINO_ASSERT(
        lat_shape.size() == 5, "FlashvsrTcDecoder::decode: latents must be (1,C,T,h,w), got rank ", lat_shape.size());
    OPENVINO_ASSERT(lq_video.get_shape().size() == 5,
                    "FlashvsrTcDecoder::decode: lq_video must be (1,3,F,H,W), got rank ",
                    lq_video.get_shape().size());
    const int64_t t_latent = static_cast<int64_t>(lat_shape[2]);
    OPENVINO_ASSERT(t_latent > 0 && t_latent % m_chunk_latent_frames == 0,
                    "FlashvsrTcDecoder::decode: latent frame count ",
                    t_latent,
                    " is not a whole multiple of the IR's per-call chunk ",
                    m_chunk_latent_frames);
    const int64_t latent_height = static_cast<int64_t>(lat_shape[3]);
    const int64_t latent_width = static_cast<int64_t>(lat_shape[4]);
    // `cond_pad` is the `ff - F%ff` lead replication `PixelShuffle3d(4,8,8)` prepends. It is a
    // CONSTANT 3, not a function of the clip length: `(4*T - 3) % 4 == 1` for every `T >= 1`, so
    // `(4 - 1) % 4 == 3` always. Kept in this derived form (rather than written as a literal)
    // because it documents where the number comes from, and it stays correct per chunk.
    const int64_t cond_frames = 4 * t_latent - 3;
    const int64_t cond_pad = (4 - cond_frames % 4) % 4;
    const int64_t cond_per_chunk = 4 * m_chunk_latent_frames;
    const int64_t num_calls = t_latent / m_chunk_latent_frames;
    // Global output frame this call's first KEPT frame lands on. Chunk 0 starts the clip at 0;
    // a continuation chunk starts where the previous one stopped, `4*offset - 3` (offset 6 -> 21,
    // offset 8 -> 29, ... -- exactly the reference's `LQ_pre_idx`).
    const int64_t global_out_start = starts_clip ? 0 : (4 * latent_frame_offset - 3);
    // `frames_to_trim` is the reference's `trim_flag`, true only for the very first call after a
    // `clean_mem()`. A continuation chunk keeps everything the graph produces.
    const int64_t trim = starts_clip ? m_frames_to_trim : 0;

    // The windows this call cuts reach up to global output frame
    // `4*(latent_frame_offset + t_latent) - 3`, which is what `lq_video` must be long enough for.
    // Collapses to the old whole-clip `cond_frames` check when `latent_frame_offset == 0`.
    const int64_t required_lq_frames = 4 * (latent_frame_offset + t_latent) - 3;
    OPENVINO_ASSERT(static_cast<int64_t>(lq_video.get_shape()[2]) >= required_lq_frames,
                    "FlashvsrTcDecoder::decode: lq_video has only ",
                    lq_video.get_shape()[2],
                    " frames, need ",
                    required_lq_frames,
                    " (= 4*(latent_frame_offset + num_latent_frames) - 3)");

    PIPELINE_INFO("FlashvsrTcDecoder: latents_total_cat shape: (1,C,T,h,w) = (%d,%d,%d,%d,%d)",
                  lat_shape[0],
                  lat_shape[1],
                  lat_shape[2],
                  lat_shape[3],
                  lat_shape[4]);
    PIPELINE_INFO("FlashvsrTcDecoder: cond = %d frame(s) of lq_video + %d replicated lead frame(s), %d per call",
                  static_cast<int>(cond_frames),
                  static_cast<int>(cond_pad),
                  static_cast<int>(cond_per_chunk));
    PIPELINE_INFO("FlashvsrTcDecoder: %d streaming call(s) of %d latent frame(s) each",
                  static_cast<int>(num_calls),
                  static_cast<int>(m_chunk_latent_frames));
    PIPELINE_INFO("FlashvsrTcDecoder: latent_frame_offset = %d, output frames start at global frame %d",
                  static_cast<int>(latent_frame_offset),
                  static_cast<int>(global_out_start));

    // A clip STARTS from a clean mem state -- matching `TAEHV.__init__`'s
    // `self.mem = [None] * len(self.decoder)` plus the `clean_mem()` the reference driver does
    // between clips. Static GPU Variables already have the correct shape and are reset for
    // device-side zero initialization; dynamic shapes still need shaped zero tensors via
    // `set_state()` because their IR `ReadValue` initializers are 1x1 placeholders.
    //
    // A CONTINUATION chunk must not do this: the Variables hold the previous chunk's exit state
    // and that is precisely what makes this call a continuation rather than a restart.
    OPENVINO_ASSERT(starts_clip ||
                        (m_mem_seeded && m_mem_latent_height == latent_height && m_mem_latent_width == latent_width),
                    "FlashvsrTcDecoder::decode: latent_frame_offset=",
                    latent_frame_offset,
                    " continues a clip, but no mem state for this latent geometry (",
                    latent_height,
                    "x",
                    latent_width,
                    ") exists. Chunks must be decoded in ascending order starting at offset 0 "
                    "on the same decoder instance.");
    if (starts_clip) {
        PROFILE(pm_seed, "tc_decoder seed mem state");
        seed_mem_state(latent_height, latent_width);
    }

    // Upload lq_video once per clip, not once per chunk. Continuation calls (per-chunk mode) pass the
    // same whole-clip tensor, so the device copy made when the clip started is reused; a different
    // shape means a different clip and forces a fresh upload. The remote window and decoder share a
    // context; AdaIN still needs a host copy of each window as its style input.
    if (m_remote_gather && (starts_clip || !m_remote_source || m_remote_source.get_shape() != lq_video.get_shape())) {
        PROFILE(pm_upload, "tc_decoder upload source video");
        m_remote_source = {};
        auto context = m_tc_decoder_req.get_compiled_model().get_context();
        m_remote_source = context.create_tensor(lq_video.get_element_type(), lq_video.get_shape());
        m_remote_source.copy_from(lq_video);
    }

    // The clip is assembled DIRECTLY as u8, chunk by chunk, and the AdaIN color fix is applied to
    // each chunk on the way in (`flashvsr_adain_color_fix_to_u8`). Two full-size f32 buffers used
    // to exist here -- this accumulator plus the one `flashvsr_adain_color_fix` allocated for its
    // return value -- which at 1920x1152x117 cost 2 x 3.1 GB on top of the ~3.2 GB `lq_video` this
    // call already holds. AdaIN's statistics are per-(frame, channel) over the spatial axes only,
    // so applying it per chunk is numerically identical to applying it to the assembled clip, and
    // the u8 quantization is exactly the one `SaveVideoModule` would have applied to the f32 clip.
    // Net: 3.1 GB of u8 output instead of 6.2 GB of f32 scratch + output.
    //
    // With `on_frames` the clip is not assembled at all: each call's kept frames are colour-fixed
    // into a small per-call tensor and handed to the sink, then dropped, so the decoded output never
    // costs more than one call's frames of host memory. The pixels are identical to the assembled
    // clip's (same AdaIN window, same quantization); only where they land differs.
    ov::Tensor frames_u8;
    int64_t written = 0;
    bool stopped = false;
    for (int64_t call = 0; call < num_calls; ++call) {
        // Per-chunk profiling scopes (no-ops unless PIPELINE_ENABLE_PROFILE=1). With PIPELINE_ENABLE_PROFILE_MEM=ON
        // they attribute this loop's host-memory growth to a specific step, which is how the
        // decode-stage peak was accounted for: the steady-state per-chunk delta is just `frames_u8`
        // paging in, while the two ~1.5 GB steps are `m_mem_cur`'s memset and the plugin's first
        // write of `m_mem_nxt`.
        PROFILE(pm_chunk, std::string("tc_decoder chunk[") + std::to_string(call) + "]");
        // `t0` is this call's position on the WHOLE clip's latent timeline, not just within this
        // invocation -- every window below is cut in global coordinates, which is what lets a
        // continuation chunk line up with the frames earlier calls already produced.
        const int64_t t0 = latent_frame_offset + call * m_chunk_latent_frames;

        // Host AdaIN still needs a style window. On GPU the gathered tensor stays remote for the
        // decoder infer, then only this window is downloaded for AdaIN (not the full source clip).
        // Both tensors outlive the inference and color fix in this chunk.
        ov::Tensor cond_window;
        ov::Tensor remote_window;
        {
            PROFILE(pm_bind, "tc_decoder cut and bind inputs");
            m_tc_decoder_req.set_tensor(
                models::FlashvsrTcDecoderIO::kLatentsChunk,
                slice_frame_range(latents_total_cat, call * m_chunk_latent_frames, m_chunk_latent_frames));
            if (m_remote_gather) {
                remote_window = m_cond_gather.gather_remote(m_remote_source, t0 * 4 - cond_pad, cond_per_chunk);
                m_tc_decoder_req.set_tensor(models::FlashvsrTcDecoderIO::kCondVideo, remote_window);
            } else {
                cond_window = m_cond_gather.gather(lq_video, t0 * 4 - cond_pad, cond_per_chunk);
                m_tc_decoder_req.set_tensor(models::FlashvsrTcDecoderIO::kCondVideo, cond_window);
            }
            // Nothing to bind for the mem state: it lives in the request's `Variable`s, which the
            // graph's own `ReadValue`/`Assign` pair carries from one `infer()` to the next.
        }

        {
            PROFILE(pm_infer, "tc_decoder infer");
            m_tc_decoder_req.infer();
        }

        if (m_remote_gather) {
            PROFILE(pm_style, "tc_decoder download AdaIN style");
            cond_window = ov::Tensor(ov::element::f32, remote_window.get_shape());
            remote_window.copy_to(cond_window);
        }

        PROFILE(pm_post, "tc_decoder assemble");
        const auto chunk = m_tc_decoder_req.get_tensor(models::FlashvsrTcDecoderIO::kFrames);
        const int64_t produced = static_cast<int64_t>(chunk.get_shape()[2]);
        // The steady-state graph never trims; the reference's `trim_flag` is true only for the very
        // first call after a `clean_mem()`, i.e. the first call of the chunk that STARTS the clip,
        // so drop those leading frames here instead. A continuation chunk has `trim == 0`.
        const int64_t skip = (call == 0) ? trim : 0;
        OPENVINO_ASSERT(produced > skip,
                        "FlashvsrTcDecoder::decode: call ",
                        call,
                        " produced only ",
                        produced,
                        " frames, cannot drop ",
                        skip);
        if (!on_frames && !frames_u8) {
            ov::Shape out_shape = chunk.get_shape();
            out_shape[2] = static_cast<size_t>(num_calls * produced - trim);
            frames_u8 = ov::Tensor(ov::element::u8, out_shape);
        }
        // AdaIN's style is `LQ_video[:, :, :frames.shape[2]]`, i.e. output frame `j` of the WHOLE
        // clip is colour-matched against `lq_video` frame `j`. This call's kept frames land at
        // local output frames `[written, written + kept)`, i.e. global frames
        // `[global_out_start + written, ...)`, so they need
        // `lq_video[global_out_start + written ...]`.
        //
        // That window is ALREADY inside `cond_window`, so it is taken from there rather than from
        // `lq_video` itself: `cond_window[i] == lq_video[clamp(4*t0 - cond_pad + i, 0, F-1)]`, hence
        // `lq_video[global_out_start + written + j] == cond_window[style_offset + j]` with
        //     style_offset = global_out_start + written - 4*t0 + cond_pad.
        // (`global_out_start` is 0 for the chunk that starts the clip, so this collapses to the
        // original whole-clip expression.) Every index this reaches is `>= 0` and `< F`, so the
        // clamp is a no-op over exactly this sub-range -- the values are IDENTICAL, not an
        // approximation.
        //
        // WHY IT MATTERS: `flashvsr_adain_color_fix_to_u8` calls `style.data<float>()`. Passing
        // `lq_video` there forced the whole clip (~3.2 GB at 1920x1152x121) to be host-resident and
        // was the last host dereference of it anywhere in the flashvsr path; with it gone, every
        // consumer reaches `lq_video` only through the compiled `flashvsr_time_gather` graph.
        const int64_t kept = produced - skip;
        const int64_t style_offset = global_out_start + written - t0 * 4 + cond_pad;
        OPENVINO_ASSERT(style_offset >= 0 && style_offset + kept <= cond_per_chunk,
                        "FlashvsrTcDecoder::decode: call ",
                        call,
                        " needs AdaIN style frames [",
                        style_offset,
                        ", ",
                        style_offset + kept,
                        ") of its ",
                        cond_per_chunk,
                        "-frame cond window, which does not fit -- the IR's frames_to_trim (",
                        m_frames_to_trim,
                        ") disagrees with the PixelShuffle3d lead pad (",
                        cond_pad,
                        "), so the two windows no longer line up");
        if (on_frames) {
            ov::Shape segment_shape = chunk.get_shape();
            segment_shape[2] = static_cast<size_t>(kept);
            ov::Tensor segment(ov::element::u8, segment_shape);
            models::flashvsr_adain_color_fix_to_u8(
                chunk, skip, cond_window, style_offset, kept, segment, 0, -1.0f, 1.0f);
            written += kept;
            // `false` is the sink asking to stop: nothing after this call is decoded, which also
            // saves its GPU work. The mem state is then left mid-clip, which is fine because the
            // next clip (`latent_frame_offset == 0`) re-seeds it.
            if (!(*on_frames)(segment)) {
                stopped = true;
                break;
            }
            continue;
        }
        models::flashvsr_adain_color_fix_to_u8(
            chunk, skip, cond_window, style_offset, kept, frames_u8, written, -1.0f, 1.0f);
        written += kept;
    }

    if (on_frames) {
        PIPELINE_INFO("FlashvsrTcDecoder: streamed %d frame(s) to the sink%s",
                      static_cast<int>(written),
                      stopped ? " (stopped early)" : "");
        // Nothing was assembled: the frames only ever existed one call at a time.
        return {};
    }

    OPENVINO_ASSERT(written == static_cast<int64_t>(frames_u8.get_shape()[2]),
                    "FlashvsrTcDecoder::decode: assembled ",
                    written,
                    " frames but the output tensor holds ",
                    frames_u8.get_shape()[2]);

    return frames_u8;
}

}  // namespace ov::pipeline::flashvsr
