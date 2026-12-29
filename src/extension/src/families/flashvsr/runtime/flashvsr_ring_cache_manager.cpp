// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include "families/flashvsr/runtime/flashvsr_ring_cache_manager.hpp"

#include "engine/core/logger.hpp"
#include "families/flashvsr/runtime/modeling_flashvsr_dit.hpp"

#include <openvino/core/except.hpp>
#include <openvino/core/model.hpp>
#include <openvino/core/partial_shape.hpp>
#include <openvino/core/shape.hpp>
#include <openvino/op/broadcast.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/result.hpp>
#include <openvino/runtime/compiled_model.hpp>
#include <openvino/runtime/core.hpp>
#include <openvino/runtime/infer_request.hpp>
#include <openvino/runtime/intel_gpu/remote_properties.hpp>
#include <openvino/runtime/remote_context.hpp>
#include <openvino/runtime/remote_tensor.hpp>
#include <openvino/runtime/tensor.hpp>
#include <string>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace models {

namespace {

// One `cache_k.<i>`/`cache_v.<i>` Parameter's name and concrete (fully-static) shape, the latter
// resolved from the Parameter's own declared `PartialShape` with its one dynamic axis
// (`ring_token_len`, axis 1 -- see `create_flashvsr_dit_model`'s `[1, -1, num_heads, head_dim]`
// declaration, `BlockSparseAttention`'s own native layout) filled in from the caller-supplied
// `ring_token_len`. `type` is read verbatim off the Parameter (`f16` normally, `u8` under
// `FlashvsrCachePrecision::Int8`) -- this file never hardcodes either, so no change was needed here
// to support the int8 cache.
struct CacheParamInfo {
    std::string name;
    ov::Shape shape;
    ov::element::Type type;
};

// Collects every `<prefix><i>` Parameter on `compiled`'s own ports -- the DiT block count comes from
// the compiled graph itself (mirrors `flashvsr_streaming_runtime.cpp`'s own `detect_num_dit_layers`
// introspect-the-compiled-graph pattern), never a caller-supplied count.
std::vector<CacheParamInfo> collect_cache_params(const ov::CompiledModel& compiled,
                                                 const char* prefix,
                                                 int64_t ring_token_len) {
    std::vector<CacheParamInfo> result;
    for (const auto& input : compiled.inputs()) {
        bool matches = false;
        for (const auto& name : input.get_names()) {
            if (name.rfind(prefix, 0) == 0) {
                matches = true;
                break;
            }
        }
        if (!matches) {
            continue;
        }
        const auto pshape = input.get_partial_shape();
        OPENVINO_ASSERT(pshape.rank().is_static() && pshape.size() == 4,
                        "FlashvsrRingCacheManager: '",
                        prefix,
                        "' Parameter must be rank-4 ([1, Lk_cache, num_heads, head_dim]), got ",
                        pshape);
        ov::Shape shape(4);
        for (size_t axis = 0; axis < 4; ++axis) {
            shape[axis] = pshape[axis].is_static() ? static_cast<size_t>(pshape[axis].get_length())
                                                   : static_cast<size_t>(ring_token_len);
        }
        // `input.get_any_name()` is whichever of this port's tensor names sorts first, which may not
        // be the `cache_k.<i>`/`cache_v.<i>` prefix name itself if the port carries more than one
        // alias -- re-derive the exact name we matched on above instead of trusting it.
        std::string matched_name;
        for (const auto& name : input.get_names()) {
            if (name.rfind(prefix, 0) == 0) {
                matched_name = name;
                break;
            }
        }
        result.push_back(CacheParamInfo{matched_name, shape, input.get_element_type()});
    }
    return result;
}

}  // namespace

void FlashvsrRingCacheManager::bind(ov::Core& core, ov::InferRequest& request, int64_t ring_token_len) {
    OPENVINO_ASSERT(
        ring_token_len > 0, "FlashvsrRingCacheManager::bind: ring_token_len must be positive, got ", ring_token_len);

    auto compiled = request.get_compiled_model();
    auto k_params = collect_cache_params(compiled, FlashvsrDitIO::kCacheKPrefix, ring_token_len);
    auto v_params = collect_cache_params(compiled, FlashvsrDitIO::kCacheVPrefix, ring_token_len);
    OPENVINO_ASSERT(!k_params.empty() && k_params.size() == v_params.size(),
                    "FlashvsrRingCacheManager::bind: dit model exposes no (or mismatched) cache_k.<i>/"
                    "cache_v.<i> Parameters (found ",
                    k_params.size(),
                    " cache_k, ",
                    v_params.size(),
                    " cache_v)");

    // Branch-identification log (runtime/pipeline-path side): infer which cache precision/quant-mode
    // this ALREADY-COMPILED graph actually carries by reading the real, concrete Parameter shapes
    // this function just collected -- deliberately not trusting any config value, so a stale IR
    // exported before a config change (or carrying a different mode than the one the caller thinks it
    // requested) shows up here independently of the export-time log in `create_flashvsr_dit_model`.
    // Detection mirrors `ov::op::PagedAttentionExtension`'s own shape_infer convention (see the
    // `sdpa-to-pa-block-pool` BKM skill, section 1.4): BY_CHANNEL is the only mode where the K and V
    // cache widths diverge (K = head_dim + head_dim/4, V = head_dim + 4), so comparing the two
    // collected widths is sufficient -- no dedicated attribute needs to be read back off the op.
    {
        const bool is_int8_cache = k_params.front().type == ov::element::u8;
        const char* cache_branch = "fp16";
        if (is_int8_cache) {
            cache_branch =
                (k_params.front().shape[3] != v_params.front().shape[3]) ? "int8_by_channel" : "int8_by_token";
        }
        PIPELINE_INFO(
            "FlashvsrRingCacheManager::bind: detected cache branch=%s (dtype=%s, cache_k width=%zu, "
            "cache_v width=%zu)",
            cache_branch,
            is_int8_cache ? "u8" : "f16",
            k_params.front().shape[3],
            v_params.front().shape[3]);
    }

    ov::RemoteContext remote_context = compiled.get_context();

    // Step 1: allocate a `USM_DEVICE_BUFFER` RemoteTensor per cache_k/cache_v Parameter -- NOT the
    // default `create_tensor()` allocation (`cl_mem`), which is a confirmed cross-`CompiledModel`-
    // lifetime numerical-corruption source (see this class's header doc comment).
    std::vector<std::pair<std::string, ov::RemoteTensor>> bindings;
    bindings.reserve(k_params.size() + v_params.size());
    for (const auto& info : k_params) {
        bindings.emplace_back(info.name,
                              remote_context.create_tensor(
                                  info.type,
                                  info.shape,
                                  {ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER)}));
    }
    for (const auto& info : v_params) {
        bindings.emplace_back(info.name,
                              remote_context.create_tensor(
                                  info.type,
                                  info.shape,
                                  {ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER)}));
    }

    // Step 2: zero-fill every RemoteTensor in ONE shot -- UNCONDITIONAL, including `BlockSparse`/
    // `cm_kernel` mode. That mode's own main attention compute never reads a not-yet-written ring
    // slot (`DraftBlockMask`'s `valid_slots` masking + `BlockSparseAttention`'s block-skip), but
    // `DraftBlockMask`'s own score computation runs BEFORE that masking exists: its pooling stage
    // (`draft_block_mask_pool.cm`) unconditionally mean-pools EVERY physical cache window, including
    // ones beyond `valid_slots`, to produce the very scores `valid_slots` then masks -- for an int8
    // cache this dequantizes that window's packed (scale, zero-point) `half` pair, and leaving that
    // memory uninitialized risks a bit pattern landing in `half`'s NaN/Inf range, which `-inf` masking
    // cannot suppress after the fact (`NaN + (-1e9) == NaN`). Zero-filling makes every not-yet-written
    // window read back as a well-defined, finite value instead.
    //
    // Deliberately `Broadcast(Constant(0, scalar), shape_param) -> Result` per RemoteTensor, NOT a
    // full-shape `Constant(0, tensor.get_shape())`: the cache across all layers can be several GiB
    // (e.g. ~9.5 GB at 1152x1920), and a full-shape `Constant` gets materialized as host-resident
    // model weights at `compile_model()` time -- doubling peak host memory for the whole zero-init
    // and adding real JIT latency, just to describe "all zeros". The scalar `Constant` here is a
    // couple of bytes regardless of cache size; the actual per-tensor shape is supplied at `infer()`
    // time through `shape_param`'s tensor (a handful of `int64`s), which also keeps the shape a
    // runtime value instead of a compile-time constant, so `ConstantFolding` cannot pre-materialize
    // `Broadcast` back into a full-shape `Constant` underneath this.
    //
    // `zero_model`/`zero_compiled`/`zero_request` are deliberately scoped to this block: `infer()` is
    // synchronous (the zero-fill is guaranteed complete before the block exits), and the three locals
    // going out of scope immediately afterward releases the throwaway compiled model's plugin/device
    // resources right away instead of keeping them alive for the rest of `bind()` (or, were one of
    // them accidentally hoisted, for the lifetime of `request` itself).
    {
        ov::ParameterVector zero_params;
        ov::OutputVector zero_outputs;
        zero_params.reserve(bindings.size());
        zero_outputs.reserve(bindings.size());
        for (const auto& [name, tensor] : bindings) {
            auto zero_value = ov::op::v0::Constant::create(tensor.get_element_type(), ov::Shape{}, {0});
            auto shape_param =
                std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{tensor.get_shape().size()});
            auto zero_broadcast = std::make_shared<ov::op::v3::Broadcast>(zero_value, shape_param);
            auto zero_result = std::make_shared<ov::op::v0::Result>(zero_broadcast->output(0));
            zero_params.push_back(shape_param);
            zero_outputs.push_back(zero_result->output(0));
        }
        auto zero_model = std::make_shared<ov::Model>(zero_outputs, zero_params, "flashvsr_ring_cache_zero_init");
        auto zero_compiled = core.compile_model(zero_model, remote_context);
        auto zero_request = zero_compiled.create_infer_request();
        for (size_t i = 0; i < bindings.size(); ++i) {
            const auto& tensor = bindings[i].second;
            const auto& shape = tensor.get_shape();
            ov::Tensor shape_tensor(ov::element::i64, ov::Shape{shape.size()});
            auto* shape_data = shape_tensor.data<int64_t>();
            for (size_t axis = 0; axis < shape.size(); ++axis) {
                shape_data[axis] = static_cast<int64_t>(shape[axis]);
            }
            zero_request.set_input_tensor(i, shape_tensor);
            zero_request.set_output_tensor(i, tensor);
        }
        zero_request.infer();
    }

    // Step 3: bind each RemoteTensor to `request`'s matching `cache_k.<i>`/`cache_v.<i>` Parameter
    // port -- exactly once. See this class's header doc comment for why re-binding mid-stream would
    // break cross-chunk persistence. Unlike an earlier revision of this design, no companion
    // `.carry_out` Result port exists any more: the ring write-back is fused directly into each
    // layer's own `BlockSparseAttention` op, so this Parameter is already a real input to a real,
    // non-orphaned op -- a single port binding is sufficient.
    for (const auto& [name, tensor] : bindings) {
        request.set_tensor(name, tensor);
    }

    PIPELINE_INFO(
        "FlashvsrRingCacheManager::bind: allocated+zero-initialized+bound %zu cache_k.<i> and %zu "
        "cache_v.<i> USM_DEVICE_BUFFER RemoteTensors (ring_token_len=%lld)",
        k_params.size(),
        v_params.size(),
        static_cast<long long>(ring_token_len));
}

int64_t FlashvsrRingCacheManager::compute_ring_token_len(int64_t kv_len, int64_t out_h, int64_t out_w) {
    return kv_len * flashvsr_block_grid(out_h, out_w).one_len * kFlashvsrBlockS;
}

}  // namespace models
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
