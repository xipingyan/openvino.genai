// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Standalone mask gate: a unit test that builds only the local-attention block mask, before that
// mask is wired into the full `dit` graph. As already documented by the pre-existing
// `modeling_flashvsr_attention_mask.cpp` spike, `$DATA`'s `attn.safetensors` captures only store
// the FINAL boolean `base_blockmask` (mask + real pooled Q/K scores -> TopK), not the intermediate
// local-mask term in isolation -- so a bit-exact diff against a captured `base_blockmask` cannot
// isolate the local-mask algorithm alone without re-deriving real pooled scores (a `dit`-graph-
// level concern, exercised instead by `modeling_flashvsr_dit.cpp`'s golden `Step0Block0`-style
// tests once the full attention path runs). This spike instead validates the local-mask ALGORITHM
// itself against an INDEPENDENT (hand-written, non-tautological) re-derivation of `build_local_
// block_mask_shifted_vec_normal_slide` (`$DATA/torch_ref/wan_video_dit.py:66-90`) + its `[n_q_
// blocks, n_kv_blocks]` tiling, at both the real `tiny` (128x128 -> base_h=base_w=1) profile and a
// larger synthetic geometry that actually exercises the window boundary (unlike `tiny`, whose
// single-block grid is trivially "always fully visible" and would not catch a boundary-clipping
// bug). NOTE (honesty, matching prior sessions' documented gaps): there is also no per-block
// `03_attn` capture at all at `prod` (768x768) -- `golden/prod/03_attn/` is present but EMPTY (no
// captured files) -- so this spike's "repeat at prod against the boundary capture" cannot be done
// either; the synthetic larger-geometry case below is this spike's substitute stress test.
#include "families/flashvsr/runtime/modeling_flashvsr_dynamic_block_mask.hpp"

#include "modeling/ops/context.hpp"

#include <cstring>
#include <gtest/gtest.h>
#include <openvino/core/model.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/runtime/core.hpp>
#include <utility>
#include <vector>

namespace models = ov::pipeline::modeling::models;

namespace {

// Independent re-derivation of `build_local_block_mask_shifted_vec_normal_slide(base_h, base_w,
// local_range, local_range, include_self=True)` + `generate_draft_block_mask`'s `[n_q_blocks, n_kv_
// blocks]` tiling, written from `$DATA/torch_ref/wan_video_dit.py:66-90` WITHOUT looking at
// `compute_flashvsr_local_block_mask`'s implementation, to catch a bug the shared function's own
// author might have baked into both the "production" code and a copy-pasted test.
std::vector<float> reference_local_block_mask(
    int64_t base_h, int64_t base_w, int64_t local_range, int64_t n_q_blocks, int64_t n_kv_blocks) {
    const int64_t base_n = base_h * base_w;
    const int64_t half = local_range / 2;
    std::vector<float> out(static_cast<size_t>(n_q_blocks * n_kv_blocks), -1.0e9f);
    for (int64_t qi = 0; qi < n_q_blocks; ++qi) {
        const int64_t a = qi % base_n;
        const int64_t ar = a / base_w;
        const int64_t ac = a % base_w;
        for (int64_t ki = 0; ki < n_kv_blocks; ++ki) {
            const int64_t b = ki % base_n;
            const int64_t br = b / base_w;
            const int64_t bc = b % base_w;
            // Torch: `start_r = ar - half; end_r = start_r + local_range - 1` -> `br` in
            // `[ar-half, ar-half+local_range-1]`, equivalently `|br - ar| <= half` when
            // `local_range` is odd (both bounds land symmetrically around `ar`).
            const bool in_row = (br >= ar - half) && (br <= ar - half + local_range - 1);
            const bool in_col = (bc >= ac - half) && (bc <= ac - half + local_range - 1);
            out[static_cast<size_t>(qi * n_kv_blocks + ki)] = (in_row && in_col) ? 0.0f : -1.0e9f;
        }
    }
    return out;
}

void expect_mask_matches_reference(
    int64_t base_h, int64_t base_w, int64_t local_range, int64_t n_frames_q, int64_t n_frames_kv) {
    const int64_t base_n = base_h * base_w;
    const int64_t n_q = n_frames_q * base_n;
    const int64_t n_kv = n_frames_kv * base_n;
    const models::FlashvsrLocalBlockMaskShape shape{base_h, base_w, local_range, n_q, n_kv};

    const std::vector<float> actual = models::compute_flashvsr_local_block_mask(shape);
    const std::vector<float> expected = reference_local_block_mask(base_h, base_w, local_range, n_q, n_kv);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_FLOAT_EQ(actual[i], expected[i]) << "mismatch at flat index " << i << " (base_h=" << base_h
                                                << ", base_w=" << base_w << ", local_range=" << local_range << ")";
    }
}

}  // namespace

// The real `tiny` (128x128) profile: `h=w=8`, `base_h=base_w=h/8=w/8=1` -- a single-block spatial
// grid where every position is trivially within ANY `local_range>=1` window of itself (no boundary
// clipping ever triggers). Included because it is the ONLY geometry with a real `$DATA` capture
// (`golden/tiny/03_attn/*`), even though it cannot exercise clipping.
TEST(ModelingFlashvsrDynamicBlockMaskTest, TinyProfileSingleBlockGridAllVisible) {
    // step000 (f=6, first chunk): n_q=n_kv=3 (3 temporal blocks, no incoming cache).
    expect_mask_matches_reference(/*base_h=*/1, /*base_w=*/1, /*local_range=*/11, /*n_frames_q=*/3, /*n_frames_kv=*/3);
    // step001 (f=2, steady state): n_q=1, n_kv=4 (1 new temporal block + kv_len=3 cache blocks).
    expect_mask_matches_reference(/*base_h=*/1, /*base_w=*/1, /*local_range=*/11, /*n_frames_q=*/1, /*n_frames_kv=*/4);
}

// Synthetic larger geometry (substitutes for the missing `prod` boundary capture -- see file doc
// comment): `base_h=base_w=5` with `local_range=3` (`half=1`) is small enough to hand-verify a few
// entries and DOES exercise real corner/edge clipping (e.g. block (0,0)'s window only reaches
// `[0,1]x[0,1]`, not the full `[-1,1]x[-1,1]` a middle block gets).
TEST(ModelingFlashvsrDynamicBlockMaskTest, SyntheticGeometryExercisesWindowClipping) {
    expect_mask_matches_reference(/*base_h=*/5, /*base_w=*/5, /*local_range=*/3, /*n_frames_q=*/1, /*n_frames_kv=*/1);
    // Multi-block tiling (mirrors 3 temporal chunks all sharing the same spatial grid, as `dit`'s
    // `f/wf` temporal windows do).
    expect_mask_matches_reference(/*base_h=*/5, /*base_w=*/5, /*local_range=*/3, /*n_frames_q=*/3, /*n_frames_kv=*/3);
}

// Corner block (0,0) of a 5x5 grid, `local_range=3` (`half=1`): only `{(0,0),(0,1),(1,0),(1,1)}`
// should be visible -- hand-verified against the reference above, pinned explicitly here so a
// future change to either implementation cannot silently drift both together.
TEST(ModelingFlashvsrDynamicBlockMaskTest, CornerBlockClipsToInBoundsNeighborsOnly) {
    const models::FlashvsrLocalBlockMaskShape shape{/*base_h=*/5,
                                                    /*base_w=*/5,
                                                    /*local_range=*/3,
                                                    /*n_q_blocks=*/25,
                                                    /*n_kv_blocks=*/25};
    const std::vector<float> mask = models::compute_flashvsr_local_block_mask(shape);
    // Row 0 (query block (0,0)) over the 25 kv blocks (row-major b = br*5+bc).
    for (int64_t b = 0; b < 25; ++b) {
        const int64_t br = b / 5;
        const int64_t bc = b % 5;
        const bool expect_visible = (br == 0 || br == 1) && (bc == 0 || bc == 1);
        EXPECT_FLOAT_EQ(mask[static_cast<size_t>(b)], expect_visible ? 0.0f : -1.0e9f) << "kv block " << b;
    }
}

// Design-(b) plumbing: the graph-build-time `ops::constant` path and the inference-time raw-
// `ov::Tensor` path (`make_flashvsr_local_block_mask_constant`/`make_flashvsr_local_block_mask_
// tensor`) must produce IDENTICAL values (both call the same `compute_flashvsr_local_block_mask`,
// this test guards against either wrapper accidentally diverging, e.g. a transposed fill order).
TEST(ModelingFlashvsrDynamicBlockMaskTest, ConstantAndRuntimeTensorPathsAgree) {
    const models::FlashvsrLocalBlockMaskShape shape{/*base_h=*/2,
                                                    /*base_w=*/2,
                                                    /*local_range=*/3,
                                                    /*n_q_blocks=*/4,
                                                    /*n_kv_blocks=*/4};

    ov::pipeline::modeling::OpContext op_ctx;
    auto mask_tensor = models::make_flashvsr_local_block_mask_constant(&op_ctx, shape);
    auto constant_node = ov::as_type_ptr<ov::op::v0::Constant>(mask_tensor.output().get_node_shared_ptr());
    ASSERT_NE(constant_node, nullptr);
    ov::Core core;
    auto model = std::make_shared<ov::Model>(ov::OutputVector{mask_tensor.output()}, ov::ParameterVector{});
    auto compiled = core.compile_model(model, "CPU");
    auto request = compiled.create_infer_request();
    request.infer();
    const auto constant_output = request.get_output_tensor();

    const ov::Tensor runtime_tensor = models::make_flashvsr_local_block_mask_tensor(shape);
    ASSERT_EQ(constant_output.get_shape(), runtime_tensor.get_shape());
    const auto* a = constant_output.data<float>();
    const auto* b = runtime_tensor.data<float>();
    for (size_t i = 0; i < constant_output.get_size(); ++i) {
        EXPECT_FLOAT_EQ(a[i], b[i]) << "mismatch at index " << i;
    }
}

// `compute_flashvsr_local_block_mask_base` (the `ov::op::internal::DraftBlockMask`-flavored,
// untiled `[HW,HW]` boolean counterpart -- see its doc comment) must agree in POLARITY with
// `compute_flashvsr_local_block_mask`'s own untiled `base_mask` (i.e. `n_q_blocks == n_kv_blocks ==
// HW`, one temporal frame, so tiling is a no-op): `1` where the float mask is `0.0f` (kept), `0`
// where it is `-1.0e9f` (masked).
TEST(ModelingFlashvsrDynamicBlockMaskTest, BaseMaskMatchesFloatMaskPolarity) {
    constexpr int64_t base_h = 5, base_w = 5, local_range = 3;
    constexpr int64_t hw = base_h * base_w;
    const models::FlashvsrLocalBlockMaskShape shape{base_h, base_w, local_range, hw, hw};

    const std::vector<float> float_mask = models::compute_flashvsr_local_block_mask(shape);
    const std::vector<uint8_t> base_mask = models::compute_flashvsr_local_block_mask_base(base_h, base_w, local_range);
    ASSERT_EQ(float_mask.size(), base_mask.size());
    for (size_t i = 0; i < float_mask.size(); ++i) {
        const bool float_kept = float_mask[i] == 0.0f;
        EXPECT_EQ(static_cast<bool>(base_mask[i]), float_kept) << "mismatch at flat index " << i;
    }
}

// Shape is exactly `HW*HW` with no temporal tiling, for a few representative geometries.
TEST(ModelingFlashvsrDynamicBlockMaskTest, BaseMaskShapeIsHWSquared) {
    for (const auto& [base_h, base_w] : std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {5, 5}, {2, 3}}) {
        const auto mask = models::compute_flashvsr_local_block_mask_base(base_h, base_w, /*local_range=*/3);
        EXPECT_EQ(mask.size(), static_cast<size_t>(base_h * base_w * base_h * base_w))
            << "base_h=" << base_h << " base_w=" << base_w;
    }
}

// Every block's local window includes itself (odd `local_range`'s symmetric half-window always
// covers its own center) -- the diagonal of the `[HW,HW]` base mask must always be `1`.
TEST(ModelingFlashvsrDynamicBlockMaskTest, BaseMaskDiagonalIsAlwaysSelfInclusive) {
    constexpr int64_t base_h = 5, base_w = 5, local_range = 3;
    const auto mask = models::compute_flashvsr_local_block_mask_base(base_h, base_w, local_range);
    const int64_t hw = base_h * base_w;
    for (int64_t a = 0; a < hw; ++a) {
        EXPECT_EQ(mask[static_cast<size_t>(a * hw + a)], 1) << "diagonal index " << a;
    }
}

// `make_flashvsr_local_block_mask_base_tensor`'s `ov::Tensor` (u8, `[HW,HW]`) must hold exactly
// `compute_flashvsr_local_block_mask_base`'s values -- the wrapper's only job is shape/dtype/copy.
TEST(ModelingFlashvsrDynamicBlockMaskTest, BaseTensorMatchesBaseVectorAndHasExpectedShape) {
    constexpr int64_t base_h = 5, base_w = 5, local_range = 3;
    constexpr int64_t hw = base_h * base_w;

    const auto expected = models::compute_flashvsr_local_block_mask_base(base_h, base_w, local_range);
    const ov::Tensor tensor = models::make_flashvsr_local_block_mask_base_tensor(base_h, base_w, local_range);

    ASSERT_EQ(tensor.get_element_type(), ov::element::u8);
    ASSERT_EQ(tensor.get_shape(), (ov::Shape{static_cast<size_t>(hw), static_cast<size_t>(hw)}));
    const auto* data = tensor.data<uint8_t>();
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(data[i], expected[i]) << "mismatch at index " << i;
    }
}
