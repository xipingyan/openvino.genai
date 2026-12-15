// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

namespace ov {
namespace pipeline {
namespace modeling {

enum class RopePrecisionPolicy {
    Default,
    PreserveCosSin,
    PreserveCosSinAndOp,
};

struct OpPolicy {
    bool use_internal_fc = true;
    bool use_internal_rms = false;
    bool use_internal_rope = true;
    bool use_internal_sdpa = false;
    RopePrecisionPolicy rope_precision = RopePrecisionPolicy::Default;
    bool use_fused_moe = false;
};

}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
