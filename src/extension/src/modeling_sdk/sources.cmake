# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Generic modeling SDK subset (graph-building helpers) used by family runtimes. Explicit list (G12).
set(GENAI_EXT_MODELING_SDK_SOURCES
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/builder_context.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/ops/context.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/ops/ops.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/ops/shape.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/ops/tensor.cpp")
