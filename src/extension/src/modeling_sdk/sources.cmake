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

# Parts of the SDK that only the model converter needs (module tree, NN layers, weight loaders). They use OpenVINO
# developer-only headers (ov_ops/*), so they are built only with GENAI_EXT_WITH_CONVERTER. Explicit list (G12).
set(GENAI_EXT_MODELING_SDK_CONVERTER_SOURCES
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/module.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/ops/llm.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/ops/nn.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/ops/precision.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/ops/tensor_ops.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/weights/dense_weight_finalizer.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/weights/weight_loader.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/modeling/weights/weight_parameter.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/loaders/weight_name_mapper.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/safetensors_utils/safetensors_loader.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/safetensors_utils/safetensors_weight_source.cpp"
    "${GENAI_EXT_ROOT}/src/modeling_sdk/safetensors_utils/torch_pickle_loader.cpp")
