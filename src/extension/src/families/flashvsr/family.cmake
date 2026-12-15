# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

include("${GENAI_EXT_ROOT}/src/modeling_sdk/sources.cmake")

# FlashVSR runtime (host streaming loop, ring cache, graph helpers). Explicit list (G12).
set(GENAI_EXT_FLASHVSR_RUNTIME_SOURCES
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/flashvsr_ring_cache_manager.cpp"
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/flashvsr_streaming_runtime.cpp"
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/modeling_flashvsr_adain.cpp"
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/modeling_flashvsr_config.cpp"
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/modeling_flashvsr_dit.cpp"
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/modeling_flashvsr_dynamic_block_mask.cpp"
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/modeling_flashvsr_legal_shape.cpp"
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/modeling_flashvsr_rope.cpp"
    "${GENAI_EXT_ROOT}/src/families/flashvsr/runtime/modeling_flashvsr_time_gather.cpp")

list(APPEND GENAI_EXT_FAMILY_SOURCES
    ${GENAI_EXT_FLASHVSR_RUNTIME_SOURCES}
    ${GENAI_EXT_MODELING_SDK_SOURCES})
