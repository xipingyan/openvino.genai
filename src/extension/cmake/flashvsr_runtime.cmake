# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Temporary static library holding the FlashVSR runtime until the family modules are ported and the
# sources are linked into openvino_genai_extension through families/flashvsr/family.cmake.

include("${GENAI_EXT_ROOT}/src/modeling_sdk/sources.cmake")
set(_flashvsr_family_sources_saved ${GENAI_EXT_FAMILY_SOURCES})
include("${GENAI_EXT_ROOT}/src/families/flashvsr/family.cmake")
set(GENAI_EXT_FAMILY_SOURCES ${_flashvsr_family_sources_saved})

add_library(openvino_genai_flashvsr_runtime STATIC
    ${GENAI_EXT_FLASHVSR_RUNTIME_SOURCES}
    ${GENAI_EXT_MODELING_SDK_SOURCES})
target_include_directories(openvino_genai_flashvsr_runtime PUBLIC
    "${GENAI_EXT_ROOT}/src"
    "${GENAI_EXT_ROOT}/src/modeling_sdk")
target_link_libraries(openvino_genai_flashvsr_runtime PUBLIC
    openvino::runtime nlohmann_json::nlohmann_json openvino_genai_extension_engine)
set_target_properties(openvino_genai_flashvsr_runtime PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
