# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# The model converter (genai-cli export) builds OpenVINO graphs with internal ops (ov_ops/*) and creates the ve1 ops with
# ov::create_op, which are declared only in OpenVINO developer headers. They are found in an OpenVINO source tree; the
# libraries are the ones of the OpenVINO package this project is built against (the symbols are exported by libopenvino).
set(GENAI_EXT_OV_SOURCE_DIR "" CACHE PATH "OpenVINO source tree providing the developer headers of the model converter")
option(GENAI_EXT_WITH_CONVERTER "Build the model converter of the extension (needs GENAI_EXT_OV_SOURCE_DIR)" ON)

set(GENAI_EXT_CONVERTER_INCLUDE_DIRS "")
if(GENAI_EXT_WITH_CONVERTER)
    if(NOT EXISTS "${GENAI_EXT_OV_SOURCE_DIR}/src/inference/dev_api/openvino/runtime/extension/op_factory.hpp")
        message(STATUS "GENAI_EXT_OV_SOURCE_DIR does not point to an OpenVINO source tree: the model converter is not built")
        set(GENAI_EXT_WITH_CONVERTER OFF)
    else()
        set(GENAI_EXT_CONVERTER_INCLUDE_DIRS
            "${GENAI_EXT_OV_SOURCE_DIR}/src/inference/dev_api"
            "${GENAI_EXT_OV_SOURCE_DIR}/src/core/dev_api"
            "${GENAI_EXT_OV_SOURCE_DIR}/src/common/transformations/include")
    endif()
endif()
