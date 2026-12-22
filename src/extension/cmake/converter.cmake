# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# The model converter (genai-cli export) builds OpenVINO graphs with the internal ops ov_ops/rms.hpp and
# ov_ops/rotary_positional_embeddings.hpp. Both are exported by the installed OpenVINO developer package
# (target openvino::core::dev, see openvino/src/core/CMakeLists.txt), so the converter is built against an installed
# OpenVINO: no source tree is needed. The symbols the graphs are made of are exported by libopenvino itself.
option(GENAI_EXT_WITH_CONVERTER "Build the model converter of the extension (needs the OpenVINODeveloperPackage)" ON)

if(GENAI_EXT_WITH_CONVERTER)
    # OpenVINODeveloperPackage is installed next to OpenVINOConfig.cmake (same runtime/cmake directory). Its config file
    # does not set <Package>_FOUND on success, so TARGET openvino::core::dev is the reliable check.
    find_package(OpenVINODeveloperPackage QUIET HINTS "${OpenVINO_DIR}")
    if(NOT TARGET openvino::core::dev)
        message(FATAL_ERROR
            "GENAI_EXT_WITH_CONVERTER=ON but the OpenVINO developer package was not found: target openvino::core::dev is "
            "missing (looked next to OpenVINO_DIR='${OpenVINO_DIR}'). The model converter builds OpenVINO internal ops "
            "(ov_ops/rms.hpp, ov_ops/rotary_positional_embeddings.hpp), which only the OpenVINODeveloperPackage exports. "
            "Install the OpenVINO development package (the 'developer' archive of the same version, providing "
            "OpenVINODeveloperPackageConfig.cmake) or configure with -DGENAI_EXT_WITH_CONVERTER=OFF.")
    endif()
endif()
