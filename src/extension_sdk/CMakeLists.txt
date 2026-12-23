# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Extension SDK: SPI headers shared by the GenAI host (libopenvino_genai) and GenAI extension libraries.
# Header only. It is a separate install component (genai_extension_sdk): it is neither part of core_genai_dev nor of the
# Python wheel (G17).

add_library(openvino_genai_extension_sdk INTERFACE)
target_include_directories(openvino_genai_extension_sdk INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    # genai public headers used by the SDK (dev/generic_streamer.hpp, streamer_base.hpp) and the generated version.hpp
    "$<BUILD_INTERFACE:${OpenVINOGenAI_SOURCE_DIR}/src/cpp/include>"
    "$<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/src/cpp>")
target_link_libraries(openvino_genai_extension_sdk INTERFACE openvino::runtime)
target_compile_features(openvino_genai_extension_sdk INTERFACE cxx_std_17)

install(DIRECTORY include/ DESTINATION runtime/include COMPONENT genai_extension_sdk EXCLUDE_FROM_ALL)
