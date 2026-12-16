# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Host layer tests: GenAI extension fixtures (mock extensions) + gtest executables.
# Only the SPI header and OpenVINO are used by the fixtures; they never link openvino_genai.

include(FetchContent)

if(NOT TARGET gtest)
    set(INSTALL_GTEST OFF CACHE BOOL "")
    set(BUILD_SHARED_LIBS_SAVED ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_Declare(
        googletest
        URL       https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
        URL_HASH SHA256=edd885a1ab32b6999515a880f669efadb80b3f880215f315985fa3f6eca7c4d3
    )
    FetchContent_MakeAvailable(googletest)
    set(BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS_SAVED})
endif()

set(MOCK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/mock_extension")
set(MOCK_OUT_DIR "${CMAKE_BINARY_DIR}/genai_ext_fixtures")

# add_mock_extension(<name> [DEFINITIONS <defs>...])
function(add_mock_extension name)
    cmake_parse_arguments(MOCK "" "" "DEFINITIONS" ${ARGN})
    add_library(${name} SHARED "${MOCK_DIR}/mock_extension.cpp")
    target_link_libraries(${name} PRIVATE openvino::runtime)
    # SPI + generic_pipeline.hpp are header-only uses; take only the public include dir of genai.
    target_include_directories(${name} PRIVATE "${OpenVINOGenAI_SOURCE_DIR}/src/cpp/include")
    target_compile_definitions(${name} PRIVATE ${MOCK_DEFINITIONS})
    set_target_properties(${name} PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        LIBRARY_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
        PREFIX "")
endfunction()

add_mock_extension(mock_ok)
add_mock_extension(mock_ok2 DEFINITIONS MOCK_TASK="ext_echo2" MOCK_MARKER="echo2.marker")
add_mock_extension(mock_bad_spi DEFINITIONS MOCK_TASK="ext_bad_spi" MOCK_BAD_SPI)
add_mock_extension(mock_bad_abi DEFINITIONS MOCK_TASK="ext_bad_abi" MOCK_BAD_ABI)
add_mock_extension(mock_dup_task)                       # same task as mock_ok
add_mock_extension(mock_no_entry DEFINITIONS MOCK_NO_GENAI_ENTRY)
add_mock_extension(mock_probe_all DEFINITIONS MOCK_TASK="ext_probe_all" MOCK_PROBE_ALL)
add_mock_extension(mock_dual DEFINITIONS MOCK_TASK="ext_dual" MOCK_MARKER="dual.marker" MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_ov_fail DEFINITIONS MOCK_TASK="ext_ov_fail" MOCK_OV_FAIL)
add_mock_extension(mock_ov_only DEFINITIONS MOCK_NO_GENAI_ENTRY MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_exporter DEFINITIONS MOCK_TASK="ext_exporter" MOCK_MARKER="exporter.marker"
                   MOCK_EXPORT_TYPE="mock_model" MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_exporter_dup DEFINITIONS MOCK_TASK="ext_exporter_dup" MOCK_MARKER="exporter_dup.marker"
                   MOCK_EXPORT_TYPE="mock_model")

function(add_host_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE openvino::genai gtest_main)
    target_compile_definitions(${name} PRIVATE
        MOCK_EXT_DIR="${MOCK_OUT_DIR}"
        $<$<BOOL:${UNIX}>:MOCK_EXT_SUFFIX=".so">)
    add_dependencies(${name} mock_ok mock_ok2 mock_bad_spi mock_bad_abi mock_dup_task mock_no_entry mock_probe_all
                     mock_dual mock_ov_fail mock_ov_only mock_exporter mock_exporter_dup)
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_host_test(ov_genai_host_ext_tests host/host_ext_tests.cpp)
add_host_test(ov_genai_host_ext_conflict_tests host/host_ext_conflict_tests.cpp)

if(ENABLE_PYTHON AND TARGET py_openvino_genai AND Python3_EXECUTABLE)
    add_test(NAME ov_genai_host_ext_python_tests
             COMMAND ${CMAKE_COMMAND} -E env
                     MOCK_EXT_DIR=${MOCK_OUT_DIR}
                     OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                     ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/test_generic_pipeline.py")
endif()

# Black box tests of the real extension library through GenericPipeline (CPU only).
if(TARGET openvino_genai_extension AND GENAI_EXT_WITH_DEMO_FAMILY)
    add_executable(ov_genai_ext_tests families/demo_scale_add/demo_scale_add_tests.cpp)
    target_link_libraries(ov_genai_ext_tests PRIVATE openvino::genai gtest_main)
    target_compile_definitions(ov_genai_ext_tests PRIVATE
        GENAI_EXT_LIBRARY="$<TARGET_FILE:openvino_genai_extension>"
        DEMO_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/demo_scale_add")
    add_dependencies(ov_genai_ext_tests openvino_genai_extension)
    set_target_properties(ov_genai_ext_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
    add_test(NAME ov_genai_ext_tests COMMAND ov_genai_ext_tests)

    if(ENABLE_PYTHON AND TARGET py_openvino_genai AND Python3_EXECUTABLE)
        add_test(NAME ov_genai_ext_python_tests
                 COMMAND ${CMAKE_COMMAND} -E env
                         GENAI_EXT_LIBRARY=$<TARGET_FILE:openvino_genai_extension>
                         DEMO_FIXTURE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/fixtures/demo_scale_add
                         OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                         ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/test_demo_extension.py")
    endif()
endif()

# genai-cli export --extension with the real extension library (CPU only, stub converter). Needs the OpenVINO runtime
# extension library (cmake -DGENAI_EXT_OV_RUNTIME_EXTENSION=<path to libopenvino_runtime_extension.so>).
if(TARGET openvino_genai_extension AND ENABLE_PYTHON AND TARGET py_openvino_genai AND Python3_EXECUTABLE
   AND GENAI_EXT_OV_RUNTIME_EXTENSION)
    add_test(NAME ov_genai_ext_cli_export_python_tests
             COMMAND ${CMAKE_COMMAND} -E env
                     GENAI_EXT_LIBRARY=$<TARGET_FILE:openvino_genai_extension>
                     GENAI_EXT_WITH_CONVERTER=${GENAI_EXT_WITH_CONVERTER}
                     MOCK_EXPORTER=$<TARGET_FILE:mock_exporter>
                     OV_RUNTIME_EXTENSION=${GENAI_EXT_OV_RUNTIME_EXTENSION}
                     OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                     GENAI_PY_SRC=${OpenVINOGenAI_SOURCE_DIR}/src/python
                     ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/test_genai_cli_export.py")
endif()

# Capability layer tests (CPU only, no model data).
add_executable(ov_genai_capability_tests capabilities/capability_registry_tests.cpp)
target_link_libraries(ov_genai_capability_tests PRIVATE openvino_genai_extension_capabilities gtest_main)
set_target_properties(ov_genai_capability_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
add_test(NAME ov_genai_capability_tests COMMAND ov_genai_capability_tests)

# FlashVSR runtime library tests (CPU only, no model data).
if(TARGET openvino_genai_flashvsr_runtime)
    add_executable(ov_genai_flashvsr_runtime_tests
        families/flashvsr/flashvsr_runtime_schedule_test.cpp
        families/flashvsr/modeling_flashvsr_adain.cpp
        families/flashvsr/modeling_flashvsr_adain_u8.cpp
        families/flashvsr/modeling_flashvsr_config.cpp
        families/flashvsr/modeling_flashvsr_dynamic_block_mask_test.cpp
        families/flashvsr/modeling_flashvsr_legal_shape_test.cpp
        families/flashvsr/modeling_flashvsr_time_gather.cpp)
    target_link_libraries(ov_genai_flashvsr_runtime_tests PRIVATE openvino_genai_flashvsr_runtime gtest_main)
    set_target_properties(ov_genai_flashvsr_runtime_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
    add_test(NAME ov_genai_flashvsr_runtime_tests COMMAND ov_genai_flashvsr_runtime_tests)
endif()

# The restricted torch pickle reader of the model converter (G16: a malicious checkpoint must not run anything).
if(GENAI_EXT_WITH_CONVERTER)
    add_executable(ov_genai_torch_pickle_loader_tests
        families/flashvsr/torch_pickle_loader_tests.cpp
        "${GENAI_EXT_ROOT}/src/modeling_sdk/safetensors_utils/torch_pickle_loader.cpp")
    target_include_directories(ov_genai_torch_pickle_loader_tests PRIVATE "${GENAI_EXT_ROOT}/src/modeling_sdk")
    target_link_libraries(ov_genai_torch_pickle_loader_tests PRIVATE openvino::runtime gtest_main)
    set_target_properties(ov_genai_torch_pickle_loader_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
    add_test(NAME ov_genai_torch_pickle_loader_tests COMMAND ov_genai_torch_pickle_loader_tests)
endif()
