# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Host layer tests: GenAI extension fixtures (mock extensions) + gtest executables.
# The fixtures only use the SDK headers and OpenVINO; they never link openvino_genai.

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
# extension_abi.h (OpenVINO developer API) is only used by the dual-entry mocks.
set(MOCK_OV_DEV_API "${GENAI_EXT_OV_SOURCE_DIR}/src/core/dev_api")

# add_mock_extension(<name> [DEFINITIONS <defs>...] [LINK <targets>...])
function(add_mock_extension name)
    cmake_parse_arguments(MOCK "" "" "DEFINITIONS;LINK" ${ARGN})
    add_library(${name} SHARED "${MOCK_DIR}/mock_extension.cpp")
    target_link_libraries(${name} PRIVATE openvino_genai_extension_sdk ${MOCK_LINK})
    target_include_directories(${name} PRIVATE "${MOCK_OV_DEV_API}")
    target_compile_definitions(${name} PRIVATE ${MOCK_DEFINITIONS})
    set_target_properties(${name} PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        LIBRARY_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
        PREFIX "")
endfunction()

# A mock "Runtime extension": an OpenVINO extension library (libmock_rt_ext.so) that mock_dep_* link against.
add_library(mock_rt_ext SHARED "${MOCK_DIR}/mock_extension.cpp")
target_link_libraries(mock_rt_ext PRIVATE openvino_genai_extension_sdk)
target_include_directories(mock_rt_ext PRIVATE "${MOCK_OV_DEV_API}")
target_compile_definitions(mock_rt_ext PRIVATE MOCK_NO_GENAI_ENTRY MOCK_OV_CREATE_EXTENSIONS)
set_target_properties(mock_rt_ext PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    OUTPUT_NAME mock_rt_ext
    LIBRARY_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}")

add_mock_extension(mock_ok)
add_mock_extension(mock_ok2 DEFINITIONS MOCK_TASK="ext_echo2")
add_mock_extension(mock_bad_spi DEFINITIONS MOCK_TASK="ext_bad_spi" MOCK_BAD_SPI)
add_mock_extension(mock_bad_abi DEFINITIONS MOCK_TASK="ext_bad_abi" MOCK_BAD_ABI)
add_mock_extension(mock_dup_task)                       # same task as mock_ok
add_mock_extension(mock_no_entry DEFINITIONS MOCK_NO_GENAI_ENTRY)
add_mock_extension(mock_dual DEFINITIONS MOCK_TASK="ext_dual" MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_ov_fail DEFINITIONS MOCK_TASK="ext_ov_fail" MOCK_OV_FAIL)
add_mock_extension(mock_ov_only DEFINITIONS MOCK_NO_GENAI_ENTRY MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_exporter DEFINITIONS MOCK_TASK="ext_exporter" MOCK_EXPORT_TYPE="mock_model"
                   MOCK_OV_CREATE_EXTENSIONS)
add_mock_extension(mock_exporter_dup DEFINITIONS MOCK_TASK="ext_exporter_dup" MOCK_EXPORT_TYPE="mock_model")
# ModelExporter only (no GenericPipelineProvider) / no capability at all / OpenVINO query entry only.
add_mock_extension(mock_exporter_only DEFINITIONS MOCK_NO_PROVIDER MOCK_EXPORT_TYPE="mock_model_only")
add_mock_extension(mock_no_capability DEFINITIONS MOCK_NO_PROVIDER)
add_mock_extension(mock_ov_query_only DEFINITIONS MOCK_NO_GENAI_ENTRY MOCK_OV_QUERY_ONLY)
# Declares libmock_rt_ext.so in the manifest and links it (DT_NEEDED).
add_mock_extension(mock_dep_ok DEFINITIONS MOCK_TASK="ext_dep_ok" MOCK_DEP_SONAME="libmock_rt_ext.so"
                   MOCK_DEP_LINKED LINK mock_rt_ext)
# Declares a library that is not loaded.
add_mock_extension(mock_dep_missing DEFINITIONS MOCK_TASK="ext_dep_missing" MOCK_DEP_SONAME="libmock_not_loaded.so")
# Needs a symbol nothing provides: RTLD_NOW must reject it at load time.
add_mock_extension(mock_undefined_symbol DEFINITIONS MOCK_TASK="ext_undef" MOCK_UNDEFINED_SYMBOL)
target_link_options(mock_undefined_symbol PRIVATE "LINKER:--unresolved-symbols=ignore-all")

set(MOCK_TARGETS mock_ok mock_ok2 mock_bad_spi mock_bad_abi mock_dup_task mock_no_entry mock_dual mock_ov_fail
                 mock_ov_only mock_exporter mock_exporter_dup mock_rt_ext mock_dep_ok mock_dep_missing
                 mock_undefined_symbol mock_exporter_only mock_no_capability mock_ov_query_only)

function(add_host_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE openvino::genai gtest_main)
    target_compile_definitions(${name} PRIVATE
        MOCK_EXT_DIR="${MOCK_OUT_DIR}"
        $<$<BOOL:${UNIX}>:MOCK_EXT_SUFFIX=".so">)
    add_dependencies(${name} ${MOCK_TARGETS})
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
    add_test(NAME ${name} COMMAND ${name})
endfunction()

enable_testing()
add_host_test(ov_genai_host_ext_tests host/host_ext_tests.cpp)
add_host_test(ov_genai_host_ext_conflict_tests host/host_ext_conflict_tests.cpp)

if(ENABLE_PYTHON AND TARGET py_openvino_genai AND Python3_EXECUTABLE)
    add_test(NAME ov_genai_host_ext_python_tests
             COMMAND ${CMAKE_COMMAND} -E env
                     MOCK_EXT_DIR=${MOCK_OUT_DIR}
                     OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                     ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/test_generic_pipeline.py")
endif()
