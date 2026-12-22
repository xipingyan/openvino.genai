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

# openvino/core/extension_abi.h (OpenVINO developer header) is used only by the dual-entry mocks. It comes from the
# openvino::core::dev interface target when the OpenVINO build exports it; without it the mocks are built anyway and just
# do not export the OpenVINO entry points (HAVE_OV_EXTENSION_ABI stays undefined, see mock_extension.cpp). The host tests
# themselves never include that header.
if(TARGET openvino::core::dev)
    set(MOCK_OV_DEV_API_TARGET openvino::core::dev)
else()
    set(MOCK_OV_DEV_API_TARGET "")
endif()

# add_mock_extension(<name> [DEFINITIONS <defs>...] [LINK <targets>...])
function(add_mock_extension name)
    cmake_parse_arguments(MOCK "" "" "DEFINITIONS;LINK" ${ARGN})
    add_library(${name} SHARED "${MOCK_DIR}/mock_extension.cpp")
    target_link_libraries(${name} PRIVATE openvino_genai_extension_sdk ${MOCK_LINK})
    target_compile_definitions(${name} PRIVATE ${MOCK_DEFINITIONS})
    if(MOCK_OV_DEV_API_TARGET)
        target_link_libraries(${name} PRIVATE ${MOCK_OV_DEV_API_TARGET})
        target_compile_definitions(${name} PRIVATE HAVE_OV_EXTENSION_ABI=1)
    endif()
    set_target_properties(${name} PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        LIBRARY_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
        RUNTIME_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}/lib"
        PREFIX "")
endfunction()

# A mock "Runtime extension": an OpenVINO extension library (libmock_rt_ext.so) that mock_dep_* link against.
add_library(mock_rt_ext SHARED "${MOCK_DIR}/mock_extension.cpp")
target_link_libraries(mock_rt_ext PRIVATE openvino_genai_extension_sdk)
target_compile_definitions(mock_rt_ext PRIVATE MOCK_NO_GENAI_ENTRY MOCK_OV_CREATE_EXTENSIONS)
if(MOCK_OV_DEV_API_TARGET)
    target_link_libraries(mock_rt_ext PRIVATE ${MOCK_OV_DEV_API_TARGET})
    target_compile_definitions(mock_rt_ext PRIVATE HAVE_OV_EXTENSION_ABI=1)
endif()
set_target_properties(mock_rt_ext PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    OUTPUT_NAME mock_rt_ext
    LIBRARY_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${MOCK_OUT_DIR}/lib")

add_mock_extension(mock_ok)
add_mock_extension(mock_ok2 DEFINITIONS MOCK_TASK="ext_echo2")
# A second loadable extension: the bare library name / dedup tests must not share a task with a library other tests load.
add_mock_extension(mock_ok3 DEFINITIONS MOCK_TASK="ext_echo3")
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
# Needs a symbol nothing provides: RTLD_NOW must reject it at load time. Unix only: Windows LoadLibrary()+GetProcAddress
# cannot express "this import stays unresolved" (the mock itself would simply fail to link), so the target does not
# exist there and the host tests skip the corresponding case on _WIN32.
if(NOT WIN32)
    add_mock_extension(mock_undefined_symbol DEFINITIONS MOCK_TASK="ext_undef" MOCK_UNDEFINED_SYMBOL)
    target_link_options(mock_undefined_symbol PRIVATE "LINKER:--unresolved-symbols=ignore-all")
endif()

set(MOCK_TARGETS mock_ok mock_ok2 mock_ok3 mock_bad_spi mock_bad_abi mock_dup_task mock_no_entry mock_dual mock_ov_fail
                 mock_ov_only mock_exporter mock_exporter_dup mock_rt_ext mock_dep_ok mock_dep_missing
                 mock_undefined_symbol mock_exporter_only mock_no_capability mock_ov_query_only)

function(add_host_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE openvino::genai gtest_main)
    if(WIN32)
        # Mock libraries are <name>.dll on Windows and <name>.so elsewhere; the tests append the suffix themselves.
        target_compile_definitions(${name} PRIVATE MOCK_EXT_SUFFIX=".dll")
        # Test executables only dlopen / LoadLibrary the fixtures at run time.
        target_compile_definitions(${name} PRIVATE NOMINMAX)
    else()
        target_compile_definitions(${name} PRIVATE MOCK_EXT_SUFFIX=".so")
    endif()
    target_compile_definitions(${name} PRIVATE MOCK_EXT_DIR="${MOCK_OUT_DIR}")
    add_dependencies(${name} ${MOCK_TARGETS})
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests"
        # The fixtures (and their dependencies) are found next to or beside the test executables.
        BUILD_RPATH "$ORIGIN/../genai_ext_fixtures;$ORIGIN/../genai_ext_fixtures/bin")
    add_test(NAME ${name} COMMAND ${name})
endfunction()

enable_testing()
add_host_test(ov_genai_host_ext_tests host/host_ext_tests.cpp)
# GA-4: the loader search path (LD_LIBRARY_PATH, read by the dynamic loader at process startup) must name the fixtures
# in a test process of its own, before anything is loaded: the bare-name load of a mock that is not in the current
# directory then genuinely exercises the loader search (see BareLibraryNameIsResolvedThroughTheSearchPath* in
# host/host_ext_tests.cpp). The other cases never depend on it, so the main test keeps its inherited environment.
if(UNIX AND NOT APPLE AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME ov_genai_host_ext_search_path_tests COMMAND ov_genai_host_ext_tests)
    # The inherited LD_LIBRARY_PATH must survive the prepend: it carries the runtime dependencies the executable itself
    # needs (libtbb.so.12), which a plain ENVIRONMENT would overwrite.
    set_tests_properties(ov_genai_host_ext_search_path_tests PROPERTIES
        ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:${MOCK_OUT_DIR}"
        LABELS "OV_EXT")
endif()

add_host_test(ov_genai_host_ext_conflict_tests host/host_ext_conflict_tests.cpp)

if(ENABLE_PYTHON AND TARGET py_openvino_genai AND Python3_EXECUTABLE)
    add_test(NAME ov_genai_host_ext_python_tests
             COMMAND ${CMAKE_COMMAND} -E env
                     MOCK_EXT_DIR=${MOCK_OUT_DIR}
                     OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                     ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/test_generic_pipeline.py")
    set_tests_properties(ov_genai_host_ext_python_tests PROPERTIES LABELS "OV_EXT")
endif()

# Host layer tests: they run without the extension library (ENABLE_GENAI_EXTENSION=OFF) and gate the extension CI.
set_tests_properties(ov_genai_host_ext_tests ov_genai_host_ext_conflict_tests PROPERTIES LABELS "OV_EXT")

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME ov_genai_ext_purity_check
             COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_purity.py"
                     --extension-sources)
    set_tests_properties(ov_genai_ext_purity_check PROPERTIES LABELS "OV_EXT")
endif()
