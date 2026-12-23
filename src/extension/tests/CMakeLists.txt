# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Tests of the real extension library and its engine. Host layer tests and the mock extensions live in
# src/extension_sdk/tests (they are the SDK's own consistency tests).

enable_testing()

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

# genai-cli export --extension with the real extension library (CPU only, stub converter). The GenAI extension registers
# the OpenVINO runtime extension it links against itself.
if(TARGET openvino_genai_extension AND ENABLE_PYTHON AND TARGET py_openvino_genai AND Python3_EXECUTABLE)
    add_test(NAME ov_genai_ext_cli_export_python_tests
             COMMAND ${CMAKE_COMMAND} -E env
                     GENAI_EXT_LIBRARY=$<TARGET_FILE:openvino_genai_extension>
                     GENAI_EXT_WITH_CONVERTER=${GENAI_EXT_WITH_CONVERTER}
                     MOCK_EXPORTER=$<TARGET_FILE:mock_exporter>
                     OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                     GENAI_PY_SRC=${OpenVINOGenAI_SOURCE_DIR}/src/python
                     ${Python3_EXECUTABLE} "${OpenVINOGenAI_SOURCE_DIR}/src/extension_sdk/tests/python/test_genai_cli_export.py")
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
