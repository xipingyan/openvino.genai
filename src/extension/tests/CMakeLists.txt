# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Tests of the real extension library and its engine. Host layer tests and the mock extensions live in
# src/extension_sdk/tests (they are the SDK's own consistency tests).
#
# Every test carries the OV_EXT label: the acceptance gate runs them with `ctest -L OV_EXT` (G-RT-1 / G-GA-1).

enable_testing()

# Black box tests of the real extension library through GenericPipeline (CPU only). They drive the demo_scale_add family,
# which is OFF by default (GA-16): the tests are registered only when GENAI_EXT_WITH_DEMO_FAMILY=ON actually built that
# family into the library, otherwise the fixtures reference a model_type the library does not know.
if(TARGET openvino_genai_extension AND GENAI_EXT_WITH_DEMO_FAMILY)
    list(FIND GENAI_EXT_ENABLED_FAMILIES "demo_scale_add" _demo_family_index)
    if(_demo_family_index EQUAL -1)
        message(FATAL_ERROR
            "GENAI_EXT_WITH_DEMO_FAMILY=ON but families.yaml does not enable the demo_scale_add family: "
            "ov_genai_ext_tests would fail at run time.")
    endif()
    add_executable(ov_genai_ext_tests families/demo_scale_add/demo_scale_add_tests.cpp)
    # openvino_genai_extension_sdk: the handshake tests call the exported entry point with an exact host / manifest.
    target_link_libraries(ov_genai_ext_tests PRIVATE openvino::genai openvino_genai_extension_sdk gtest_main)
    target_compile_definitions(ov_genai_ext_tests PRIVATE
        GENAI_EXT_LIBRARY="$<TARGET_FILE:openvino_genai_extension>"
        GENAI_EXT_WITH_LEGACY_YAML_VALUE="$<IF:$<BOOL:${GENAI_EXT_WITH_LEGACY_YAML}>,ON,OFF>"
        DEMO_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/demo_scale_add")
    add_dependencies(ov_genai_ext_tests openvino_genai_extension)
    set_target_properties(ov_genai_ext_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
    add_test(NAME ov_genai_ext_tests COMMAND ov_genai_ext_tests)
    set_tests_properties(ov_genai_ext_tests PROPERTIES LABELS "OV_EXT")

    if(ENABLE_PYTHON AND TARGET py_openvino_genai AND Python3_EXECUTABLE)
        add_test(NAME ov_genai_ext_python_tests
                 COMMAND ${CMAKE_COMMAND} -E env
                         GENAI_EXT_LIBRARY=$<TARGET_FILE:openvino_genai_extension>
                         DEMO_FIXTURE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/fixtures/demo_scale_add
                         OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                         ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/python/test_demo_extension.py")
        set_tests_properties(ov_genai_ext_python_tests PROPERTIES LABELS "OV_EXT")
    endif()
endif()

# genai-cli export --extension: the bridge itself is gated by the SDK tests (ov_genai_ext_cli_export_mock_python_tests,
# against mock_exporter). This registration adds the reference extension on top, which selects the FlashVSR policy cases
# of the same suite; GENAI_EXT_WITH_CONVERTER tells them whether the model converter was built in. The SDK fixtures the
# suite loads always live in genai_ext_fixtures (MOCK_OUT_DIR is local to src/extension_sdk/tests).
if(TARGET openvino_genai_extension AND ENABLE_PYTHON AND TARGET py_openvino_genai AND Python3_EXECUTABLE)
    add_test(NAME ov_genai_ext_cli_export_python_tests
             COMMAND ${CMAKE_COMMAND} -E env
                     GENAI_EXT_LIBRARY=$<TARGET_FILE:openvino_genai_extension>
                     GENAI_EXT_WITH_CONVERTER=${GENAI_EXT_WITH_CONVERTER}
                     MOCK_EXT_DIR=${CMAKE_BINARY_DIR}/genai_ext_fixtures
                     MOCK_EXPORTER=$<TARGET_FILE:mock_exporter>
                     OV_GENAI_PY_DIR=$<TARGET_FILE_DIR:py_openvino_genai>
                     GENAI_PY_SRC=${OpenVINOGenAI_SOURCE_DIR}/src/python
                     ${Python3_EXECUTABLE} "${OpenVINOGenAI_SOURCE_DIR}/src/extension_sdk/tests/python/test_genai_cli_export.py")
    set_tests_properties(ov_genai_ext_cli_export_python_tests PROPERTIES LABELS "OV_EXT")
endif()

# Capability layer tests (CPU only, no model data).
add_executable(ov_genai_capability_tests capabilities/capability_registry_tests.cpp)
target_link_libraries(ov_genai_capability_tests PRIVATE openvino_genai_extension_capabilities gtest_main)
set_target_properties(ov_genai_capability_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
add_test(NAME ov_genai_capability_tests COMMAND ov_genai_capability_tests)
set_tests_properties(ov_genai_capability_tests PROPERTIES LABELS "OV_EXT")

# JSON native core config utilities + the isolated legacy YAML front-end (GA-3). The legacy half is compiled only when
# GENAI_EXT_WITH_LEGACY_YAML=ON; the same binary then proves a pure JSON build stays clean (G-GA-1) and that the AST
# matches tools/yaml_to_json.py (G-GA-2).
add_executable(ov_genai_config_tests entry/legacy_yaml_loader_tests.cpp)
target_link_libraries(ov_genai_config_tests PRIVATE openvino_genai_extension_engine gtest_main)
set_target_properties(ov_genai_config_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
if(GENAI_EXT_WITH_LEGACY_YAML)
    # The legacy front-end is part of the extension library target; compile the loader into the test too so the test
    # binary has no dependency on the .so and can still resolve its symbols.
    target_sources(ov_genai_config_tests PRIVATE "${GENAI_EXT_ROOT}/src/entry/legacy_yaml_loader.cpp")
    target_link_libraries(ov_genai_config_tests PRIVATE yaml-cpp)
    target_compile_definitions(ov_genai_config_tests PRIVATE
        GENAI_EXT_WITH_LEGACY_YAML
        LEGACY_YAML_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
endif()
find_package(Python3 QUIET COMPONENTS Interpreter)
target_compile_definitions(ov_genai_config_tests PRIVATE
    PYTHON3_EXECUTABLE="${Python3_EXECUTABLE}"
    YAML_TO_JSON_ORACLE="${CMAKE_CURRENT_SOURCE_DIR}/python/yaml_to_json_oracle.py")
add_test(NAME ov_genai_config_tests COMMAND ov_genai_config_tests)
set_tests_properties(ov_genai_config_tests PROPERTIES LABELS "OV_EXT")

# Path security of the shared model path resolver (GA-8): model assets stay inside the model directory, absolute and ".."
# escaping values fail fast, media paths keep the legacy ladder. No model data, no device.
add_executable(ov_genai_model_path_security_tests entry/model_path_security_tests.cpp)
target_link_libraries(ov_genai_model_path_security_tests PRIVATE openvino_genai_extension_engine gtest_main)
set_target_properties(ov_genai_model_path_security_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
add_test(NAME ov_genai_model_path_security_tests COMMAND ov_genai_model_path_security_tests)
set_tests_properties(ov_genai_model_path_security_tests PROPERTIES LABELS "OV_EXT")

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
    # The modeling SDK itself is compiled into openvino_genai_extension_engine (this target links it transitively); the
    # tests only need the SDK's public headers on the include path.
    target_include_directories(ov_genai_flashvsr_runtime_tests PRIVATE "${GENAI_EXT_ROOT}/src/modeling_sdk")
    set_target_properties(ov_genai_flashvsr_runtime_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
add_test(NAME ov_genai_flashvsr_runtime_tests COMMAND ov_genai_flashvsr_runtime_tests)
set_tests_properties(ov_genai_flashvsr_runtime_tests PROPERTIES LABELS "OV_EXT")
endif()

# The vendored safetensors reader must reject a forged header instead of overflowing the `ov::Tensor` it feeds
# (a rank-8 shape used to bypass every data-offsets check). Needs the OpenVINO runtime only, like the torch pickle
# reader below, so it does not depend on GENAI_EXT_WITH_CONVERTER.
add_executable(ov_genai_safetensors_loader_tests
    families/flashvsr/safetensors_loader_tests.cpp
    "${GENAI_EXT_ROOT}/src/modeling_sdk/safetensors_utils/safetensors_loader.cpp")
target_include_directories(ov_genai_safetensors_loader_tests PRIVATE "${GENAI_EXT_ROOT}/src/modeling_sdk")
target_link_libraries(ov_genai_safetensors_loader_tests PRIVATE openvino::runtime gtest_main)
set_target_properties(ov_genai_safetensors_loader_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/genai_ext_tests")
add_test(NAME ov_genai_safetensors_loader_tests COMMAND ov_genai_safetensors_loader_tests)
set_tests_properties(ov_genai_safetensors_loader_tests PROPERTIES LABELS "OV_EXT")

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
    set_tests_properties(ov_genai_torch_pickle_loader_tests PROPERTIES LABELS "OV_EXT")
endif()
