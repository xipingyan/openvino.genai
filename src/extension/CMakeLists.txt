# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# GenAI extension: engine library + extension shared library + tests.
# Rules (see AGENTS.md): sources are listed explicitly (G12); the extension never links openvino_genai (G4).

include(cmake/dependencies.cmake)

set(GENAI_EXT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")
set(GENAI_EXT_ENGINE_SOURCES
    src/engine/core/bounded_thread_pool.cpp
    src/engine/core/dynamic_weights.cpp
    src/engine/core/engine_core.cpp
    src/engine/core/logger.cpp
    src/engine/core/module_print_config.cpp
    src/engine/core/pipeline_impl.cpp
    src/engine/core/pipeline_runtime_context.cpp
    src/engine/environment/pipeline_environment.cpp
    src/engine/schema/execution_mode.cpp
    src/engine/schema/module_data_type.cpp
    src/engine/utils/compile_cache_resolver.cpp
    src/engine/utils/env_utils.cpp
    src/engine/utils/model_path_resolver.cpp
    src/engine/utils/numpy_utils.cpp
    src/engine/utils/port_type_check.cpp
    src/engine/utils/profiler.cpp
    src/engine/utils/safetensors_reader.cpp
    src/engine/utils/tensor_dump.cpp
    src/engine/utils/tensor_utils.cpp
    src/engine/utils/type_conversion.cpp
    src/engine/utils/json_cfg_auto_padding.cpp
    src/engine/utils/json_config_utils.cpp
    src/modules/common/io/md_io.cpp
    src/modules/common/loop/loop_module.cpp
    src/modules/common/register_common_modules.cpp)

add_library(openvino_genai_extension_engine STATIC ${GENAI_EXT_ENGINE_SOURCES})
target_include_directories(openvino_genai_extension_engine PUBLIC
    "${GENAI_EXT_ROOT}/src"
    "${GENAI_EXT_ROOT}/src/engine/include"
    "${OpenVINOGenAI_SOURCE_DIR}/src/cpp/include")
# The engine is JSON native: yaml-cpp is never linked here, it belongs to the optional legacy front-end only.
target_link_libraries(openvino_genai_extension_engine PUBLIC openvino::runtime openvino::threading
                      nlohmann_json::nlohmann_json openvino_genai_extension_sdk)
set_target_properties(openvino_genai_extension_engine PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

include(cmake/converter.cmake)
include(cmake/families.cmake)
include(cmake/flashvsr_runtime.cmake)

# The extension always links the OpenVINO runtime extension: its ve1 ops and the runtime extension showing up in
# DT_NEEDED are what makes the host register the same library instance with its ov::Core, independently of whether the
# optional model converter is built. Installed next to OpenVINOConfig.cmake (same runtime/cmake directory).
find_package(OpenVINORuntimeExtension REQUIRED HINTS "${OpenVINO_DIR}")

# Capability layer: module types whose model dependent part families plug in (see AGENTS.md).
set(GENAI_EXT_CAPABILITY_SOURCES
    src/capabilities/capability.cpp
    src/capabilities/capability_module.cpp
    src/capabilities/capability_registry.cpp
    src/capabilities/module_registrar.cpp
    src/capabilities/register_capabilities.cpp
    src/capabilities/generation/denoiser_loop/denoiser_loop.cpp
    src/capabilities/generation/vae_decoder/vae_decoder.cpp
    src/capabilities/preprocess/video_preprocess/video_preprocess.cpp)

add_library(openvino_genai_extension_capabilities STATIC ${GENAI_EXT_CAPABILITY_SOURCES})
target_link_libraries(openvino_genai_extension_capabilities PUBLIC openvino_genai_extension_engine)
set_target_properties(openvino_genai_extension_capabilities PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

# Optional isolated legacy YAML front-end: the only place yaml-cpp is compiled and linked into.
set(GENAI_EXT_ENTRY_LEGACY_YAML_SOURCES)
if(GENAI_EXT_WITH_LEGACY_YAML)
    list(APPEND GENAI_EXT_ENTRY_LEGACY_YAML_SOURCES src/entry/legacy_yaml_loader.cpp)
endif()

add_library(openvino_genai_extension SHARED
    src/entry/extension_entry.cpp
    src/entry/composable_provider.cpp
    src/entry/model_exporter.cpp
    src/entry/pipeline_runner.cpp
    ${GENAI_EXT_ENTRY_LEGACY_YAML_SOURCES}
    ${GENAI_EXT_FAMILY_SOURCES})
target_include_directories(openvino_genai_extension PRIVATE "${GENAI_EXT_ROOT}/src/modeling_sdk")
# ve1 op classes (developer API): always linked and declared in the manifest so the host registers the same library
# instance with its ov::Core, whether or not the converter is built. BUILD_RPATH covers the build tree, INSTALL_RPATH
# the installed layout. On ELF linkers the default --as-needed drops a library that no object refers to: with
# GENAI_EXT_WITH_CONVERTER=OFF nothing references a ve1 symbol any more, so the library would vanish from DT_NEEDED and
# the manifest would announce a library the host cannot see. The --no-as-needed group pins it.
# --push-state/--pop-state restore the linker's previous --as-needed setting, so the libraries linked after this one keep
# the default behaviour; a bare "-Wl,--as-needed" would silently force it on whatever the link line appends later.
# The flags are raw driver options ('-Wl,'), not 'LINKER:' items: target_link_libraries() has no LINKER: prefix (CMake
# would emit '-lLINKER:--no-as-needed'), and order matters -- they must bracket the library on the link line.
if(LINUX)
    target_link_libraries(openvino_genai_extension PRIVATE
        "-Wl,--push-state,--no-as-needed" openvino::runtime::extension "-Wl,--pop-state")
else()
    target_link_libraries(openvino_genai_extension PRIVATE openvino::runtime::extension)
endif()
target_compile_definitions(openvino_genai_extension PRIVATE
    GENAI_EXT_RUNTIME_EXTENSION_SONAME="$<TARGET_SONAME_FILE_NAME:openvino::runtime::extension>")
if(GENAI_EXT_WITH_CONVERTER)
    # The converter graph builders include the developer-only ov_ops/* headers through openvino::core::dev (see
    # cmake/converter.cmake); the runtime half of the library never sees them.
    target_link_libraries(openvino_genai_extension PRIVATE openvino::core::dev)
endif()
# GENAI_EXT_FAMILY_TARGET_LIBS: what the enabled families' sources need beyond the engine (see cmake/families.cmake).
target_link_libraries(openvino_genai_extension PRIVATE openvino_genai_extension_capabilities
                      openvino_genai_extension_engine ${GENAI_EXT_FAMILY_TARGET_LIBS})
if(GENAI_EXT_WITH_LEGACY_YAML)
    target_compile_definitions(openvino_genai_extension PRIVATE GENAI_EXT_WITH_LEGACY_YAML)
    target_link_libraries(openvino_genai_extension PRIVATE yaml-cpp)
    # '--exclude-libs,ALL' (below) keeps yaml-cpp's symbols local: only the front-end uses them.
endif()
set_target_properties(openvino_genai_extension PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/openvino_genai/"
    INSTALL_RPATH "$ORIGIN")
if(LINUX)
    target_link_options(openvino_genai_extension PRIVATE
        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/version_script.map" "LINKER:--exclude-libs,ALL" "LINKER:--no-undefined")
endif()

# Own install components (not part of core_genai / the wheel): the library and its samples.
install(TARGETS openvino_genai_extension
        LIBRARY DESTINATION ${LIBRARY_DESTINATION} COMPONENT genai_extension EXCLUDE_FROM_ALL
        RUNTIME DESTINATION ${RUNTIME_DESTINATION} COMPONENT genai_extension EXCLUDE_FROM_ALL)
install(DIRECTORY samples/ DESTINATION samples/extension COMPONENT genai_extension_samples EXCLUDE_FROM_ALL
        PATTERN "__pycache__" EXCLUDE)

# Only when tests are enabled: ENABLE_GENAI_EXTENSION=ON with ENABLE_TESTS=OFF must configure (and install) cleanly.
if(ENABLE_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
