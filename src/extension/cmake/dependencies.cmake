# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

include(FetchContent)
include(GNUInstallDirs)

# Legacy .yaml pipeline configs are supported by an isolated front-end (src/entry/legacy_yaml_loader.*) only. The core
# DAG engine is JSON native: with this OFF, yaml-cpp is neither fetched nor linked and the build carries no YAML symbols.
option(GENAI_EXT_WITH_LEGACY_YAML "Support legacy .yaml pipeline configs via isolated front-end" ON)

if(GENAI_EXT_WITH_LEGACY_YAML AND NOT TARGET yaml-cpp)
    # yaml-cpp 0.8.0 declares cmake_minimum_required(3.4) which CMake >= 4 rejects: populate, patch, then add.
    FetchContent_Declare(yaml-cpp
        URL https://github.com/jbeder/yaml-cpp/archive/refs/tags/0.8.0.tar.gz
        URL_HASH SHA256=fbe74bbdcee21d656715688706da3c8becfd946d92cd44705cc6098bb23b3a16)
    FetchContent_GetProperties(yaml-cpp)
    if(NOT yaml-cpp_POPULATED)
        FetchContent_Populate(yaml-cpp)
        file(READ "${yaml-cpp_SOURCE_DIR}/CMakeLists.txt" yaml_cmake_content)
        string(REGEX REPLACE "cmake_minimum_required\\(VERSION 3\\.4\\)" "cmake_minimum_required(VERSION 3.5)"
               yaml_cmake_content "${yaml_cmake_content}")
        file(WRITE "${yaml-cpp_SOURCE_DIR}/CMakeLists.txt" "${yaml_cmake_content}")
        set(YAML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
        set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
        set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
        set(YAML_CPP_INSTALL OFF CACHE BOOL "" FORCE)
        add_subdirectory(${yaml-cpp_SOURCE_DIR} ${yaml-cpp_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
    set_target_properties(yaml-cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
