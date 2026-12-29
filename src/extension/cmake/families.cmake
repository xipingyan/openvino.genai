# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Reads families.yaml (flat list of `- name:` rows with `tasks: [a, b]` and `status:`), includes each family's
# family.cmake and generates register_families.cpp. No YAML library is available at configure time, so the file is
# parsed with line oriented regexes: keep the row format simple.

# The demo family is a test fixture, not part of the shipped extension: it is OFF by default and only the CI job that
# exercises it (and the black-box tests in tests/CMakeLists.txt, registered under the same condition) passes
# -DGENAI_EXT_WITH_DEMO_FAMILY=ON.
option(GENAI_EXT_WITH_DEMO_FAMILY "Build the demo_scale_add test family into the extension" OFF)

file(STRINGS "${GENAI_EXT_ROOT}/families.yaml" _families_lines)
set(_current "")
set(GENAI_EXT_FAMILY_NAMES "")
foreach(_line IN LISTS _families_lines)
    if(_line MATCHES "^- name: *([A-Za-z0-9_]+)")
        set(_current "${CMAKE_MATCH_1}")
        list(APPEND GENAI_EXT_FAMILY_NAMES "${_current}")
        set(_family_${_current}_tasks "")
        set(_family_${_current}_model_types "")
        set(_family_${_current}_converter "none")
        set(_family_${_current}_status "stable")
    elseif(_current AND _line MATCHES "^  tasks: *\\[([^]]*)\\]")
        string(REGEX REPLACE " *, *" ";" _tasks "${CMAKE_MATCH_1}")
        set(_family_${_current}_tasks "${_tasks}")
    elseif(_current AND _line MATCHES "^  model_types: *\\[([^]]*)\\]")
        string(REGEX REPLACE " *, *" ";" _model_types "${CMAKE_MATCH_1}")
        set(_family_${_current}_model_types "${_model_types}")
    elseif(_current AND _line MATCHES "^  converter: *([A-Za-z0-9_]+)")
        set(_family_${_current}_converter "${CMAKE_MATCH_1}")
    elseif(_current AND _line MATCHES "^  status: *([a-z]+)")
        set(_family_${_current}_status "${CMAKE_MATCH_1}")
    endif()
endforeach()

set(FAMILY_DECLARATIONS "")
set(FAMILY_ROWS "")
set(GENAI_EXT_FAMILY_SOURCES "")
# Library targets a family's sources need linked into their consumer (e.g. a shared object library a family also links
# against, so the sources are compiled once). A family's family.cmake appends to this list.
set(GENAI_EXT_FAMILY_TARGET_LIBS "")
set(GENAI_EXT_ENABLED_FAMILIES "")
foreach(_name IN LISTS GENAI_EXT_FAMILY_NAMES)
    if(_family_${_name}_status STREQUAL "demo" AND NOT GENAI_EXT_WITH_DEMO_FAMILY)
        continue()
    endif()
    list(APPEND GENAI_EXT_ENABLED_FAMILIES "${_name}")
    include("${GENAI_EXT_ROOT}/src/families/${_name}/family.cmake")
    string(APPEND FAMILY_DECLARATIONS
        "namespace ov::pipeline { class ModuleRegistrar; }\nnamespace ov::genai::pipeline::ext { void register_${_name}(ov::pipeline::ModuleRegistrar&); }\n")
    set(_task_list "")
    foreach(_task IN LISTS _family_${_name}_tasks)
        string(APPEND _task_list "\"${_task}\", ")
    endforeach()
    # A family with a converter (families.yaml `converter:` other than none) provides export_model_<name>() in
    # families/<name>/convert/ (see the family's family.cmake). Without GENAI_EXT_WITH_CONVERTER no family has a converter
    # and the extension does not declare the ModelExporter capability (G16).
    set(_model_type_list "")
    set(_export_command "nullptr")
    if(GENAI_EXT_WITH_CONVERTER AND NOT _family_${_name}_converter STREQUAL "none")
        foreach(_model_type IN LISTS _family_${_name}_model_types)
            string(APPEND _model_type_list "\"${_model_type}\", ")
        endforeach()
        set(_export_command "&export_model_${_name}")
        string(APPEND FAMILY_DECLARATIONS
            "namespace ov::genai::pipeline::ext { ov::AnyMap export_model_${_name}(ov::Core&, const ov::AnyMap&); }\n")
    endif()
    string(APPEND FAMILY_ROWS "        {\"${_name}\", {${_task_list}}, &register_${_name}, {${_model_type_list}}, ${_export_command}},\n")
endforeach()

configure_file("${GENAI_EXT_ROOT}/src/families/register_families.cpp.in"
               "${CMAKE_CURRENT_BINARY_DIR}/generated/register_families.cpp" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GENAI_EXT_ROOT}/families.yaml")
list(APPEND GENAI_EXT_FAMILY_SOURCES "${CMAKE_CURRENT_BINARY_DIR}/generated/register_families.cpp")
