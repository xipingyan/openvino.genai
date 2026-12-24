// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "extension_host/library_stem.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>

namespace ov {
namespace genai {
namespace detail {

namespace {

char lower_ascii(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

// Case insensitive "text[pos, pos + strlen(suffix)) == suffix" (ASCII only: library names and file extensions).
bool matches_at_ignore_case(const std::string& text, std::size_t pos, const char* suffix) {
    const std::size_t size = std::strlen(suffix);
    if (pos + size > text.size()) {
        return false;
    }
    for (std::size_t i = 0; i < size; ++i) {
        if (lower_ascii(text[pos + i]) != suffix[i]) {
            return false;
        }
    }
    return true;
}

// The component that starts right after `dot` is a version component: non-empty, digits only, up to the next '.'.
bool is_version_component(const std::string& name, std::size_t dot) {
    const std::size_t begin = dot + 1;
    if (begin >= name.size()) {
        return false;
    }
    const std::size_t end = name.find('.', begin);
    return std::all_of(name.begin() + static_cast<std::ptrdiff_t>(begin),
                       name.begin() + static_cast<std::ptrdiff_t>(end == std::string::npos ? name.size() : end),
                       [](char c) {
                           return c >= '0' && c <= '9';
                       });
}

}  // namespace

std::string library_stem(const std::filesystem::path& path) {
    std::string name = path.filename().string();
    // ".dylib" before ".dll": the longest suffix wins, so "lib_x.dylib" is never read as "lib_x.dyl".
    constexpr const char* kSuffixes[] = {".dylib", ".dll", ".so"};
    for (std::size_t pos = name.size(); pos-- > 0;) {
        if (name[pos] != '.') {
            continue;  // every suffix starts with '.'
        }
        for (const char* suffix : kSuffixes) {
            if (!matches_at_ignore_case(name, pos, suffix)) {
                continue;
            }
            std::size_t end = pos + std::strlen(suffix);
            // The version components of a versioned SONAME follow immediately: ".1.2.3".
            while (end < name.size() && name[end] == '.' && is_version_component(name, end)) {
                const std::size_t next = name.find('.', end + 2);
                end = next == std::string::npos ? name.size() : next;
            }
            if (end == name.size()) {
                return name.substr(0, pos);  // the suffix ends the name (with or without version components)
            }
        }
    }
    return name;
}

}  // namespace detail
}  // namespace genai
}  // namespace ov
