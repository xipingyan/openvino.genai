// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @file abi.hpp
 * @brief SPI version and the compile time `abi_tag` compared by the host and an extension during the handshake.
 */

#pragma once

#include <string>  // defines _GLIBCXX_USE_CXX11_ABI for libstdc++

#include "openvino/genai/version.hpp"

#define OV_GENAI_EXTENSION_SDK_SPI_MAJOR 1u
#define OV_GENAI_EXTENSION_SDK_SPI_MINOR 0u

#define OV_GENAI_SDK_STR_IMPL(x) #x
#define OV_GENAI_SDK_STR(x) OV_GENAI_SDK_STR_IMPL(x)

#if defined(_WIN32)
#    define OV_GENAI_SDK_TAG_OS "windows"
#elif defined(__APPLE__)
#    define OV_GENAI_SDK_TAG_OS "macos"
#else
#    define OV_GENAI_SDK_TAG_OS "linux"
#endif

#if defined(__x86_64__) || defined(_M_X64)
#    define OV_GENAI_SDK_TAG_ARCH "x86_64"
#elif defined(__aarch64__) || defined(_M_ARM64)
#    define OV_GENAI_SDK_TAG_ARCH "arm64"
#else
#    define OV_GENAI_SDK_TAG_ARCH "unknown"
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#    define OV_GENAI_SDK_TAG_COMPILER "msvc-" OV_GENAI_SDK_STR(_MSC_VER)
#elif defined(__clang__)
#    define OV_GENAI_SDK_TAG_COMPILER "clang-" OV_GENAI_SDK_STR(__clang_major__)
#elif defined(__GNUC__)
#    define OV_GENAI_SDK_TAG_COMPILER "gcc-" OV_GENAI_SDK_STR(__GNUC__)
#else
#    define OV_GENAI_SDK_TAG_COMPILER "unknown"
#endif

#if defined(_MSC_VER)
#    ifdef _DLL
#        define OV_GENAI_SDK_TAG_RUNTIME "crt=dynamic"
#    else
#        define OV_GENAI_SDK_TAG_RUNTIME "crt=static"
#    endif
#elif defined(_GLIBCXX_USE_CXX11_ABI)
#    define OV_GENAI_SDK_TAG_RUNTIME "cxx11abi=" OV_GENAI_SDK_STR(_GLIBCXX_USE_CXX11_ABI)
#else
#    define OV_GENAI_SDK_TAG_RUNTIME "cxx11abi=na"
#endif

namespace ov {
namespace genai {
namespace extension_sdk {

/**
 * @brief Build configuration string, e.g. `linux-x86_64;gcc-11;cxx11abi=1;genai=2027.0`. The host and an extension
 * must produce the same string; otherwise the extension is rejected before any C++ object crosses the boundary.
 */
inline const char* abi_tag() noexcept {
    return OV_GENAI_SDK_TAG_OS "-" OV_GENAI_SDK_TAG_ARCH ";" OV_GENAI_SDK_TAG_COMPILER ";" OV_GENAI_SDK_TAG_RUNTIME
           ";genai=" OV_GENAI_SDK_STR(OPENVINO_GENAI_VERSION_MAJOR) "." OV_GENAI_SDK_STR(OPENVINO_GENAI_VERSION_MINOR);
}

}  // namespace extension_sdk
}  // namespace genai
}  // namespace ov
