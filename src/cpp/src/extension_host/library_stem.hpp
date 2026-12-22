// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <string>

namespace ov {
namespace genai {
namespace detail {

/**
 * @brief Library name without its extension and without the version suffix of a versioned SONAME.
 *
 * It is the dedup key of the Runtime extension libraries the host registers: two files with the same stem are two copies
 * of one library (see ExtensionRegistry::add_library).
 *
 *   "libopenvino_runtime_extension.so.2700" -> "libopenvino_runtime_extension"
 *   "libx.solver.so"                        -> "libx.solver" (a '.so' inside the name is kept)
 *   "foo.DLL" / "foo.dll" / "foo.Dll"       -> "foo" (the extension is matched case insensitively)
 *   "libfoo.so.1.2.3" / "lib_x.dylib"       -> "libfoo" / "lib_x"
 *
 * The extension is the right-most known suffix: a versioned SONAME ends with its version ("...so.2700"), so a plain
 * "ends with the suffix" test never sees the ".so" of a versioned name. The scan runs from the right, and a suffix
 * directly followed by version components (".1", ".2", ".3") is stripped together with them.
 */
std::string library_stem(const std::filesystem::path& path);

}  // namespace detail
}  // namespace genai
}  // namespace ov
