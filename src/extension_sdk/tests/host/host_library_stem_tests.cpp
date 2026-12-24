// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// GA-15: `library_stem` is the dedup key of the Runtime extension libraries the host registers (one registration per
// stem, see ExtensionRegistry::add_library). It is a pure function of the file name, so it is tested directly.

#include <gtest/gtest.h>

#include "extension_host/library_stem.hpp"

namespace {

using ov::genai::detail::library_stem;

struct StemCase {
    const char* path;
    const char* expected;
};

TEST(HostLibraryStem, StripsPlainAndVersionedSo) {
    const StemCase cases[] = {
        {"/opt/lib/libopenvino_runtime_extension.so", "libopenvino_runtime_extension"},
        {"/opt/lib/libopenvino_genai_extension.so", "libopenvino_genai_extension"},
        {"libmock_rt_ext.so", "libmock_rt_ext"},
        // Versioned SONAME: the version components are not part of the name; the OpenVINO SONAME is major.minor.patch.
        {"/opt/lib/libopenvino_runtime_extension.so.2700", "libopenvino_runtime_extension"},
        {"/opt/lib/libopenvino_genai.so.2700.1", "libopenvino_genai"},
        {"libopenvino.so.2700", "libopenvino"},
        {"relative/dir/libname.so.1.2.3", "libname"},
    };
    for (const auto& c : cases) {
        EXPECT_EQ(library_stem(c.path), c.expected) << c.path;
    }
}

TEST(HostLibraryStem, KeepsDotsInsideTheName) {
    // A '.so' inside the name is not the extension: only the last component is. The two register as different stems.
    EXPECT_EQ(library_stem("libx.solver.so"), "libx.solver");
    EXPECT_EQ(library_stem("/a/lib.long.so"), "lib.long");
    EXPECT_EQ(library_stem("/a/rms_rope.ops.so.2700"), "rms_rope.ops");
    EXPECT_EQ(library_stem("lib.foo.bar.dylib"), "lib.foo.bar");
    // A non-numeric tail after the name is part of the name, not a version.
    EXPECT_EQ(library_stem("lib.bar.2700.so"), "lib.bar.2700");
    EXPECT_EQ(library_stem("lib-a.so.12a"), "lib-a.so.12a");
    // A versioned name inside the name keeps its version: the "b.c.so.5" family is "b.c".
    EXPECT_EQ(library_stem("a/b.c.so.5"), "b.c");
}

TEST(HostLibraryStem, MatchesWindowsAndMacSuffixesCaseInsensitively) {
    for (const char* name : {"foo.DLL", "foo.dll", "foo.Dll", "foo.dLl", "FOO.DLL"}) {
        EXPECT_EQ(library_stem(name), name == std::string("FOO.DLL") ? "FOO" : "foo") << name;
    }
    EXPECT_EQ(library_stem("C:/libs/openvino_genai_extension.dll"), "openvino_genai_extension");
    EXPECT_EQ(library_stem("C:/libs/mock_ok2.DLL"), "mock_ok2");
    EXPECT_EQ(library_stem("/opt/lib/lib_x.dylib"), "lib_x");
    EXPECT_EQ(library_stem("/opt/lib/lib_x.DYLIB"), "lib_x");
    // ".dylib" is stripped as a whole, never as ".dll" with a leftover "ib".
    EXPECT_EQ(library_stem("lib_x.dylib"), "lib_x");
}

TEST(HostLibraryStem, LeavesNamesWithoutAKnownSuffixUnchanged) {
    EXPECT_EQ(library_stem("openvino_genai_extension"), "openvino_genai_extension");
    EXPECT_EQ(library_stem("/some/dir/README.md"), "README.md");
    EXPECT_EQ(library_stem("weird.so."), "weird.so.");
    // Version components are searched after every known suffix, not only after ".so".
    EXPECT_EQ(library_stem("no_suffix.dll.2700"), "no_suffix");
}

TEST(HostLibraryStem, DistinguishesSameNameDifferentVersion) {
    // Two copies of one library always share the stem whatever their SONAME version: that is what makes the second
    // registration a duplicate.
    EXPECT_EQ(library_stem("libfoo.so.2600"), library_stem("/other/dir/libfoo.so.2700"));
    EXPECT_EQ(library_stem("libfoo.so"), library_stem("libfoo.so.2700"));
    EXPECT_NE(library_stem("libfoo.so"), library_stem("libbar.so"));
}

}  // namespace
