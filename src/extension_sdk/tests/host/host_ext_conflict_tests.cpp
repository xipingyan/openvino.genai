// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Runs in its own process: the tests change which Runtime extension libraries are registered.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#ifdef _WIN32
#    include <process.h>  // _getpid: <unistd.h> and getpid() do not exist on Windows
#else
#    include <unistd.h>
#endif

#include "openvino/genai/dev/extension_export.hpp"
#include "openvino/genai/dev/extensions.hpp"
#include "openvino/genai/dev/generic_pipeline.hpp"

namespace {

/// The process id, portable: Windows spells it _getpid() from <process.h>, POSIX getpid() from <unistd.h>. It only
/// makes the temporary directories of the tests unique per process.
long current_process_id() {
#ifdef _WIN32
    return static_cast<long>(::_getpid());
#else
    return static_cast<long>(::getpid());
#endif
}

std::string mock_path(const std::string& name) {
    return std::string(MOCK_EXT_DIR) + "/" + name + MOCK_EXT_SUFFIX;
}

template <typename F>
std::string error_of(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

}  // namespace

TEST(HostExtensionConflict, DuplicateModelTypeIsRejectedAndLeavesNoState) {
    ov::genai::dev::add_extension(mock_path("mock_exporter"));
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_exporter_dup"));
    });
    EXPECT_NE(msg.find("model type 'mock_model'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("already declared"), std::string::npos) << msg;
    // The first extension still serves the model type; the rejected one left nothing behind.
    const auto report = ov::genai::dev::export_model_with_extensions("mock_model", "/m", "/o", {}, /*dry_run=*/true);
    ASSERT_TRUE(report.has_value());
    for (const auto& path : report->at("ov_extensions").as<std::vector<std::string>>()) {
        EXPECT_EQ(path.find("mock_exporter_dup"), std::string::npos) << path;
    }
}

TEST(HostExtensionConflict, MissingDependencyIsRejectedAndLeavesNoState) {
    const auto msg = error_of([] {
        ov::genai::dev::add_extension(mock_path("mock_dep_missing"));
    });
    EXPECT_NE(msg.find("depends on 'libmock_not_loaded.so'"), std::string::npos) << msg;
    const auto dir = std::filesystem::temp_directory_path() / ("genai_ext_dep_missing_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    const auto msg2 = error_of([&] {
        ov::genai::dev::GenericPipeline("ext_dep_missing", dir, "CPU");
    });
    EXPECT_NE(msg2.find("no registered extension declares task 'ext_dep_missing'"), std::string::npos) << msg2;
    std::filesystem::remove_all(dir);
}

TEST(HostExtensionConflict, DependencyIsRegisteredOnceAndExplicitLoadIsIdempotent) {
    // mock_dep_ok links libmock_rt_ext.so (DT_NEEDED) and declares it: the host registers that instance itself.
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dep_ok")));
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("libmock_rt_ext")));  // same file: no second registration
    EXPECT_NO_THROW(ov::genai::dev::add_extension(mock_path("mock_dep_ok")));
    const auto dir = std::filesystem::temp_directory_path() / ("genai_ext_dep_ok_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(dir);
    EXPECT_EQ(ov::genai::dev::GenericPipeline("ext_dep_ok", dir, "CPU").task_type(), "ext_dep_ok");
    std::filesystem::remove_all(dir);
}

TEST(HostExtensionConflict, SecondCopyOfARegisteredRuntimeExtensionIsRejected) {
    ov::genai::dev::add_extension(mock_path("mock_dep_ok"));
    const auto copy_dir = std::filesystem::temp_directory_path() / ("genai_ext_copy_" + std::to_string(current_process_id()));
    std::filesystem::create_directories(copy_dir);
    const auto copy = copy_dir / "libmock_rt_ext.so";
    std::filesystem::copy_file(mock_path("libmock_rt_ext"), copy, std::filesystem::copy_options::overwrite_existing);
    const auto msg = error_of([&] {
        ov::genai::dev::add_extension(copy);
    });
    EXPECT_NE(msg.find("second copy"), std::string::npos) << msg;
    std::filesystem::remove_all(copy_dir);
}
