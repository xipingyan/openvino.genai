// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Runs in its own process: loading mock_probe_all changes routing for every directory.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "openvino/genai/extensions.hpp"
#include "openvino/genai/generic_pipeline.hpp"

namespace {

std::string mock_path(const std::string& name) {
    return std::string(MOCK_EXT_DIR) + "/" + name + MOCK_EXT_SUFFIX;
}

}  // namespace

TEST(HostExtensionConflict, AmbiguousRouteFailsAndExplicitTaskDisambiguates) {
    ov::genai::add_extension(mock_path("mock_ok"));
    ov::genai::add_extension(mock_path("mock_probe_all"));

    auto dir = std::filesystem::temp_directory_path() / ("genai_ext_conflict_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "echo.marker") << "x";

    std::string msg;
    try {
        ov::genai::GenericPipeline pipe(dir, "CPU");
    } catch (const std::exception& e) {
        msg = e.what();
    }
    EXPECT_NE(msg.find("ambiguous"), std::string::npos) << msg;
    EXPECT_NE(msg.find("ext_echo"), std::string::npos) << msg;
    EXPECT_NE(msg.find("ext_probe_all"), std::string::npos) << msg;

    EXPECT_EQ(ov::genai::GenericPipeline("ext_echo", dir, "CPU").task_type(), "ext_echo");
    EXPECT_EQ(ov::genai::GenericPipeline("ext_probe_all", dir, "CPU").task_type(), "ext_probe_all");
    std::filesystem::remove_all(dir);
}

TEST(HostExtensionConflict, DuplicateModelTypeIsRejectedAndLeavesNoState) {
    ov::genai::add_extension(mock_path("mock_exporter"));
    std::string msg;
    try {
        ov::genai::add_extension(mock_path("mock_exporter_dup"));
    } catch (const std::exception& e) {
        msg = e.what();
    }
    EXPECT_NE(msg.find("model type 'mock_model'"), std::string::npos) << msg;
    EXPECT_NE(msg.find("already declared"), std::string::npos) << msg;
    // The first extension still serves the model type; the rejected one left nothing behind.
    const auto report = ov::genai::export_model_with_extensions("mock_model", "/m", "/o", {}, /*dry_run=*/true);
    ASSERT_TRUE(report.has_value());
    for (const auto& path : report->at("ov_extensions").as<std::vector<std::string>>()) {
        EXPECT_EQ(path.find("mock_exporter_dup"), std::string::npos) << path;
    }
}
