// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// FlashVSR through GenericPipeline on CPU with the synthetic tiny IR bundle. The tiny IR lacks the streaming cache
// variables, so only the preprocess stage (pipeline_preprocess.yaml) is executable here; the full pipeline needs the
// real model and a GPU (see tests/e2e).

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "openvino/genai/extensions.hpp"
#include "openvino/genai/generic_pipeline.hpp"
#include "openvino/runtime/tensor.hpp"

namespace fs = std::filesystem;

namespace {

fs::path tiny_ir_dir() {
    const char* env = std::getenv("OV_GENAI_EXT_FLASHVSR_TINY_IR_DIR");
    return env && *env ? fs::path(env) : fs::path(FLASHVSR_TINY_IR_DEFAULT);
}

// Bundle = symlinks to the IR files + the shipped pipeline template.
fs::path make_bundle(const std::string& name) {
    const fs::path dir = fs::temp_directory_path() / ("genai_ext_flashvsr_" + std::to_string(::getpid())) / name;
    fs::create_directories(dir);
    for (const auto& entry : fs::directory_iterator(tiny_ir_dir())) {
        std::error_code ec;
        fs::create_symlink(entry.path(), dir / entry.path().filename(), ec);
    }
    for (const auto& entry : fs::directory_iterator(FLASHVSR_TEMPLATE_DIR)) {
        fs::copy_file(entry.path(), dir / entry.path().filename(), fs::copy_options::overwrite_existing);
    }
    return dir;
}

class FlashvsrTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ov::genai::add_extension(fs::path(GENAI_EXT_LIBRARY));
    }
    void SetUp() override {
        if (!fs::is_directory(tiny_ir_dir())) {
            GTEST_SKIP() << "tiny FlashVSR IR not found: " << tiny_ir_dir();
        }
    }
    static void TearDownTestSuite() {
        fs::remove_all(fs::temp_directory_path() / ("genai_ext_flashvsr_" + std::to_string(::getpid())));
    }
};

ov::Tensor gray_video(size_t frames, size_t h, size_t w) {
    ov::Tensor video(ov::element::u8, ov::Shape{frames, h, w, 3});
    std::memset(video.data(), 80, video.get_byte_size());
    return video;
}

}  // namespace

TEST_F(FlashvsrTest, TaskIsDeclaredAndProbedFromPipelineYaml) {
    auto bundle = make_bundle("probe");
    ov::genai::GenericPipeline pipe(bundle, "CPU", {{"pipeline_config", "pipeline_preprocess.yaml"}});
    EXPECT_EQ(pipe.task_type(), "video_super_resolution");
}

TEST_F(FlashvsrTest, PreprocessStageProducesPaddedClipAndGeometry) {
    auto bundle = make_bundle("preprocess");
    ov::genai::GenericPipeline pipe(bundle,
                                    "CPU",
                                    {{"pipeline_config", "pipeline_preprocess.yaml"},
                                     {"video_preprocess.target_height", int64_t{128}},
                                     {"video_preprocess.target_width", int64_t{128}}});
    auto out = pipe.generate(ov::AnyMap{{"video", gray_video(29, 128, 128)}, {"seed", 0}});
    const auto clip = out.at("raw_data").as<ov::Tensor>();
    EXPECT_EQ(clip.get_element_type(), ov::element::u8);
    EXPECT_EQ(clip.get_shape(), (ov::Shape{1, 3, 33, 128, 128}));
    EXPECT_EQ(out.at("video_geometry").as<std::vector<int64_t>>(), (std::vector<int64_t>{128, 128, 0, 0, 128, 128}));
}

TEST_F(FlashvsrTest, PreprocessRejectsTooFewFramesAndStaysUsable) {
    auto bundle = make_bundle("badinput");
    ov::genai::GenericPipeline pipe(bundle,
                                    "CPU",
                                    {{"pipeline_config", "pipeline_preprocess.yaml"},
                                     {"video_preprocess.target_height", int64_t{128}},
                                     {"video_preprocess.target_width", int64_t{128}}});
    EXPECT_ANY_THROW(pipe.generate(ov::AnyMap{{"seed", 0}}));
    EXPECT_NO_THROW(pipe.generate(ov::AnyMap{{"video", gray_video(29, 128, 128)}, {"seed", 0}}));
}

TEST_F(FlashvsrTest, YamlLibraryKeysAreRejected) {
    auto bundle = make_bundle("g14");
    {
        std::ifstream in(bundle / "pipeline_preprocess.yaml");
        std::string yaml((std::istreambuf_iterator<char>(in)), {});
        std::ofstream(bundle / "pipeline_evil.yaml") << "model_provider_paths: [/tmp/libx.so]\n" << yaml;
    }
    EXPECT_ANY_THROW(ov::genai::GenericPipeline(bundle, "CPU", {{"pipeline_config", "pipeline_evil.yaml"}}));
}
