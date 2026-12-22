// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Black box tests of libopenvino_genai_extension through the public GenericPipeline API, using the demo_scale_add
// family (CPU only).

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <thread>
#include <unistd.h>

#include "openvino/genai/dev/extensions.hpp"
#include "openvino/genai/dev/generic_pipeline.hpp"
#include "openvino/runtime/tensor.hpp"

namespace {

namespace fs = std::filesystem;

ov::Tensor make_tensor(const std::vector<float>& values) {
    ov::Tensor t(ov::element::f32, ov::Shape{values.size()});
    std::copy(values.begin(), values.end(), t.data<float>());
    return t;
}

std::vector<float> to_vector(const ov::Tensor& t) {
    return {t.data<const float>(), t.data<const float>() + t.get_size()};
}

fs::path temp_root() {
    static const fs::path root = fs::temp_directory_path() / ("genai_ext_demo_" + std::to_string(::getpid()));
    return root;
}

// Copies the demo fixtures into a fresh directory and optionally replaces pipeline.yaml.
fs::path make_model_dir(const std::string& name, const std::string& yaml_override = {}) {
    const fs::path dir = temp_root() / name;
    fs::create_directories(dir);
    for (const auto& entry : fs::directory_iterator(DEMO_FIXTURE_DIR)) {
        fs::copy_file(entry.path(), dir / entry.path().filename(), fs::copy_options::overwrite_existing);
    }
    if (!yaml_override.empty()) {
        std::ofstream(dir / "openvino_genai_pipeline.json", std::ios::trunc) << yaml_override;
    }
    return dir;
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

class DemoScaleAddTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ov::genai::dev::add_extension(fs::path(GENAI_EXT_LIBRARY));
    }
    static void TearDownTestSuite() {
        fs::remove_all(temp_root());
    }
};

}  // namespace

TEST_F(DemoScaleAddTest, AddExtensionIsIdempotent) {
    EXPECT_NO_THROW(ov::genai::dev::add_extension(fs::path(GENAI_EXT_LIBRARY)));
}

TEST_F(DemoScaleAddTest, RoutesByTaskInPipelineYaml) {
    auto dir = make_model_dir("route");
    EXPECT_EQ(ov::genai::dev::GenericPipeline(dir, "CPU").task_type(), "demo_scale_add");
    EXPECT_EQ(ov::genai::dev::GenericPipeline("demo_scale_add", dir, "CPU").task_type(), "demo_scale_add");
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline("no_such_task", dir, "CPU");
    });
    EXPECT_NE(msg.find("does not match the task 'demo_scale_add'"), std::string::npos) << msg;
    auto no_config = temp_root() / "route_no_config";
    fs::create_directories(no_config);
    auto msg2 = error_of([&] {
        ov::genai::dev::GenericPipeline("no_such_task", no_config, "CPU");
    });
    EXPECT_NE(msg2.find("no registered extension declares task"), std::string::npos) << msg2;
}

TEST_F(DemoScaleAddTest, ComputesScaleAdd) {
    ov::genai::dev::GenericPipeline pipe(make_model_dir("compute"), "CPU");
    auto out = pipe.generate(ov::AnyMap{{"x", make_tensor({0.f, 1.f, -2.f, 0.5f})}});
    EXPECT_EQ(to_vector(out.at("y").as<ov::Tensor>()), (std::vector<float>{1.f, 3.f, -3.f, 2.f}));
}

TEST_F(DemoScaleAddTest, PipelineIsReusableAndOutputsOutliveIt) {
    ov::Tensor first;
    {
        ov::genai::dev::GenericPipeline pipe(make_model_dir("reuse"), "CPU");
        first = pipe.generate(ov::AnyMap{{"x", make_tensor({1.f})}}).at("y").as<ov::Tensor>();
        auto second = pipe.generate(ov::AnyMap{{"x", make_tensor({10.f})}}).at("y").as<ov::Tensor>();
        EXPECT_FLOAT_EQ(second.data<float>()[0], 21.f);
    }
    EXPECT_FLOAT_EQ(first.data<float>()[0], 3.f);
}

TEST_F(DemoScaleAddTest, ModuleParamOverrideAndConfigVariant) {
    auto dir = make_model_dir("props");
    ov::genai::dev::GenericPipeline overridden(dir, "CPU", {{"scale_add.scale", 3.0}, {"scale_add.bias", int64_t{0}}});
    EXPECT_FLOAT_EQ(overridden.generate(ov::AnyMap{{"x", make_tensor({2.f})}}).at("y").as<ov::Tensor>().data<float>()[0],
                    6.f);

    // LoopModule: y = 2y + 1 applied 3 times with the loop carried feedback y -> x
    ov::genai::dev::GenericPipeline loop(dir, "CPU", {{"pipeline_config", "openvino_genai_pipeline.loop.json"}});
    EXPECT_FLOAT_EQ(loop.generate(ov::AnyMap{{"x", make_tensor({0.f})}}).at("y").as<ov::Tensor>().data<float>()[0], 7.f);
}

TEST_F(DemoScaleAddTest, CacheDirShorthandIsAccepted) {
    EXPECT_NO_THROW(ov::genai::dev::GenericPipeline(make_model_dir("cachedir"), "CPU", {{"cache_dir", "./c"}}));
}

TEST_F(DemoScaleAddTest, UnknownPropertiesAreRejected) {
    auto dir = make_model_dir("badprops");
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU", {{"bogus", 1}});
    });
    EXPECT_NE(msg.find("unknown property 'bogus'"), std::string::npos) << msg;
    auto msg2 = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU", {{"nomodule.scale", 1}});
    });
    EXPECT_NE(msg2.find("no module 'nomodule'"), std::string::npos) << msg2;
    auto msg3 = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU", {{"pipeline_config", "missing.json"}});
    });
    EXPECT_NE(msg3.find("missing.json"), std::string::npos) << msg3;
}

TEST_F(DemoScaleAddTest, PipelineJsonMayNotDeclareLibraries) {
    std::ifstream in(fs::path(DEMO_FIXTURE_DIR) / "openvino_genai_pipeline.json");
    std::string json((std::istreambuf_iterator<char>(in)), {});
    json.insert(json.find('{') + 1, "\"model_provider_paths\": [\"/tmp/libevil.so\"],");
    auto dir = make_model_dir("g14", json);
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU");
    });
    EXPECT_NE(msg.find("model_provider_paths"), std::string::npos) << msg;
    EXPECT_NE(msg.find("add_extension"), std::string::npos) << msg;
}

TEST_F(DemoScaleAddTest, DirectoryWithoutPipelineJsonNeedsATask) {
    const fs::path dir = temp_root() / "empty";
    fs::create_directories(dir);
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU");
    });
    EXPECT_NE(msg.find("needs a task_type or 'openvino_genai_pipeline.json'"), std::string::npos) << msg;
}

TEST_F(DemoScaleAddTest, UnknownTaskInJsonIsNotClaimed) {
    auto dir = make_model_dir("othertask", "{\"task\": \"something_else\", \"global_context\": {\"model_type\": \"demo\"}}");
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(dir, "CPU");
    });
    EXPECT_NE(msg.find("no registered extension declares task 'something_else'"), std::string::npos) << msg;
}

TEST_F(DemoScaleAddTest, BadInputsFailWithClearErrors) {
    ov::genai::dev::GenericPipeline pipe(make_model_dir("badinputs"), "CPU");
    auto missing = error_of([&] {
        pipe.generate(ov::AnyMap{});
    });
    EXPECT_FALSE(missing.empty());
    ov::Tensor wrong_type(ov::element::i32, ov::Shape{2});
    auto msg = error_of([&] {
        pipe.generate(ov::AnyMap{{"x", wrong_type}});
    });
    EXPECT_NE(msg.find("f32"), std::string::npos) << msg;
    // the pipeline remains usable
    EXPECT_NO_THROW(pipe.generate(ov::AnyMap{{"x", make_tensor({1.f})}}));
}

TEST_F(DemoScaleAddTest, ConcurrentPipelinesAreIndependent) {
    std::vector<std::thread> threads;
    std::atomic<int> failures{0};
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([&, i] {
            try {
                ov::genai::dev::GenericPipeline pipe(make_model_dir("thread" + std::to_string(i)), "CPU");
                for (int j = 0; j < 10; ++j) {
                    auto y = pipe.generate(ov::AnyMap{{"x", make_tensor({static_cast<float>(i)})}})
                                 .at("y")
                                 .as<ov::Tensor>();
                    if (y.data<float>()[0] != 2.f * i + 1.f) {
                        ++failures;
                    }
                }
            } catch (...) {
                ++failures;
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    EXPECT_EQ(failures.load(), 0);
}

// The legacy .yaml fixture of the same directory is exercised through the isolated YAML front-end. Without it
// (GENAI_EXT_WITH_LEGACY_YAML=OFF) a .yaml config must fail fast instead of being mis-parsed.
TEST_F(DemoScaleAddTest, LegacyYamlConfigIsRoutedAndExecuted) {
    auto dir = make_model_dir("legacy_yaml");
    const bool legacy_yaml = std::string(GENAI_EXT_WITH_LEGACY_YAML_VALUE) == "ON";
    if (!legacy_yaml) {
        auto msg = error_of([&] {
            ov::genai::dev::GenericPipeline(dir, "CPU", {{"pipeline_config", "openvino_genai_pipeline.yaml"}});
        });
        EXPECT_NE(msg.find("GENAI_EXT_WITH_LEGACY_YAML=OFF"), std::string::npos) << msg;
        EXPECT_NE(msg.find("yaml_to_json.py"), std::string::npos) << msg;
        return;
    }
    ov::genai::dev::GenericPipeline pipe(dir, "CPU", {{"pipeline_config", "openvino_genai_pipeline.yaml"}});
    auto y = pipe.generate(ov::AnyMap{{"x", make_tensor({0.f, 1.f, -2.f, 0.5f})}}).at("y").as<ov::Tensor>();
    EXPECT_EQ(to_vector(y), (std::vector<float>{1.f, 3.f, -3.f, 2.f}));
}

TEST_F(DemoScaleAddTest, LegacyYamlDeclaringLibrariesFailsFast) {
    const bool legacy_yaml = std::string(GENAI_EXT_WITH_LEGACY_YAML_VALUE) == "ON";
    if (!legacy_yaml) {
        GTEST_SKIP() << "GENAI_EXT_WITH_LEGACY_YAML=OFF: no legacy YAML front-end to reject the config";
    }
    for (const char* key : {"model_provider_paths", "plugin"}) {
        std::ifstream in(fs::path(DEMO_FIXTURE_DIR) / "openvino_genai_pipeline.yaml");
        std::string yaml((std::istreambuf_iterator<char>(in)), {});
        yaml.insert(yaml.find("global_context"), std::string(key) + ": [/tmp/libevil.so]\n");
        auto dir = make_model_dir(std::string("legacy_g14_") + key);
        std::ofstream(dir / "openvino_genai_pipeline.evil.yaml", std::ios::trunc) << yaml;
        auto msg = error_of([&] {
            ov::genai::dev::GenericPipeline(dir, "CPU", {{"pipeline_config", "openvino_genai_pipeline.evil.yaml"}});
        });
        EXPECT_NE(msg.find(key), std::string::npos) << msg;
        EXPECT_NE(msg.find("add_extension"), std::string::npos) << msg;
    }
}

TEST_F(DemoScaleAddTest, DoublePropertyKeepsFullPrecision) {
    // GA-14 #1: a typed double property reaches the module params without float-formatting round-trip.
    const double precise = 0.123456789012345;
    ov::genai::dev::GenericPipeline pipe(make_model_dir("double"), "CPU",
                                         {{"scale_add.scale", precise}, {"scale_add.bias", 0.0}});
    const float y = pipe.generate(ov::AnyMap{{"x", make_tensor({1.f})}}).at("y").as<ov::Tensor>().data<float>()[0];
    EXPECT_FLOAT_EQ(y, static_cast<float>(precise));
}

TEST_F(DemoScaleAddTest, DevicePlaceholderIsSubstitutedOnTheParsedAst) {
    // ${device} is replaced inside string values of the parsed AST, so a device name can never rewrite the config's
    // structure (a key or a JSON escape). 'device' is a module field the engine reads; a quoted ${device} in a param
    // must survive verbatim as a plain string, not be dropped or turned into a mapping.
    const std::string json = R"({
      "task": "demo_scale_add",
      "global_context": {"model_type": "demo"},
      "pipeline_modules": {
        "pipeline_params": {"type": "ParameterModule", "outputs": [{"name": "x", "type": "OVTensor"}]},
        "scale_add": {"type": "ScaleAddModule", "device": "${device}",
          "description": "runs on ${device}",
          "inputs": [{"name": "x", "type": "OVTensor", "source": "pipeline_params.x"}],
          "outputs": [{"name": "y", "type": "OVTensor"}],
          "params": {"scale": 2.0, "bias": 1.0}},
        "pipeline_result": {"type": "ResultModule",
          "inputs": [{"name": "y", "type": "OVTensor", "source": "scale_add.y"}]}
      }
    })";
    auto dir = make_model_dir("device_placeholder", json);
    ov::genai::dev::GenericPipeline pipe(dir, "CPU");
    EXPECT_FLOAT_EQ(pipe.generate(ov::AnyMap{{"x", make_tensor({3.f})}}).at("y").as<ov::Tensor>().data<float>()[0],
                    7.f);
    // Substitution happens on every AST string value, keys included, so a ${device} written as a value is replaced.
    auto msg = error_of([&] {
        ov::genai::dev::GenericPipeline(make_model_dir("device_bad", R"({
          "task": "demo_scale_add",
          "global_context": {"model_type": "demo"},
          "pipeline_modules": {"only": {"type": "${device}", "device": "${device}"}}
        })"),
                                     "CPU");
    });
    EXPECT_NE(msg.find("uses unknown type 'CPU'"), std::string::npos)
        << "the placeholder was not substituted on a string value: " << msg;
    EXPECT_EQ(msg.find("${device}"), std::string::npos) << msg;
}
