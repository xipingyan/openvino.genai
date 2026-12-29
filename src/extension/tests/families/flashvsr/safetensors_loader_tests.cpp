// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Malformed safetensors headers must be rejected while parsing, not trusted far enough to reach a
// `memcpy` into an `ov::Tensor` sized by the declared shape.

#include <gtest/gtest.h>

#include <openvino/core/except.hpp>

#include "safetensors_utils/safetensors_loader.hpp"

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

namespace fs = std::filesystem;
namespace st = ov::pipeline::safetensors;

class SafetensorsLoaderSecurity : public ::testing::Test {
protected:
    void SetUp() override {
        dir = fs::temp_directory_path() /
              ("st_sec_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(dir);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }

    // Writes a one-tensor `model.safetensors` whose header is the given JSON object fragment for `t` and
    // whose data buffer is `data_bytes` zero bytes.
    fs::path write(const std::string& tensor_json, size_t data_bytes, const std::string& dtype = "U8") {
        const std::string header = R"({"t":{"dtype":")" + dtype + R"(",)" + tensor_json + "}}";
        const fs::path path = dir / "model.safetensors";
        std::ofstream out(path, std::ios::binary);
        const uint64_t n = header.size();
        for (int i = 0; i < 8; ++i) {
            out.put(static_cast<char>((n >> (8 * i)) & 0xFF));
        }
        out << header << std::string(data_bytes, '\1');
        return path;
    }

    fs::path dir;
};

TEST_F(SafetensorsLoaderSecurity, Rank8OffsetsAreValidated) {
    EXPECT_THROW(st::load_safetensors_file(write(R"("shape":[1,1,1,1,1,1,1,16],"data_offsets":[0,1048576])", 16)),
                 ov::Exception);
}

TEST_F(SafetensorsLoaderSecurity, Rank8ValidTensorLoads) {
    EXPECT_NO_THROW(st::load_safetensors_file(write(R"("shape":[1,1,1,1,1,1,1,16],"data_offsets":[0,16])", 16)));
}

TEST_F(SafetensorsLoaderSecurity, RejectsForgedGeometry) {
    const struct {
        const char* tensor_json;
        size_t data_bytes;
    } cases[] = {
        {R"("shape":[1,1,1,1,1,1,1,1,16],"data_offsets":[0,16])", 16},   // rank 9
        {R"("shape":[4294967296,4294967296],"data_offsets":[0,16])", 16},  // element count overflows
        {R"("shape":[0],"data_offsets":[0,16])", 16},                      // empty tensor with a payload
        {R"("shape":[16],"data_offsets":[16,0])", 16},                     // begin > end
        {R"("shape":[16],"data_offsets":[-1,15])", 16},                    // negative offset
        {R"("shape":[-16],"data_offsets":[0,16])", 16},                    // negative dim
        {R"("shape":[32],"data_offsets":[0,32])", 16},                     // past the data buffer
    };
    for (const auto& c : cases) {
        EXPECT_THROW(st::load_safetensors_file(write(c.tensor_json, c.data_bytes)), ov::Exception) << c.tensor_json;
    }
}

}  // namespace
