// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The model converter reads upstream torch checkpoints (.ckpt/.pth) with a restricted pickle reader: it must never
// construct or call arbitrary objects (G16).

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "safetensors_utils/torch_pickle_loader.hpp"

namespace {

namespace fs = std::filesystem;

uint32_t crc32(const std::string& data) {
    uint32_t crc = 0xFFFFFFFFu;
    for (const unsigned char byte : data) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

void put16(std::string& out, uint16_t value) {
    out.push_back(static_cast<char>(value & 0xFF));
    out.push_back(static_cast<char>(value >> 8));
}

void put32(std::string& out, uint32_t value) {
    put16(out, static_cast<uint16_t>(value & 0xFFFF));
    put16(out, static_cast<uint16_t>(value >> 16));
}

/// A zip archive with one STORE-compressed entry, the layout torch.save() writes.
void write_zip(const fs::path& path, const std::string& entry_name, const std::string& content) {
    std::string local;
    put32(local, 0x04034b50u);
    put16(local, 20);  // version needed
    put16(local, 0);   // flags
    put16(local, 0);   // method: stored
    put16(local, 0);   // time
    put16(local, 0);   // date
    put32(local, crc32(content));
    put32(local, static_cast<uint32_t>(content.size()));
    put32(local, static_cast<uint32_t>(content.size()));
    put16(local, static_cast<uint16_t>(entry_name.size()));
    put16(local, 0);  // extra length
    local += entry_name;
    local += content;

    std::string central;
    put32(central, 0x02014b50u);
    put16(central, 20);  // version made by
    put16(central, 20);  // version needed
    put16(central, 0);
    put16(central, 0);
    put16(central, 0);
    put16(central, 0);
    put32(central, crc32(content));
    put32(central, static_cast<uint32_t>(content.size()));
    put32(central, static_cast<uint32_t>(content.size()));
    put16(central, static_cast<uint16_t>(entry_name.size()));
    put16(central, 0);  // extra length
    put16(central, 0);  // comment length
    put16(central, 0);  // disk
    put16(central, 0);  // internal attributes
    put32(central, 0);  // external attributes
    put32(central, 0);  // local header offset
    central += entry_name;

    std::string end;
    put32(end, 0x06054b50u);
    put16(end, 0);
    put16(end, 0);
    put16(end, 1);
    put16(end, 1);
    put32(end, static_cast<uint32_t>(central.size()));
    put32(end, static_cast<uint32_t>(local.size()));
    put16(end, 0);

    std::ofstream out(path, std::ios::binary);
    out << local << central << end;
}

/// `{"w": os.system(<command>)}` pickled with protocol 2: what a malicious checkpoint looks like.
std::string os_system_pickle(const std::string& command) {
    std::string pkl = "\x80\x02}(X";
    pkl.append("\x01\x00\x00\x00w", 5);
    pkl += "cos\nsystem\nX";
    put32(pkl, static_cast<uint32_t>(command.size()));
    pkl += command;
    pkl += "\x85R" "u.";
    return pkl;
}

class TorchPickleLoaderTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_dir = fs::temp_directory_path() / ("genai_ext_pickle_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_" +
                                             ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::create_directories(m_dir);
    }
    void TearDown() override {
        fs::remove_all(m_dir);
    }
    static void expect_error(const fs::path& checkpoint, const std::string& expected) {
        try {
            ov::pipeline::safetensors::load_torch_checkpoint(checkpoint);
            FAIL() << "the checkpoint was accepted";
        } catch (const std::exception& e) {
            EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
        }
    }
    fs::path m_dir;
};

TEST_F(TorchPickleLoaderTest, DoesNotExecuteCallables) {
    const fs::path marker = m_dir / "executed";
    const fs::path checkpoint = m_dir / "malicious.ckpt";
    write_zip(checkpoint, "archive/data.pkl", os_system_pickle("touch " + marker.string()));

    // The call collapses to an opaque value: nothing is run and there is no tensor to return.
    expect_error(checkpoint, "contains no tensors");
    EXPECT_FALSE(fs::exists(marker));
}

TEST_F(TorchPickleLoaderTest, RejectsObjectConstructionOpcodes) {
    const fs::path checkpoint = m_dir / "obj.ckpt";
    // INST (0x69) builds an arbitrary object from a module/class name.
    write_zip(checkpoint, "archive/data.pkl", std::string("\x80\x02(inone\nobject\n."));
    expect_error(checkpoint, "unsupported pickle opcode");
}

TEST_F(TorchPickleLoaderTest, RejectsArchiveWithoutPickle) {
    const fs::path checkpoint = m_dir / "no_pickle.ckpt";
    write_zip(checkpoint, "archive/other", "data");
    expect_error(checkpoint, "not a torch.save() zip archive");
}

TEST_F(TorchPickleLoaderTest, RejectsNonArchive) {
    const fs::path checkpoint = m_dir / "garbage.ckpt";
    std::ofstream(checkpoint, std::ios::binary) << "this is not a zip archive";
    expect_error(checkpoint, "is not a ZIP archive");
}

}  // namespace
