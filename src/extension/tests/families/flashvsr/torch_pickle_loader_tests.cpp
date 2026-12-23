// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The model converter reads upstream torch checkpoints (.ckpt/.pth) with a restricted pickle reader: it must never
// construct or call arbitrary objects (G16). Every field of the archive is untrusted input, so the negative tests below
// drive truncated streams, forged zip records and impossible tensor geometry through the real entry point and require a
// clean exception -- no crash, no out-of-bounds read, no allocation driven by a number that was never read.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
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

void put64(std::string& out, uint64_t value) {
    put32(out, static_cast<uint32_t>(value & 0xFFFFFFFFu));
    put32(out, static_cast<uint32_t>(value >> 32));
}

/// The 4-byte little-endian length that BINUNICODE expects. Written as a helper rather than as `"\\x01\\x00..."`,
/// because C++ takes as many hex digits as follow `\\x` -- `\\x00t` would encode a single 0x00t byte.
std::string binunicode_len(uint32_t len) {
    std::string out;
    put32(out, len);
    return out;
}

/// One stored entry as it appears in both the local header and the central directory.
struct ZipMember {
    std::string name;
    std::string content;
};

/// Central directory field overrides, so a test can forge one record without rebuilding the whole layout.
struct CentralOverrides {
    uint32_t cd_size = 0;       // written to the end-of-central-directory record when non-zero
    uint32_t cd_offset = 0;     // idem
    uint32_t local_offset = 0;  // written to the first central record when non-zero
    uint16_t name_len = 0;      // idem
    uint16_t extra_len = 0;     // declared extra length of the first record, when non-zero
    uint16_t comment_len = 0;   // idem
    std::string extra;          // extra bytes actually stored in the first central record
    std::string comment;        // comment bytes actually stored in the first central record
    uint64_t zip64_cd_size = 0;    // ZIP64 end-of-central-directory fields, used when non-zero
    uint64_t zip64_cd_offset = 0;  // idem
};

/// A STORE-only archive in the layout torch.save() writes (one entry here, plus any storage members).
std::string build_zip(const std::vector<ZipMember>& members,
                      const CentralOverrides& overrides = CentralOverrides(),
                      bool zip64 = false) {
    std::string out;
    std::vector<uint32_t> local_offsets;
    for (const auto& member : members) {
        local_offsets.push_back(static_cast<uint32_t>(out.size()));
        std::string local;
        put32(local, 0x04034b50u);
        put16(local, 20);  // version needed
        put16(local, 0);   // flags
        put16(local, 0);   // method: stored
        put16(local, 0);   // time
        put16(local, 0);   // date
        put32(local, crc32(member.content));
        put32(local, static_cast<uint32_t>(member.content.size()));
        put32(local, static_cast<uint32_t>(member.content.size()));
        put16(local, static_cast<uint16_t>(member.name.size()));
        put16(local, 0);  // extra length
        local += member.name;
        local += member.content;
        out += local;
    }

    const uint32_t cd_offset = static_cast<uint32_t>(out.size());
    std::string central;
    for (size_t i = 0; i < members.size(); ++i) {
        const auto& member = members[i];
        const bool first = i == 0;
        const std::string extra = first ? overrides.extra : std::string();
        put32(central, 0x02014b50u);
        put16(central, 20);  // version made by
        put16(central, 20);  // version needed
        put16(central, 0);
        put16(central, 0);
        put16(central, 0);
        put16(central, 0);
        put32(central, crc32(member.content));
        put32(central, static_cast<uint32_t>(member.content.size()));
        put32(central, static_cast<uint32_t>(member.content.size()));
        put16(central, first && overrides.name_len ? overrides.name_len : static_cast<uint16_t>(member.name.size()));
        put16(central, first && overrides.extra_len ? overrides.extra_len : static_cast<uint16_t>(extra.size()));
        put16(central, first ? overrides.comment_len : 0);
        put16(central, 0);  // disk
        put16(central, 0);  // internal attributes
        put32(central, 0);  // external attributes
        put32(central, first && overrides.local_offset ? overrides.local_offset : local_offsets[i]);
        central += member.name;
        central += extra;
        central += first ? overrides.comment : std::string();
    }
    const uint32_t cd_size = static_cast<uint32_t>(central.size());
    out += central;

    if (zip64) {
        const uint32_t z64_offset = static_cast<uint32_t>(out.size());
        std::string z64;
        put32(z64, 0x06064b50u);
        put64(z64, 44);  // size of the remaining record
        put16(z64, 45);  // version made by
        put16(z64, 45);  // version needed
        put32(z64, 0);   // disk
        put32(z64, 0);   // central directory disk
        put64(z64, members.size());
        put64(z64, members.size());
        put64(z64, overrides.zip64_cd_size ? overrides.zip64_cd_size : cd_size);
        put64(z64, overrides.zip64_cd_offset ? overrides.zip64_cd_offset : cd_offset);
        out += z64;

        std::string locator;
        put32(locator, 0x07064b50u);
        put32(locator, 0);
        put64(locator, z64_offset);
        put32(locator, 1);
        out += locator;
    }

    std::string end;
    put32(end, 0x06054b50u);
    put16(end, 0);
    put16(end, 0);
    put16(end, static_cast<uint16_t>(zip64 ? 0xFFFF : members.size()));
    put16(end, static_cast<uint16_t>(zip64 ? 0xFFFF : members.size()));
    put32(end, overrides.cd_size ? overrides.cd_size : (zip64 ? 0xFFFFFFFFu : cd_size));
    put32(end, overrides.cd_offset ? overrides.cd_offset : (zip64 ? 0xFFFFFFFFu : cd_offset));
    put16(end, 0);
    out += end;
    return out;
}

void write_file(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void write_zip(const fs::path& path, const std::string& entry_name, const std::string& content) {
    write_file(path, build_zip({{entry_name, content}}));
}

/// A checkpoint whose `data.pkl` is `pickle`, with one float storage member `data/0`.
void write_checkpoint(const fs::path& path, const std::string& pickle, const std::string& storage = std::string()) {
    write_file(path, build_zip({{"archive/data.pkl", pickle}, {"archive/data/0", storage}}));
}

/// Protocol-2 header + `data.pkl` body. `Dot` appends the STOP opcode.
std::string pkl(const std::string& body) {
    // The protocol bytes are escaped one at a time: `"\x80\x02..."` would extend the escape into the next characters.
    return std::string("\x80") + std::string("\x02") + body;
}

/// `{"w": os.system(<command>)}` pickled with protocol 2: what a malicious checkpoint looks like.
std::string os_system_pickle(const std::string& command) {
    std::string out = pkl("}(X");
    out += binunicode_len(1);
    out += "w";
    out += "cos\nsystem\nX";
    put32(out, static_cast<uint32_t>(command.size()));
    out += command;
    out += "\x85R" "u.";
    return out;
}

/// `{"t": _rebuild_tensor_v2(storage(k_storage), storage_offset, size, stride, False, None)}` with explicit geometry.
/// A negative dimension or stride is written as LONG1, which is how an attacker expresses values above 2^31.
class TensorPickle {
public:
    TensorPickle& storage_offset(int64_t v) {
        m_offset = v;
        return *this;
    }
    TensorPickle& size(std::vector<int64_t> v) {
        m_size = std::move(v);
        return *this;
    }
    TensorPickle& stride(std::vector<int64_t> v) {
        m_stride = std::move(v);
        return *this;
    }
    TensorPickle& storage(const std::string& cls, const std::string& key, int64_t numel) {
        m_cls = cls;
        m_key = key;
        m_numel = numel;
        return *this;
    }

    std::string build() const {
        std::string out = pkl(std::string("}") + std::string("("));  // EMPTY_DICT, MARK
        out += "X";
        put32(out, 1);
        out += "t";  // BINUNICODE "t": the state_dict key
        out += "c";                                    // GLOBAL: the only callable the reader honours
        out += "torch._utils\n_rebuild_tensor_v2\n";
        // The REDUCE argument tuple gets its own MARK; the persistent-id tuple inside it opens one more, which the
        // storage TUPLE consumes. Sharing a single MARK would make the outer TUPLE fold the callable as well.
        out += "(";            // MARK: the REDUCE argument tuple
        persist_storage(out);  // MARK: the persistent-id tuple, consumed by its own TUPLE
        put_int(out, m_offset);
        put_seq(out, m_size);
        put_seq(out, m_stride);
        out += "\x89";     // NEWFALSE: requires_grad
        out += "N";        // NONE: backward_hooks
        out += "t";        // TUPLE
        out += "R";        // REDUCE
        out += "u";        // SETITEMS
        out += ".";        // STOP
        return out;
    }

private:
    /// One integer literal, in the shortest encoding CPython would pick: BININT1 / BININT2 for small values and a
    /// LONG1 two's-complement little-endian literal for everything else (negative values take that path too).
    static void put_int(std::string& out, int64_t v) {
        if (v >= 0 && v <= std::numeric_limits<uint8_t>::max()) {
            out.push_back('K');  // BININT1
            out.push_back(static_cast<char>(v & 0xFF));
            return;
        }
        if (v >= 0 && v <= std::numeric_limits<uint16_t>::max()) {
            out.push_back('M');  // BININT2
            put16(out, static_cast<uint16_t>(v));
            return;
        }
        // LONG1: strip the sign-extension bytes so the literal is minimal, then emit little-endian.
        uint64_t bits = static_cast<uint64_t>(v);
        size_t len = 8;
        const uint8_t fill = v < 0 ? 0xFF : 0x00;
        while (len > 1 && ((bits >> ((len - 1) * 8)) & 0xFF) == fill) {
            --len;
        }
        out.push_back(static_cast<char>(0x8a));  // LONG1
        out.push_back(static_cast<char>(len));
        for (size_t k = 0; k < len; ++k) {
            out.push_back(static_cast<char>((bits >> (8 * k)) & 0xFF));
        }
    }
    /// A tuple of integers, encoded the way CPython protocol 2 encodes it: MARK, the items, then one TUPLE that folds
    /// everything above the MARK (TUPLE is not per item -- `(K\x02K\x02tt` would build two nested tuples). An empty
    /// sequence is EMPTY_TUPLE followed by TUPLE; a bare MARK there would swallow the enclosing mark.
    static void put_seq(std::string& out, const std::vector<int64_t>& values) {
        if (values.empty()) {
            out += ')';  // EMPTY_TUPLE
            out += 't';  // TUPLE
            return;
        }
        out += '(';  // MARK
        for (const int64_t v : values) {
            put_int(out, v);
        }
        out += 't';  // TUPLE: folds every item above the MARK
    }
    void persist_storage(std::string& out) const {
        out += "(";     // MARK: the persistent-id tuple, consumed by the TUPLE before BINPERSID
        out += "X";
        put32(out, 7);  // BINUNICODE "storage": length, then payload
        out += "storage";
        out += "c";     // GLOBAL <TypedStorage class>
        out += "torch\n" + m_cls + "\n";
        out += "X";     // BINUNICODE <storage key>
        put32(out, static_cast<uint32_t>(m_key.size()));
        out += m_key;
        out += "X";     // BINUNICODE "cpu"
        put32(out, 3);
        out += "cpu";
        put_int(out, m_numel);
        out += "tQ";    // TUPLE, BINPERSID
    }

    int64_t m_offset = 0;
    std::vector<int64_t> m_size;
    std::vector<int64_t> m_stride;
    std::string m_cls = "FloatStorage";
    std::string m_key = "0";
    int64_t m_numel = 0;
};

class TorchPickleLoaderTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_dir = fs::temp_directory_path() /
                ("genai_ext_pickle_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_" +
                 ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::create_directories(m_dir);
    }
    void TearDown() override {
        fs::remove_all(m_dir);
    }
    /// The loader must reject `bytes` with an exception whose text contains `expected`.
    void expect_rejected(const std::string& bytes, const std::string& expected, const std::string& label = "bad.ckpt") {
        const fs::path checkpoint = m_dir / label;
        write_file(checkpoint, bytes);
        expect_error(checkpoint, expected);
    }
    /// The loader must reject a checkpoint whose pickle stream is `pickle`.
    void expect_pickle_rejected(const std::string& pickle, const std::string& expected) {
        const fs::path checkpoint = m_dir / "bad.ckpt";
        write_checkpoint(checkpoint, pickle);
        expect_error(checkpoint, expected);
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

// --------------------------------------------------------------- honest input still loads

TEST_F(TorchPickleLoaderTest, LoadsValidCheckpoint) {
    // 2x2 float tensor, 4 elements, contiguous: the positive control of every negative test below.
    std::string storage(4 * sizeof(float), '\0');
    const float values[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    std::copy(values, values + 4, reinterpret_cast<float*>(storage.data()));
    const fs::path checkpoint = m_dir / "ok.ckpt";
    write_checkpoint(checkpoint, TensorPickle().size({2, 2}).stride({2, 1}).storage("FloatStorage", "0", 4).build(),
                     storage);

    const auto tensors = ov::pipeline::safetensors::load_torch_checkpoint(checkpoint);
    ASSERT_EQ(tensors.size(), 1u);
    const auto& tensor = tensors.at("t");
    ASSERT_EQ(tensor.get_shape(), ov::Shape({2, 2}));
    EXPECT_EQ(tensor.data<float>()[3], 4.0f);
}

TEST_F(TorchPickleLoaderTest, AcceptsEmptyTensor) {
    // A zero-sized tensor needs no storage bytes; the span check must not reject [0, 0).
    const fs::path checkpoint = m_dir / "empty.ckpt";
    write_checkpoint(checkpoint, TensorPickle().size({0}).stride({1}).storage("FloatStorage", "0", 0).build());
    const auto tensors = ov::pipeline::safetensors::load_torch_checkpoint(checkpoint);
    ASSERT_EQ(tensors.size(), 1u);
    EXPECT_EQ(tensors.at("t").get_size(), 0u);
}

// --------------------------------------------------------------- zip archive

TEST_F(TorchPickleLoaderTest, RejectsCentralDirectorySizeBeyondFile) {
    // cd_size larger than the file: `cd_offset + cd_size` would wrap if the subtraction were not checked first.
    CentralOverrides overrides;
    overrides.cd_size = 0xFFFFFFF0u;
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides), "central directory outside the file");
}

TEST_F(TorchPickleLoaderTest, RejectsCentralDirectoryOffsetBeyondFile) {
    CentralOverrides overrides;
    overrides.cd_offset = 0xFFFFFFF0u;
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides), "central directory outside the file");
}

TEST_F(TorchPickleLoaderTest, RejectsTruncatedCentralDirectory) {
    // An archive whose central directory is shorter than the EOCD claims (a truncated download): the extent ends past
    // the end of the file and must be rejected before any read.
    const std::string member = "archive/data.pkl";
    const std::string payload = pkl(".");
    std::string local;
    put32(local, 0x04034b50u);
    put16(local, 20);
    put16(local, 0);
    put16(local, 0);
    put16(local, 0);
    put16(local, 0);
    put32(local, crc32(payload));
    put32(local, static_cast<uint32_t>(payload.size()));
    put32(local, static_cast<uint32_t>(payload.size()));
    put16(local, static_cast<uint16_t>(member.size()));
    put16(local, 0);
    local += member;
    local += payload;

    std::string central;
    put32(central, 0x02014b50u);
    put16(central, 20);
    put16(central, 20);
    put16(central, 0);
    put16(central, 0);
    put16(central, 0);
    put16(central, 0);
    put32(central, crc32(payload));
    put32(central, static_cast<uint32_t>(payload.size()));
    put32(central, static_cast<uint32_t>(payload.size()));
    put16(central, static_cast<uint16_t>(member.size()));
    put16(central, 0);
    put16(central, 0);
    put16(central, 0);
    put16(central, 0);
    put32(central, 0);
    put32(central, 0);
    central += member;
    const uint32_t honest_size = static_cast<uint32_t>(central.size());

    std::string end;
    put32(end, 0x06054b50u);
    put16(end, 0);
    put16(end, 0);
    put16(end, 1);
    put16(end, 1);
    put32(end, honest_size + 64);  // 64 bytes that the file does not contain
    put32(end, static_cast<uint32_t>(local.size()));
    put16(end, 0);

    // The directory is cut: only half of it is present, the EOCD still claims all of it.
    const std::string truncated = local + central.substr(0, central.size() / 2) + end;
    expect_rejected(truncated, "central directory outside the file");
}

TEST_F(TorchPickleLoaderTest, RejectsCentralDirectoryRecordWithoutRoom) {
    // A 46-byte record header that lands exactly on the last byte of the directory must not be read.
    CentralOverrides overrides;
    overrides.cd_size = 47;  // one byte short of a complete empty record
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides), "malformed ZIP central directory");
}

TEST_F(TorchPickleLoaderTest, RejectsEntryFieldsBeyondCentralDirectory) {
    // Name / extra / comment lengths that together run past the end of the central directory.
    CentralOverrides overrides;
    overrides.name_len = 0xFFFF;
    overrides.extra_len = 0xFFF0;
    overrides.comment_len = 0xFFF0;
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides), "malformed ZIP central directory");
}

TEST_F(TorchPickleLoaderTest, RejectsExtraFieldOverrunningExtraLength) {
    // A ZIP64-style extra field whose declared size exceeds the extra field that is actually present.
    CentralOverrides overrides;
    overrides.extra_len = 4;                                   // exactly the 4 stored bytes ...
    overrides.extra = std::string("\x01\x00\x10\x00", 4);  // ... whose field claims 16
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides), "malformed ZIP extra field");
}

TEST_F(TorchPickleLoaderTest, RejectsLocalHeaderOffsetPastEnd) {
    // `offset + bytes` for the local header must be checked against the file size, not just seeked.
    CentralOverrides overrides;
    overrides.local_offset = 0xFFFFFF00u;
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides), "past the end of the archive");
}

TEST_F(TorchPickleLoaderTest, RejectsZip64SizeBeyondFile) {
    // ZIP64: `offset + size` would wrap in 64 bits; the check has to reject it instead of allocating 16 EiB.
    CentralOverrides overrides;
    overrides.zip64_cd_size = 0xFFFFFFFFFFFFFFF0ull;
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides, true),
                    "central directory outside the file");
}

TEST_F(TorchPickleLoaderTest, RejectsZip64OffsetBeyondFile) {
    CentralOverrides overrides;
    overrides.zip64_cd_offset = 0xFFFFFFFFFFFFFFF0ull;
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides, true),
                    "central directory outside the file");
}

TEST_F(TorchPickleLoaderTest, RejectsZip64RecordOutsideFile) {
    // The ZIP64 locator points at an end-of-central-directory record beyond the file.
    std::string zip = build_zip({{"archive/data.pkl", pkl(".")}}, CentralOverrides(), true);
    // The locator is the 20 bytes before the EOCD; overwrite its offset field with an impossible value.
    const size_t locator = zip.size() - 22 - 20;
    ASSERT_EQ(static_cast<unsigned char>(zip[locator]), 0x50u);
    std::string forged(zip);
    for (size_t k = 0; k < 8; ++k) {
        forged[locator + 8 + k] = static_cast<char>(k < 7 ? 0xFF : 0x7F);
    }
    expect_rejected(forged, "past the end of the archive");
}

TEST_F(TorchPickleLoaderTest, RejectsEntryCountBeyondDirectory) {
    // 65535 declared entries cannot fit in a directory of a few dozen bytes.
    std::string zip = build_zip({{"archive/data.pkl", pkl(".")}});
    const size_t eocd = zip.size() - 22;
    zip[eocd + 8] = static_cast<char>(0xFF);
    zip[eocd + 9] = static_cast<char>(0xFF);
    zip[eocd + 10] = static_cast<char>(0xFF);
    zip[eocd + 11] = static_cast<char>(0xFF);
    expect_rejected(zip, "central directory holds at most");
}

TEST_F(TorchPickleLoaderTest, RejectsEmptyFile) {
    expect_rejected(std::string(), "empty or not seekable");
}

// --------------------------------------------------------------- ZIP64 round trip

TEST_F(TorchPickleLoaderTest, LoadsZip64Checkpoint) {
    // A checkpoint written with the ZIP64 end-of-central-directory record, which torch.save() emits as soon as the
    // archive crosses 4 GiB or 65535 entries. The four ZIP64 fields of the 32-bit EOCD hold their sentinels
    // (0xFFFF entries, 0xFFFFFFFF size / offset), so the reader MUST take the real values from the 64-bit record.
    // Reading the sentinel out of the ZIP64 record instead never matches, leaving cd_size = 0xFFFFFFFF and rejecting a
    // perfectly valid archive as "central directory outside the file".
    std::string storage(4 * sizeof(float), '\0');
    const float values[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    std::copy(values, values + 4, reinterpret_cast<float*>(storage.data()));
    const std::string pickle = TensorPickle().size({2, 2}).stride({2, 1}).storage("FloatStorage", "0", 4).build();
    const fs::path checkpoint = m_dir / "zip64.ckpt";
    write_file(checkpoint,
               build_zip({{"archive/data.pkl", pickle}, {"archive/data/0", storage}}, CentralOverrides(), true));

    // The archive really does use the ZIP64 layout: assert the sentinels before asking the loader to honour them.
    {
        std::ifstream in(checkpoint, std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        ASSERT_GT(bytes.size(), 22u);
        const size_t eocd = bytes.size() - 22;
        const auto u16_at = [&bytes](size_t at) {
            return static_cast<uint16_t>(static_cast<unsigned char>(bytes[at]) |
                                         (static_cast<unsigned char>(bytes[at + 1]) << 8));
        };
        const auto u32_at = [&bytes](size_t at) {
            return static_cast<uint32_t>(static_cast<unsigned char>(bytes[at]) |
                                         (static_cast<unsigned char>(bytes[at + 1]) << 8) |
                                         (static_cast<unsigned char>(bytes[at + 2]) << 16) |
                                         (static_cast<unsigned char>(bytes[at + 3]) << 24));
        };
        EXPECT_EQ(u16_at(eocd + 10), 0xFFFFu) << "entries sentinel";
        EXPECT_EQ(u16_at(eocd + 8), 0xFFFFu) << "entries-on-disk sentinel";
        EXPECT_EQ(u32_at(eocd + 12), 0xFFFFFFFFu) << "size sentinel";
        EXPECT_EQ(u32_at(eocd + 16), 0xFFFFFFFFu) << "offset sentinel";
    }

    const auto tensors = ov::pipeline::safetensors::load_torch_checkpoint(checkpoint);
    ASSERT_EQ(tensors.size(), 1u);
    const auto& tensor = tensors.at("t");
    ASSERT_EQ(tensor.get_shape(), ov::Shape({2, 2}));
    EXPECT_EQ(tensor.data<float>()[0], 1.5f);
    EXPECT_EQ(tensor.data<float>()[3], 4.5f);
}

TEST_F(TorchPickleLoaderTest, Zip64DirectoryValuesTakePrecedence) {
    // The 32-bit EOCD keeps the sentinel, so the 64-bit record is authoritative: a ZIP64 size that is wrong must be
    // honoured (and rejected) instead of being ignored in favour of the 32-bit field.
    CentralOverrides overrides;
    overrides.zip64_cd_size = 0xFFFFFFFFFFFFFFF0ull;
    expect_rejected(build_zip({{"archive/data.pkl", pkl(".")}}, overrides, true),
                    "central directory outside the file");
}

// --------------------------------------------------------------- truncated pickle operands

TEST_F(TorchPickleLoaderTest, RejectsTruncatedU8Operand) {
    // BINPUT with no operand byte.
    expect_pickle_rejected(pkl("Nq"), "truncated pickle operand");
}

TEST_F(TorchPickleLoaderTest, RejectsTruncatedU16Operand) {
    // BININT2 with one of its two bytes missing.
    expect_pickle_rejected(pkl("M\x01"), "truncated pickle operand");
}

TEST_F(TorchPickleLoaderTest, RejectsTruncatedU32Operand) {
    // BINUNICODE declaring four bytes that are not there.
    expect_pickle_rejected(pkl("X\x02"), "truncated pickle operand");
}

TEST_F(TorchPickleLoaderTest, RejectsTruncatedStringPayload) {
    // BINUNICODE whose length field claims far more bytes than the stream holds.
    std::string body = "X";
    put32(body, 0x7FFFFFF0u);
    body += "short";
    expect_pickle_rejected(pkl(body), "truncated BINUNICODE payload");
}

TEST_F(TorchPickleLoaderTest, RejectsTruncatedLong1Payload) {
    // LONG1 declaring 8 bytes with only 3 present.
    expect_pickle_rejected(pkl(std::string("\x8a\x08\x01\x02\x03", 5)), "truncated LONG1 operand");
}

TEST_F(TorchPickleLoaderTest, RejectsOversizedLong1) {
    // A LONG1 operand wider than int64_t: the shifts below would overflow (and `8 * n >= 64` is undefined).
    expect_pickle_rejected(pkl(std::string("\x8a\x09", 2) + std::string(9, '\x01')), "does not fit int64");
    expect_pickle_rejected(pkl(std::string("\x8a\xFF", 2) + std::string(255, '\x01')), "does not fit int64");
}

TEST_F(TorchPickleLoaderTest, RejectsTruncatedProto) {
    expect_pickle_rejected("\x80", "truncated pickle operand");
}

TEST_F(TorchPickleLoaderTest, RejectsUnterminatedGlobalLine) {
    // GLOBAL needs two '\n'-terminated lines; this stream ends inside the first one.
    expect_pickle_rejected(pkl("ctorch._utils"), "truncated pickle line");
}

TEST_F(TorchPickleLoaderTest, RejectsStreamWithoutStop) {
    expect_pickle_rejected(pkl("N"), "without STOP");
}

TEST_F(TorchPickleLoaderTest, RejectsMalformedMemoIndex) {
    // PUT reading a non-numeric index.
    expect_pickle_rejected(pkl("Npab\n."), "malformed pickle memo index");
    // ... and one wider than 32 bits.
    expect_pickle_rejected(pkl("Np99999999999\n."), "out of range");
    // GET on a key that was never stored.
    expect_pickle_rejected(pkl("g0\n."), "memo miss");
}

// --------------------------------------------------------------- stack and MARK integrity

TEST_F(TorchPickleLoaderTest, RejectsTuple1Underflow) {
    // TUPLE1 with nothing on the stack.
    expect_pickle_rejected(pkl("\x85."), "stack underflow");
}

TEST_F(TorchPickleLoaderTest, RejectsTuple3Underflow) {
    // Two values where TUPLE3 needs three.
    expect_pickle_rejected(pkl("NN\x87."), "stack underflow");
}

TEST_F(TorchPickleLoaderTest, RejectsTupleWithoutMark) {
    // TUPLE with no MARK: the mark stack is empty.
    expect_pickle_rejected(pkl("Nt."), "MARK underflow");
}

/// A stream whose STOP value is a single tuple nested `levels` deep: `level` is one wrapping tuple, written the way
/// CPython builds it (the child is pushed, a fresh MARK follows, then TUPLE1 folds that MARK and the child into a tuple
/// of one). Only one value is ever on the stack, so the stream grows by 3 bytes per level.
std::string nested_tuple_pickle(int levels) {
    std::string out = pkl("");
    out += 'N';  // NONE: the innermost leaf
    for (int i = 0; i < levels; ++i) {
        out += '(';                      // MARK
        out += std::string("\x85", 1);   // TUPLE1: (child,)
    }
    out += '.';
    return out;
}

TEST_F(TorchPickleLoaderTest, RejectsDeeplyNestedTuples) {
    // A 4 KiB stream builds a tree 4096 levels deep. Nothing recursion-based happens while parsing, but releasing the
    // tree runs the (recursive) shared_ptr<PValue> destructor once per level, so a stream this small would otherwise
    // overflow the stack at the end of parsing. The depth cap must reject it while it is still being built.
    expect_pickle_rejected(nested_tuple_pickle(4096), "nesting exceeds");
}

TEST_F(TorchPickleLoaderTest, AcceptsNestingBelowTheCap) {
    // The positive control: a state_dict nests a handful of levels (dict, value tuple, args, size tuple), so a realistic
    // depth must still parse. The root here is a deep tuple rather than a dict, so the loader reports the wrong root
    // shape -- which proves the stream was parsed to completion instead of being refused by the depth cap.
    const fs::path checkpoint = m_dir / "nested.ckpt";
    write_checkpoint(checkpoint, nested_tuple_pickle(20));
    expect_error(checkpoint, "expected the archive root to be a state_dict");
}

TEST_F(TorchPickleLoaderTest, RejectsMarkAboveStack) {
    // MARK records height 0, then `eval()` on an empty string collapses both values, so the mark now points past
    // the value stack; the following BUILD would rebuild a tuple from an iterator outside the vector.
    expect_pickle_rejected(pkl("(X"), "truncated pickle operand");
}

TEST_F(TorchPickleLoaderTest, RejectsSetItemsWithoutMark) {
    expect_pickle_rejected(pkl("}u."), "MARK underflow");
    // A mark with an odd number of values cannot pair up key/value (the target below it is a list, so the pairing
    // check fires first).
    expect_pickle_rejected(pkl("(N(Nu."), "malformed SETITEMS");
    // SETITEMS whose target is not a dict.
    expect_pickle_rejected(pkl("]N(NNu."), "not a dict");
    // A mark at height 0 leaves no target dict on the stack.
    expect_pickle_rejected(pkl("(u."), "malformed SETITEMS");
}

TEST_F(TorchPickleLoaderTest, RejectsAppendsOnNonList) {
    // APPENDS with the mark at height 0: nothing to append to.
    expect_pickle_rejected(pkl("(e."), "APPENDS without a target list");
    // APPENDS on a dict (only a list accepts APPENDS).
    expect_pickle_rejected(pkl("}(Ne."), "not a list");
}

// Every opcode stream below is written byte by byte: `"\x85e"` would make C++ read one (out of range) hex escape instead
// of TUPLE1 followed by APPENDS.
std::string byte(char op) {
    return std::string(1, op);
}

TEST_F(TorchPickleLoaderTest, RejectsSelfReferentialAppend) {
    // `] q\x00 ( h\x00 e .`: an empty list, memoized as key 0, then `h0` pushes that same list again and `e` appends it
    // to itself. The result is a one-node cycle: releasing it walks the container's children forever.
    expect_pickle_rejected(pkl(std::string("]q") + byte('\0') + "(h" + byte('\0') + "e."), "APPENDS");
    expect_pickle_rejected(pkl(std::string("]q") + byte('\0') + "(h" + byte('\0') + "h" + byte('\0') + "e."), "APPENDS");
    // `] q\x00 ( ] h\x00 h\x00 e` appends `[L1, L0, L0]` to L0: the memo hands L0 out among the appended values, and
    // the identity test refuses it.
    expect_pickle_rejected(pkl(std::string("]q") + byte('\0') + "(]h" + byte('\0') + "h" + byte('\0') + "e."),
                           "APPENDS");
    // The same shape through a tuple: `] q\x00 ( h\x00 \x85 e` appends `(L0,)` to L0 -- a child of that tuple is the
    // list itself. TUPLE1 seals L0 as the tuple's child, so the sealed-target check of APPENDS refuses the append
    // before the identity test runs (which would not match anyway: the appended value is the tuple, not L0).
    expect_pickle_rejected(pkl(std::string("]q") + byte('\0') + "(h" + byte('\0') + byte('\x85') + "e."), "APPENDS");
    // SETITEMS is the dict spelling: `} q\x00 ( ... u .` inserts the dict as its own key and/or as its own value.
    expect_pickle_rejected(pkl(std::string("}q") + byte('\0') + "(h" + byte('\0') + "h" + byte('\0') + "u."), "SETITEMS");
    expect_pickle_rejected(pkl(std::string("}q") + byte('\0') + "(h" + byte('\0') + "Nh" + byte('\0') + "u."), "SETITEMS");
    // A list that hangs off a tuple: `] q\x00 \x85 q\x01 ( h\x01 e .` -- memo 1 is the tuple `(list,)`, and appending to
    // it is refused because it is a tuple, not a list. `\x87 (TUPLE3)` supplies the list target for the next case.
    expect_pickle_rejected(pkl(std::string("]q") + byte('\0') + byte('\x85') + "q" + byte('\x01') + "(h" + byte('\x01') +
                               "e."),
                           "not a list");
}

TEST_F(TorchPickleLoaderTest, RejectsMemoMutatedNestingChain) {
    // The shape the seal is there for: one memo entry per level, each level a container that already holds the previous
    // one. `] q\x00` builds list L0; `h0 ( h0 e` then pushes L0 onto L0's own list. Written repeatedly, each step passes
    // the depth cap because the mutation of a value the memo hands out twice is measured only once.
    std::string chain = std::string("]q") + byte('\0');
    for (int k = 1; k <= 200; ++k) {
        chain += "(h";  // MARK, push the container built so far
        chain += byte('\0');
        chain += "e";   // APPENDS into it: the list grows by itself
        chain += "q";   // BINPUT: memoize the result as the next store under key 0
        chain += byte('\0');
    }
    chain += ".";
    expect_pickle_rejected(pkl(chain), "APPENDS");

    // The same chain through tuples, which is what the memo hands back when a stream nests `(child,)` per level and then
    // re-parents the inner node: the first mutation already targets a sealed value.
    std::string tuple_chain;
    for (int k = 0; k < 40; ++k) {
        tuple_chain += "](";   // list, MARK
        tuple_chain += "h";    // push the previous level
        tuple_chain += byte('0' + (k % 8));
        tuple_chain += "e";    // APPENDS
        tuple_chain += "q";
        tuple_chain += byte('0' + (k % 8));
    }
    tuple_chain += ".";
    expect_pickle_rejected(pkl(tuple_chain), "memo miss");

    // SETITEMS on a dict that is already a child of another container: `( } ( h\x00 N u .` inserts the dict into a dict
    // that the memo already returned once.
    std::string dict_chain = "(}(";
    dict_chain += "h";  // memo 0: the dict below
    dict_chain += byte('\0');
    dict_chain += "Nu.";  // SETITEMS with one key/value pair
    expect_pickle_rejected(pkl(dict_chain), "memo miss");
}

// A cycle-free but memo-mutated stream must still parse: the seal rejects a mutation of a value that already hangs off
// another container, never a plain APPENDS that repeats after the same list was filled in one step.
TEST_F(TorchPickleLoaderTest, AcceptsRepeatedAppendsOnAnUnsealedList) {
    std::string body = pkl("](");           // list, MARK
    body += "(X" + binunicode_len(1) + "a";  // MARK, key "a"
    body += "e";                            // APPENDS: ["a"]
    body += "(";                            // MARK
    body += "X" + binunicode_len(1) + "b";
    body += "e";  // APPENDS: ["a", "b"] -- the same list, still unsealed, grown twice
    body += ".";
    // The root is a list: the loader reports the wrong root shape, which proves the stream was fully parsed.
    expect_pickle_rejected(body, "expected the archive root to be a state_dict");
}

TEST_F(TorchPickleLoaderTest, AcceptsMemoSharedDagInLinearTime) {
    // A ~1.6 KiB stream describes a DAG of 2^128 paths: level 0 is a list, each further level is one more list that
    // appends the previous level twice (the memo hands the same node out under two stack slots). Any check that walks
    // the containers reachable from a value without remembering what it has visited enumerates every path, so this
    // stream used to take hours; the seal makes the walk unnecessary and parsing must stay linear in the stream size.
    constexpr int kLevels = 128;
    std::string body = pkl("");
    body += "]";                   // EMPTY_LIST: level 0
    body += "q" + byte('\0');      // BINPUT 0
    for (int level = 1; level < kLevels; ++level) {
        body += "]";                // EMPTY_LIST: the next level, which appends the previous one twice
        body += "(h" + byte('\0');  // MARK, BINGET 0, BINGET 0
        body += "h" + byte('\0');
        body += "e";                // APPENDS
        body += "q" + byte('\0');   // BINPUT 0: the new level becomes the shared node
    }
    body += ".";  // STOP

    const auto start = std::chrono::steady_clock::now();
    // The root is a list, not a state_dict: the stream was parsed to the end instead of being refused or hanging. The
    // assertion below only has to catch a lost 10^5 time regression, so the bound is generous enough for a loaded CI.
    expect_pickle_rejected(body, "expected the archive root to be a state_dict");
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
    EXPECT_LT(elapsed.count(), 1000) << "a " << body.size() << " byte memo-shared DAG took " << elapsed.count()
                                     << " ms to parse";
}

TEST_F(TorchPickleLoaderTest, RejectsReduceWithoutArguments) {
    // REDUCE with an empty stack, and with a non-global callable.
    expect_pickle_rejected(pkl("R."), "stack underflow");
    expect_pickle_rejected(pkl("N(ctorch\nx\ntR."), "non-global callable");
}

TEST_F(TorchPickleLoaderTest, RejectsBuildWithoutState) {
    // BUILD pops the state; with only the object on the stack it underflows.
    expect_pickle_rejected(pkl("(b."), "stack underflow");
}

TEST_F(TorchPickleLoaderTest, RejectsInvalidStoragePersistentId) {
    // A persistent id that is not the ("storage", class, key, location, numel) tuple.
    expect_pickle_rejected(pkl("Q."), "stack underflow");
    expect_pickle_rejected(pkl("NQ."), "unsupported persistent id");
    std::string not_storage = "(";
    not_storage += "X";
    put32(not_storage, 1);
    not_storage += "xNNNtQ.";
    expect_pickle_rejected(pkl(not_storage), "unsupported persistent id");
}

TEST_F(TorchPickleLoaderTest, RejectsMalformedRebuildArgs) {
    // A REDUCE whose callable is a plain value rather than a global: [dict, key("t"), None, None].
    expect_pickle_rejected(pkl("}(X" + binunicode_len(1) + std::string("t") + "NNR."), "non-global callable");

    // The honoured global called with the standard six-slot argument tuple, but with one slot of the wrong type. The
    // reference reader accepted the string-sized case by reading the string's (empty) item list as a shape, and
    // crashed on the string stride by indexing it -- both must now raise.
    const std::string global = "ctorch._utils\n_rebuild_tensor_v2\n";
    const auto tuple_of = [](const std::string& items) {
        return "(" + items + "t";  // MARK, items, TUPLE
    };
    const std::string two = "K" + std::string("\x02", 1);
    const std::string one = "K" + std::string("\x01", 1);
    const std::string size_ok = tuple_of(two + two);      // (2, 2)
    const std::string stride_ok = tuple_of(two + one);    // (2, 1)  -- C-contiguous
    std::string size_str = "X";
    size_str += binunicode_len(1);
    size_str += "s";
    const auto stream = [&](const std::string& size_slot, const std::string& stride_slot) {
        std::string out = pkl("}(X");
        out += binunicode_len(1);
        out += std::string("t") + global + "(";  // MARK: the REDUCE argument tuple
        out += "(";                              // MARK: the persistent id tuple
        out += "X";
        out += binunicode_len(7);
        out += "storage";
        out += "ctorch\nFloatStorage\n";
        out += "X";
        out += binunicode_len(1);
        out += "0";
        out += "X";
        out += binunicode_len(3);
        out += "cpu";
        // One byte per literal piece: `"K\x04t"` would make C++ read `\x04t` as one (out of range) escape.
        out += "K";
        out += std::string("\x04", 1);  // BININT1 4 -- the storage numel
        out += "tQ";                    // TUPLE, BINPERSID
        out += "K";
        out += std::string("\x00", 1);  // BININT1 0 -- storage_offset
        out += size_slot;
        out += stride_slot;
        out += std::string("\x89", 1);  // NEWFALSE: requires_grad
        out += "N";                    // NONE: backward_hooks
        out += "t";      // TUPLE: the args
        out += "R";      // REDUCE
        out += "u.";     // SETITEMS, STOP
        return out;
    };
    // Sanity: the shape above is a valid checkpoint, so the two negative cases below differ only in one slot's type.
    {
        const fs::path ok = m_dir / "typed.ckpt";
        write_checkpoint(ok, stream(size_ok, stride_ok), std::string(4 * sizeof(float), '\0'));
        const auto tensors = ov::pipeline::safetensors::load_torch_checkpoint(ok);
        ASSERT_EQ(tensors.size(), 1u);
        EXPECT_EQ(tensors.at("t").get_shape(), ov::Shape({2, 2}));
    }
    expect_pickle_rejected(stream(size_str, stride_ok), "size/stride must be sequences");
    expect_pickle_rejected(stream(size_ok, size_str), "size/stride must be sequences");
    // A persistent id whose slots are not (string class/key, integer numel) is refused before it is dereferenced.
    expect_pickle_rejected(pkl("(NNNNNtQ."), "unsupported persistent id");
}

// --------------------------------------------------------------- materialize geometry

TEST_F(TorchPickleLoaderTest, RejectsRankMismatch) {
    // size rank 2 with stride rank 1: the contiguous check would index the stride vector out of bounds.
    expect_pickle_rejected(TensorPickle().size({2, 2}).stride({1}).storage("FloatStorage", "0", 4).build(),
                           "size/stride rank mismatch");
    expect_pickle_rejected(TensorPickle().size({2}).stride({2, 1}).storage("FloatStorage", "0", 4).build(),
                           "size/stride rank mismatch");
}

TEST_F(TorchPickleLoaderTest, RejectsNegativeDimension) {
    expect_pickle_rejected(TensorPickle().size({-4}).stride({1}).storage("FloatStorage", "0", 4).build(),
                           "invalid tensor dimension");
}

TEST_F(TorchPickleLoaderTest, RejectsNegativeStride) {
    // A negative stride is a reversed view; it is never C-contiguous.
    expect_pickle_rejected(TensorPickle().size({4}).stride({-1}).storage("FloatStorage", "0", 4).build(),
                           "non-contiguous tensor");
}

TEST_F(TorchPickleLoaderTest, RejectsHugeDimensionOverflow) {
    // Values above 2^31 travel as LONG1 literals, so they reach the loader as positive 64-bit integers.
    // 2^33 elements on one axis needs 32 GiB: the byte span must be checked against the storage, never assumed.
    expect_pickle_rejected(
        TensorPickle().size({int64_t{1} << 33}).stride({1}).storage("FloatStorage", "0", 4).build(), "tensor needs");
    // 2^32 * 2^33 elements: an `int64_t numel` product wraps in a naive implementation; the checked one raises.
    expect_pickle_rejected(
        TensorPickle().size({int64_t{1} << 32, int64_t{1} << 33}).stride({int64_t{1} << 33, 1}).storage(
                                                                                                   "FloatStorage",
                                                                                                   "0",
                                                                                                   4)
            .build(),
        "tensor shape overflows");
    // 2^40 * 2^40 wraps to zero in 64-bit arithmetic; the product must be refused, not folded into a 0-byte tensor.
    expect_pickle_rejected(
        TensorPickle().size({int64_t{1} << 40, int64_t{1} << 40}).stride({int64_t{1} << 40, 1}).storage(
                                                                                                 "FloatStorage",
                                                                                                 "0",
                                                                                                 4)
            .build(),
        "tensor shape overflows");
}

TEST_F(TorchPickleLoaderTest, RejectsTensorBeyondStorage) {
    // numel * item_size > entry_size: refused before ov::Tensor would be allocated.
    expect_pickle_rejected(TensorPickle().size({1 << 20}).stride({1}).storage("FloatStorage", "0", 1 << 20).build(),
                           "zip entry holds only");
}

TEST_F(TorchPickleLoaderTest, RejectsStorageOffsetBeyondStorage) {
    // A valid shape that starts past the end of the storage.
    expect_pickle_rejected(
        TensorPickle().storage_offset(1 << 20).size({4}).stride({1}).storage("FloatStorage", "0", 1 << 20).build(),
        "zip entry holds only");
}

TEST_F(TorchPickleLoaderTest, RejectsNegativeStorageOffset) {
    expect_pickle_rejected(TensorPickle().storage_offset(-1).size({1}).stride({1}).storage("FloatStorage", "0", 1).build(),
                           "invalid storage offset");
}

TEST_F(TorchPickleLoaderTest, RejectsNonContiguousTensor) {
    // Transposed strides on a 2x3 tensor.
    expect_pickle_rejected(TensorPickle().size({2, 3}).stride({1, 2}).storage("FloatStorage", "0", 6).build(),
                           "non-contiguous tensor");
}

TEST_F(TorchPickleLoaderTest, RejectsUnsupportedStorageType) {
    expect_pickle_rejected(TensorPickle().size({1}).stride({1}).storage("ComplexStorage", "0", 1).build(),
                           "unsupported storage type");
}

// --------------------------------------------------------------- the archive is never executable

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
