// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/utils/safetensors_reader.hpp"

#include "openvino/core/except.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <vector>

namespace ov {
namespace pipeline {
namespace utils {

namespace {

ov::element::Type dtype_from_string(const std::string& dtype) {
    if (dtype == "F64") return ov::element::f64;
    if (dtype == "F32") return ov::element::f32;
    if (dtype == "F16") return ov::element::f16;
    if (dtype == "BF16") return ov::element::bf16;
    if (dtype == "I64") return ov::element::i64;
    if (dtype == "I32") return ov::element::i32;
    if (dtype == "I16") return ov::element::i16;
    if (dtype == "I8") return ov::element::i8;
    if (dtype == "U8") return ov::element::u8;
    if (dtype == "BOOL") return ov::element::boolean;
    OPENVINO_THROW("safetensors: unsupported dtype '", dtype, "'");
}

}  // namespace

std::map<std::string, ov::Tensor> read_safetensors(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    OPENVINO_ASSERT(in.good(), "safetensors: cannot open '", path.string(), "'");

    in.seekg(0, std::ios::end);
    const uint64_t file_size = static_cast<uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    OPENVINO_ASSERT(file_size >= 8, "safetensors: '", path.string(), "' is too small");

    unsigned char size_bytes[8];
    in.read(reinterpret_cast<char*>(size_bytes), 8);
    uint64_t header_size = 0;
    for (int i = 7; i >= 0; --i) {
        header_size = (header_size << 8) | size_bytes[i];
    }
    OPENVINO_ASSERT(header_size <= file_size - 8, "safetensors: '", path.string(), "' has a corrupt header size");

    std::string header_text(static_cast<size_t>(header_size), '\0');
    in.read(header_text.data(), static_cast<std::streamsize>(header_size));
    OPENVINO_ASSERT(in.good(), "safetensors: failed to read header of '", path.string(), "'");

    nlohmann::json header;
    try {
        header = nlohmann::json::parse(header_text);
    } catch (const std::exception& e) {
        OPENVINO_THROW("safetensors: invalid JSON header in '", path.string(), "': ", e.what());
    }
    OPENVINO_ASSERT(header.is_object(), "safetensors: header of '", path.string(), "' is not an object");

    const uint64_t data_size = file_size - 8 - header_size;
    std::map<std::string, ov::Tensor> tensors;
    for (const auto& [name, info] : header.items()) {
        if (name == "__metadata__") {
            continue;
        }
        const auto type = dtype_from_string(info.at("dtype").get<std::string>());
        ov::Shape shape;
        for (const auto& dim : info.at("shape")) {
            shape.push_back(dim.get<size_t>());
        }
        const auto& offsets = info.at("data_offsets");
        OPENVINO_ASSERT(offsets.is_array() && offsets.size() == 2, "safetensors: bad data_offsets for '", name, "'");
        const uint64_t begin = offsets[0].get<uint64_t>();
        const uint64_t end = offsets[1].get<uint64_t>();
        ov::Tensor tensor(type, shape);
        OPENVINO_ASSERT(begin <= end && end <= data_size && end - begin == tensor.get_byte_size(),
                        "safetensors: tensor '",
                        name,
                        "' has inconsistent data_offsets/shape in '",
                        path.string(),
                        "'");
        in.seekg(static_cast<std::streamoff>(8 + header_size + begin), std::ios::beg);
        in.read(static_cast<char*>(tensor.data()), static_cast<std::streamsize>(tensor.get_byte_size()));
        OPENVINO_ASSERT(in.good(), "safetensors: failed to read tensor '", name, "' of '", path.string(), "'");
        tensors.emplace(name, std::move(tensor));
    }
    return tensors;
}

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
