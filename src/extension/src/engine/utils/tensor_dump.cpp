// Copyright (C) 2026 Intel Corporation
//
// See tensor_dump.hpp for the on-disk format. The mirror reader used by the C++ samples
// is samples/utils/tensor_dat_loader.hpp.

#include "engine/utils/tensor_dump.hpp"

#include "engine/core/exceptions.hpp"
#include "engine/core/logger.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace ov {
namespace pipeline {
namespace tensor_dump {

namespace {

constexpr char kMagic[8] = {'O', 'V', 'P', 'I', 'P', 'E', 'D', 'T'};
constexpr uint32_t kVersion = 1u;
constexpr uint32_t kKindTensor = 1u;
constexpr uint32_t kKindTensorVector = 2u;
constexpr uint32_t kKindInt64Vector = 3u;

/// Configuration written only by configure(), read once by the lazy statics below. These are engine-internal settings
/// (not state a module or a pipeline can observe), which is why the resolved values are cached while the raw request is
/// kept separate: configure() before any dump is the only supported order, and it is what makes the resolved values
/// comparable across translation units.
std::string& configured_dump_dir() {
    static std::string dir;
    return dir;
}

std::string& configured_module_filter() {
    static std::string filter;
    return filter;
}

/// The dump directory, set once per process by configure(). Empty means dumping is disabled. A function local static
/// of a plain (non-configurable) value: the engine has no mutable global state (G10) and, in particular, reading no
/// environment variable, so a deployed extension cannot start writing tensor payloads to disk because of the ambient
/// environment. Only an explicit configure() call from the embedding application enables it.
const std::string& resolved_dump_dir() {
    static const std::string dir = [] {
        const std::string value = configured_dump_dir();
        if (value.empty()) {
            return std::string{};
        }
        std::error_code ec;
        std::filesystem::create_directories(value, ec);
        if (ec) {
            PIPELINE_WARN("tensor_dump: cannot create dump directory '%s': %s. Dumping is disabled.",
                          value.c_str(),
                          ec.message().c_str());
            return std::string{};
        }
        PIPELINE_INFO("tensor_dump: module port dumping enabled, writing to '%s'", value.c_str());
        return value;
    }();
    return dir;
}

/// Optional comma-separated module-name allow list, as given to configure(). Empty means "every module".
const std::vector<std::string>& module_filter() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> result;
        std::istringstream ss(configured_module_filter());
        std::string token;
        while (std::getline(ss, token, ',')) {
            if (!token.empty()) {
                result.push_back(token);
            }
        }
        return result;
    }();
    return names;
}

template <typename T>
void write_pod(std::ostream& os, const T& value) {
    os.write(reinterpret_cast<const char*>(&value), static_cast<std::streamsize>(sizeof(T)));
}

/// A tensor whose payload can be written as one contiguous byte range. A strided ROI view
/// is materialized into a packed copy first; ov::element::string holds std::string objects
/// and has no raw-byte representation, so it is rejected outright.
ov::Tensor packed_for_dump(const ov::Tensor& tensor) {
    const ov::element::Type& et = tensor.get_element_type();
    if (!et.is_static() || et == ov::element::string) {
        throw PipelineException("tensor_dump: unsupported element type '" + et.get_type_name() + "'");
    }
    if (tensor.is_continuous()) {
        return tensor;
    }
    ov::Tensor packed(et, tensor.get_shape());
    tensor.copy_to(packed);
    return packed;
}

void write_tensor(std::ostream& os, const ov::Tensor& tensor) {
    const ov::Tensor packed = packed_for_dump(tensor);
    const std::string et_name = packed.get_element_type().get_type_name();
    write_pod(os, static_cast<uint32_t>(et_name.size()));
    os.write(et_name.data(), static_cast<std::streamsize>(et_name.size()));

    const ov::Shape& shape = packed.get_shape();
    write_pod(os, static_cast<uint32_t>(shape.size()));
    for (const size_t dim : shape) {
        write_pod(os, static_cast<uint64_t>(dim));
    }

    const uint64_t byte_size = static_cast<uint64_t>(packed.get_byte_size());
    write_pod(os, byte_size);
    os.write(static_cast<const char*>(packed.data()), static_cast<std::streamsize>(byte_size));
}

void write_file(const std::string& file_path, uint32_t kind, const std::vector<ov::Tensor>& tensors) {
    std::ofstream os(file_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!os.is_open()) {
        throw PipelineException("tensor_dump: cannot open '" + file_path + "' for writing");
    }
    os.write(kMagic, sizeof(kMagic));
    write_pod(os, kVersion);
    write_pod(os, kind);
    write_pod(os, static_cast<uint32_t>(tensors.size()));
    write_pod(os, static_cast<uint32_t>(0));  // reserved
    for (const ov::Tensor& tensor : tensors) {
        write_tensor(os, tensor);
    }
    os.flush();
    if (!os) {
        throw PipelineException("tensor_dump: failed while writing '" + file_path + "'");
    }
}

void write_file(const std::string& file_path, const std::vector<int64_t>& values) {
    std::ofstream os(file_path, std::ios::out | std::ios::binary | std::ios::trunc);
    if (!os.is_open()) {
        throw PipelineException("tensor_dump: cannot open '" + file_path + "' for writing");
    }
    os.write(kMagic, sizeof(kMagic));
    write_pod(os, kVersion);
    write_pod(os, kKindInt64Vector);
    write_pod(os, static_cast<uint32_t>(values.size()));
    write_pod(os, static_cast<uint32_t>(0));
    for (const int64_t value : values) {
        write_pod(os, value);
    }
    os.flush();
    if (!os) {
        throw PipelineException("tensor_dump: failed while writing '" + file_path + "'");
    }
}

}  // namespace

void configure(const std::string& dump_dir, const std::string& module_filter) {
    configured_dump_dir() = dump_dir;
    configured_module_filter() = module_filter;
}

bool is_dump_enabled() {
    return !resolved_dump_dir().empty();
}

const std::string& dump_dir() {
    return resolved_dump_dir();
}

bool is_module_selected(const std::string& module_name) {
    const std::vector<std::string>& names = module_filter();
    if (names.empty()) {
        return true;
    }
    return std::find(names.begin(), names.end(), module_name) != names.end();
}

std::string port_file_path(const std::string& module_name, PortDirection direction, const std::string& port_name) {
    const char* const dir_tag = (direction == PortDirection::INPUT) ? "input" : "output";
    std::filesystem::path path(resolved_dump_dir());
    path /= module_name + "." + dir_tag + "." + port_name + ".dat";
    return path.string();
}

void dump_tensor(const ov::Tensor& tensor, const std::string& file_path) {
    write_file(file_path, kKindTensor, {tensor});
}

void dump_tensors(const std::vector<ov::Tensor>& tensors, const std::string& file_path) {
    write_file(file_path, kKindTensorVector, tensors);
}

void dump_int64_vector(const std::vector<int64_t>& values, const std::string& file_path) {
    write_file(file_path, values);
}

bool dump_any(const ov::Any& value, const std::string& file_path) {
    if (value.empty()) {
        return false;
    }
    try {
        if (value.is<ov::Tensor>()) {
            const ov::Tensor& tensor = value.as<ov::Tensor>();
            if (!tensor) {
                return false;
            }
            dump_tensor(tensor, file_path);
        } else if (value.is<std::vector<ov::Tensor>>()) {
            dump_tensors(value.as<std::vector<ov::Tensor>>(), file_path);
        } else if (value.is<std::vector<int64_t>>()) {
            dump_int64_vector(value.as<std::vector<int64_t>>(), file_path);
        } else {
            // Not a tensor payload (string, int, streamer handle, ...) — nothing to dump.
            return false;
        }
    } catch (const std::exception& e) {
        // Dumping is a debugging aid: never turn a dump problem into a pipeline failure.
        PIPELINE_WARN("tensor_dump: failed to dump '%s': %s", file_path.c_str(), e.what());
        return false;
    }
    PIPELINE_INFO("tensor_dump: wrote '%s'", file_path.c_str());
    return true;
}

}  // namespace tensor_dump
}  // namespace pipeline
}  // namespace ov
