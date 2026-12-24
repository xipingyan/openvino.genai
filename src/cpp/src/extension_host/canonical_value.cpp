// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "extension_host/canonical_value.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#    include <cxxabi.h>
#endif

#include "openvino/core/except.hpp"
#include "openvino/genai/dev/generic_streamer.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov {
namespace genai {
namespace detail {

namespace {

struct Context {
    bool outputs;  // false: inputs (callbacks allowed), true: outputs (re-wrap)
};

std::string type_name(const ov::Any& value) {
    const char* raw = value.type_info().name();
#if defined(__GNUC__) || defined(__clang__)
    int status = 0;
    std::unique_ptr<char, void (*)(void*)> demangled(abi::__cxa_demangle(raw, nullptr, nullptr, &status), std::free);
    if (status == 0 && demangled) {
        return demangled.get();
    }
#endif
    return raw;
}

template <typename Src, typename Dst>
bool convert_scalar(const ov::Any& value, ov::Any& out) {
    if (!value.is<Src>()) {
        return false;
    }
    out = ov::Any(static_cast<Dst>(value.as<Src>()));
    return true;
}

template <typename Src, typename Dst>
bool convert_vector(const ov::Any& value, ov::Any& out) {
    if (!value.is<std::vector<Src>>()) {
        return false;
    }
    const auto& src = value.as<std::vector<Src>>();
    std::vector<Dst> dst;
    dst.reserve(src.size());
    for (const auto& item : src) {
        dst.push_back(static_cast<Dst>(item));
    }
    out = ov::Any(std::move(dst));
    return true;
}

ov::Any canonicalize_any(const ov::Any& value, const std::string& path, const Context& ctx);

ov::AnyMap canonicalize_map(const ov::AnyMap& map, const std::string& path, const Context& ctx) {
    ov::AnyMap result;
    for (const auto& [key, item] : map) {
        const std::string item_path = path.empty() ? key : path + "." + key;
        if (ctx.outputs && (item.empty() || (item.is<ov::Tensor>() && !item.as<ov::Tensor>()))) {
            continue;  // empty value / tensor means "not produced" (e.g. streaming mode)
        }
        result.emplace(key, canonicalize_any(item, item_path, ctx));
    }
    return result;
}

ov::Any canonicalize_any(const ov::Any& value, const std::string& path, const Context& ctx) {
    ov::Any out;
    if (value.empty() || value.is<std::monostate>()) {
        return ov::Any{};
    }

    // `long` / `unsigned long` are distinct ov::Any alternatives from `long long` / `unsigned long long` (MSVC: 32 bit,
    // LP64 Unix: 64 bit). On LP64 they are the very same types as int64_t / uint64_t, which the branches below already
    // cover: skipping them there keeps every ov::Any type reachable exactly once (and the chain a few checks shorter).
    [[maybe_unused]] constexpr bool kHasDistinctLong = !std::is_same<long, int64_t>::value;
    [[maybe_unused]] constexpr bool kHasDistinctUnsignedLong = !std::is_same<unsigned long, uint64_t>::value;

    // scalars
    if (convert_scalar<bool, bool>(value, out) || convert_scalar<std::string, std::string>(value, out) ||
        convert_scalar<int64_t, int64_t>(value, out) || convert_scalar<int32_t, int64_t>(value, out) ||
        convert_scalar<int16_t, int64_t>(value, out) || convert_scalar<int8_t, int64_t>(value, out) ||
        convert_scalar<long long, int64_t>(value, out) || convert_scalar<uint64_t, uint64_t>(value, out) ||
        convert_scalar<uint32_t, uint64_t>(value, out) || convert_scalar<uint16_t, uint64_t>(value, out) ||
        convert_scalar<uint8_t, uint64_t>(value, out) || convert_scalar<unsigned long long, uint64_t>(value, out) ||
        (kHasDistinctLong && convert_scalar<long, int64_t>(value, out)) ||
        (kHasDistinctUnsignedLong && convert_scalar<unsigned long, uint64_t>(value, out)) ||
        convert_scalar<double, double>(value, out) || convert_scalar<float, double>(value, out)) {
        return out;
    }
    if (value.is<const char*>()) {
        return ov::Any(std::string(value.as<const char*>()));
    }

    // arrays
    if (convert_vector<bool, bool>(value, out) || convert_vector<std::string, std::string>(value, out) ||
        convert_vector<int64_t, int64_t>(value, out) || convert_vector<int32_t, int64_t>(value, out) ||
        convert_vector<int16_t, int64_t>(value, out) || convert_vector<int8_t, int64_t>(value, out) ||
        convert_vector<long long, int64_t>(value, out) || convert_vector<uint64_t, uint64_t>(value, out) ||
        convert_vector<uint32_t, uint64_t>(value, out) || convert_vector<uint16_t, uint64_t>(value, out) ||
        convert_vector<uint8_t, uint64_t>(value, out) ||
        convert_vector<unsigned long long, uint64_t>(value, out) || convert_vector<double, double>(value, out) ||
        (kHasDistinctLong && convert_vector<long, int64_t>(value, out)) ||
        (kHasDistinctUnsignedLong && convert_vector<unsigned long, uint64_t>(value, out)) ||
        convert_vector<float, double>(value, out)) {
        return out;
    }

    // tensors
    if (value.is<ov::Tensor>()) {
        return ov::Any(value.as<ov::Tensor>());
    }
    if (value.is<std::vector<ov::Tensor>>()) {
        return ov::Any(value.as<std::vector<ov::Tensor>>());
    }

    // nested maps
    if (value.is<ov::AnyMap>()) {
        return ov::Any(canonicalize_map(value.as<ov::AnyMap>(), path, ctx));
    }
    if (value.is<std::vector<ov::AnyMap>>()) {
        std::vector<ov::AnyMap> maps;
        size_t index = 0;
        for (const auto& map : value.as<std::vector<ov::AnyMap>>()) {
            maps.push_back(canonicalize_map(map, path + "[" + std::to_string(index++) + "]", ctx));
        }
        return ov::Any(std::move(maps));
    }

    // callbacks (inputs only)
    if (value.is<dev::GenericStreamerCallback>()) {
        OPENVINO_ASSERT(!ctx.outputs, path, ": callbacks are not allowed in outputs");
        return ov::Any(value.as<dev::GenericStreamerCallback>());
    }

    OPENVINO_THROW(path, ": unsupported type '", type_name(value), "' (not in the canonical value set)");
}

}  // namespace

ov::AnyMap canonicalize_inputs(const ov::AnyMap& value, const std::string& path) {
    return canonicalize_map(value, path, Context{false});
}

ov::AnyMap rewrap_outputs(const ov::AnyMap& value, const std::string& path) {
    return canonicalize_map(value, path, Context{true});
}

}  // namespace detail
}  // namespace genai
}  // namespace ov
