// Copyright (C) 2026 Intel Corporation

#include "engine/utils/type_conversion.hpp"

#include "engine/core/exceptions.hpp"
#include "engine/core/logger.hpp"

#include "openvino/core/except.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <type_traits>
#include <vector>

namespace ov::pipeline::utils {

namespace {

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    std::transform(
        out.begin(), out.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

template <typename T>
std::size_t positive_integral_to_size_t(T raw, const std::string& property_name) {
    static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>, "T must be a non-bool integral type");
    OPENVINO_ASSERT(raw > 0, property_name, " must be a positive integer, got: ", static_cast<long long>(raw));
    // size_t is 64-bit on every platform this project targets (Linux/Windows x86_64); a
    // positive value that already fits in a 64-bit integral type always fits in size_t.
    return static_cast<std::size_t>(raw);
}

template <typename T>
std::int64_t nonnegative_integral_to_int64(T raw, const std::string& property_name) {
    static_assert(std::is_integral_v<T> && !std::is_same_v<T, bool>, "T must be a non-bool integral type");
    if (raw < 0) {
        throw PipelineException(property_name +
                                " must be a non-negative integer, got: " + std::to_string(static_cast<long long>(raw)));
    }
    if (static_cast<unsigned long long>(raw) >
        static_cast<unsigned long long>(std::numeric_limits<std::int64_t>::max())) {
        throw PipelineException(property_name + " is too large for a 64-bit signed integer");
    }
    return static_cast<std::int64_t>(raw);
}

}  // namespace

bool str_to_bool(const std::string& value, bool default_value) {
    if (value.empty()) {
        return default_value;
    }

    if (value == "1" || value == "true" || value == "True" || value == "TRUE" || value == "on" || value == "ON") {
        return true;
    }

    if (value == "0" || value == "false" || value == "False" || value == "FALSE" || value == "off" || value == "OFF") {
        return false;
    }

    return default_value;
}

bool any_to_bool(const ov::Any& value, const std::string& property_name) {
    if (value.is<bool>()) {
        return value.as<bool>();
    }

    if (value.is<std::string>()) {
        const std::string raw = value.as<std::string>();
        const std::string lowered = to_lower_copy(raw);
        if (lowered == "true" || lowered == "1") {
            return true;
        }
        if (lowered == "false" || lowered == "0") {
            return false;
        }

        OPENVINO_THROW(property_name, " must be a bool-like string (true/false/1/0), got: ", raw);
    }

    OPENVINO_THROW(property_name, " must be bool or string");
}

std::size_t str_to_size_t(const std::string& value, const std::string& property_name) {
    try {
        std::size_t pos = 0;
        const unsigned long long parsed = std::stoull(value, &pos);
        OPENVINO_ASSERT(
            pos == value.size(), property_name, " must be a valid non-negative integer, got: '", value, "'");
        return static_cast<std::size_t>(parsed);
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception&) {
        OPENVINO_THROW(property_name, " must be a valid non-negative integer, got: '", value, "'");
    }
}

float str_to_float(const std::string& value, const std::string& property_name) {
    size_t pos = 0;
    float parsed = 0.0f;
    try {
        parsed = std::stof(value, &pos);
    } catch (const std::exception&) {
        throw PipelineException(property_name + " must be a finite float, got: '" + value + "'");
    }
    if (pos != value.size() || !std::isfinite(parsed)) {
        throw PipelineException(property_name + " must be a finite float, got: '" + value + "'");
    }
    return parsed;
}

double str_to_double(const std::string& value, const std::string& property_name) {
    try {
        std::size_t pos = 0;
        const double parsed = std::stod(value, &pos);
        OPENVINO_ASSERT(pos == value.size(), property_name, " must be a valid number, got: '", value, "'");
        OPENVINO_ASSERT(std::isfinite(parsed), property_name, " must be a finite number, got: '", value, "'");
        return parsed;
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception&) {
        OPENVINO_THROW(property_name, " must be a valid number, got: '", value, "'");
    }
}

std::size_t any_to_positive_size_t(const ov::Any& value, const std::string& property_name) {
    if (value.is<bool>()) {
        OPENVINO_THROW(property_name, " must be a positive integer, got a bool value");
    }
    if (value.is<int>()) {
        return positive_integral_to_size_t(value.as<int>(), property_name);
    }
    if (value.is<unsigned int>()) {
        return positive_integral_to_size_t(value.as<unsigned int>(), property_name);
    }
    if (value.is<int64_t>()) {
        return positive_integral_to_size_t(value.as<int64_t>(), property_name);
    }
    if (value.is<uint64_t>()) {
        return positive_integral_to_size_t(value.as<uint64_t>(), property_name);
    }
    if (value.is<long>()) {
        return positive_integral_to_size_t(value.as<long>(), property_name);
    }
    if (value.is<unsigned long>()) {
        return positive_integral_to_size_t(value.as<unsigned long>(), property_name);
    }
    if (value.is<short>()) {
        return positive_integral_to_size_t(value.as<short>(), property_name);
    }
    if (value.is<unsigned short>()) {
        return positive_integral_to_size_t(value.as<unsigned short>(), property_name);
    }

    OPENVINO_THROW(property_name, " must be a positive integer (got a non-integer-typed value)");
}

std::int64_t any_to_nonnegative_int64(const ov::Any& value, const std::string& property_name) {
    if (value.is<int>()) {
        return nonnegative_integral_to_int64(value.as<int>(), property_name);
    }
    if (value.is<unsigned int>()) {
        return nonnegative_integral_to_int64(value.as<unsigned int>(), property_name);
    }
    if (value.is<int64_t>()) {
        return nonnegative_integral_to_int64(value.as<int64_t>(), property_name);
    }
    if (value.is<uint64_t>()) {
        return nonnegative_integral_to_int64(value.as<uint64_t>(), property_name);
    }
    if (value.is<long>()) {
        return nonnegative_integral_to_int64(value.as<long>(), property_name);
    }
    if (value.is<unsigned long>()) {
        return nonnegative_integral_to_int64(value.as<unsigned long>(), property_name);
    }
    if (value.is<short>()) {
        return nonnegative_integral_to_int64(value.as<short>(), property_name);
    }
    if (value.is<unsigned short>()) {
        return nonnegative_integral_to_int64(value.as<unsigned short>(), property_name);
    }

    throw PipelineException(property_name + " must be a non-negative integer (got a non-integer-typed value)");
}

std::vector<int64_t> tensor_to_int64_vector(const ov::Tensor& ids) {
    const size_t n = ids.get_size();
    std::vector<int64_t> out;
    if (ids.get_element_type() == ov::element::i64) {
        out.resize(n);
        std::copy_n(ids.data<const int64_t>(), n, out.begin());
    } else if (ids.get_element_type() == ov::element::i32) {
        out.resize(n);
        const int32_t* p = ids.data<const int32_t>();
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<int64_t>(p[i]);
        }
    }
    return out;
}

int64_t json_get_int64_or_warn(const nlohmann::json& node,
                               const char* key,
                               int64_t default_value,
                               const std::string& warn_context) {
    if (node.contains(key) && node[key].is_number()) {
        return node[key].get<int64_t>();
    }
    PIPELINE_WARN("%s is missing numeric key '%s', using default %lld",
                  warn_context.c_str(),
                  key,
                  static_cast<long long>(default_value));
    return default_value;
}

}  // namespace ov::pipeline::utils
