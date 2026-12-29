// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/utils/port_type_check.hpp"

#include "pipeline/engine/core/tensor_stream.hpp"
#include "pipeline/engine/utils/genai_streamer_types.hpp"

#include "openvino/runtime/tensor.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <tbb/concurrent_queue.h>
#include <typeinfo>
#include <vector>

namespace ov {
namespace pipeline {
namespace utils {

namespace {

/// The single C++ type each DataType denotes on the wire, or nullptr when the
/// DataType has no exact runtime type to compare against (see PortTypeMatch::UNCHECKED).
///
/// SYNC RULE: every entry here must stay identical to the type the consuming
/// modules pass to ov::Any::as<T>() for that DataType. A stale entry turns a
/// working pipeline into a boundary rejection, so extend this switch in the same
/// change that adds a DataType to OV_PIPELINE_MODULE_DATA_TYPE_LIST. The switch
/// below has no `default:` label and -Wswitch is escalated to an error for it, so
/// a forgotten enumerator fails the build instead of silently degrading the port
/// to UNCHECKED (the project does not build with -Wall, hence the local pragma).
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic error "-Wswitch"
#endif
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(error : 4062)
#endif
const std::type_info* runtime_type_of(DataType type) {
    switch (type) {
        case DataType::OVTensor:
            return &typeid(ov::Tensor);
        case DataType::VecOVTensor:
            return &typeid(std::vector<ov::Tensor>);
        case DataType::String:
            return &typeid(std::string);
        case DataType::VecString:
            return &typeid(std::vector<std::string>);
        case DataType::Int:
            return &typeid(int);
        case DataType::VecInt:
            return &typeid(std::vector<int>);
        case DataType::VecVecInt:
            return &typeid(std::vector<std::vector<int>>);
        case DataType::Int64:
            return &typeid(int64_t);
        case DataType::VecInt64:
            return &typeid(std::vector<int64_t>);
        case DataType::VecVecInt64:
            return &typeid(std::vector<std::vector<int64_t>>);
        case DataType::Float:
            return &typeid(float);
        case DataType::VecFloat:
            return &typeid(std::vector<float>);
        case DataType::TbbConcurrentBoundedQueuePtr:
            return &typeid(std::shared_ptr<tbb::concurrent_bounded_queue<ov::Any>>);
        case DataType::AudioStreamerVariantPtr:
            return &typeid(std::shared_ptr<ov::pipeline::AudioStreamerVariant>);
        case DataType::StreamerVariantPtr:
            return &typeid(std::shared_ptr<ov::genai::StreamerVariant>);
        case DataType::ChatHistory:
            return nullptr;  // host type, not visible to extensions
        case DataType::GenerationConfigOverride:
            return &typeid(ov::AnyMap);
        case DataType::TensorSourcePtr:
            return &typeid(std::shared_ptr<ITensorSource>);
        case DataType::TensorSinkPtr:
            return &typeid(std::shared_ptr<ITensorSink>);
        case DataType::VideoStreamerVariantPtr:
            return &typeid(std::shared_ptr<ov::pipeline::VideoStreamerVariant>);
        // Unchecked on purpose: ov::RemoteTensor is a base class and ov::Any stores
        // the concrete derived plugin tensor, so typeid equality would reject valid
        // values. Unknown means "the YAML did not declare a type".
        case DataType::Unknown:
        case DataType::OVRemoteTensor:
        case DataType::VecOVRemoteTensor:
            return nullptr;
    }
    return nullptr;
}
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

/// Element DataType of a vector DataType, or DataType::Unknown when `type` is not
/// a vector. Used only to recognise the one-element shorthand described on
/// PortTypeMatch::ELEMENT_FOR_VECTOR; it must never widen in the other direction
/// (a vector supplied for a scalar port stays a MISMATCH).
DataType element_type_of(DataType type) {
    switch (type) {
        case DataType::VecOVTensor:
            return DataType::OVTensor;
        case DataType::VecOVRemoteTensor:
            return DataType::OVRemoteTensor;
        case DataType::VecString:
            return DataType::String;
        case DataType::VecInt:
            return DataType::Int;
        case DataType::VecInt64:
            return DataType::Int64;
        case DataType::VecFloat:
            return DataType::Float;
        case DataType::VecVecInt:
            return DataType::VecInt;
        case DataType::VecVecInt64:
            return DataType::VecInt64;
        default:
            return DataType::Unknown;
    }
}

/// Readable spelling for types that can legitimately reach the boundary but have
/// no DataType of their own. Without this, a mismatch report degrades to a raw
/// mangled typeid name ("d", "St6vectorIdSaIdEE") in exactly the situation where
/// the user most needs to understand what they passed.
const char* describe_undeclarable_type(const std::type_info& actual) {
    if (actual == typeid(bool)) {
        return "bool";
    }
    if (actual == typeid(double)) {
        return "double";
    }
    if (actual == typeid(unsigned int)) {
        return "unsigned int";
    }
    if (actual == typeid(long)) {
        return "long";
    }
    if (actual == typeid(unsigned long)) {
        return "unsigned long";
    }
    if (actual == typeid(size_t)) {
        return "size_t";
    }
    if (actual == typeid(std::vector<double>)) {
        return "std::vector<double>";
    }
    if (actual == typeid(std::vector<bool>)) {
        return "std::vector<bool>";
    }
    return nullptr;
}

}  // namespace

PortTypeMatch match_port_data_type(const ov::Any& value, DataType declared) {
    if (value.empty()) {
        return PortTypeMatch::UNCHECKED;
    }
    const std::type_info* expected = runtime_type_of(declared);
    if (expected == nullptr) {
        return PortTypeMatch::UNCHECKED;
    }
    if (value.type_info() == *expected) {
        return PortTypeMatch::MATCH;
    }
    const std::type_info* element = runtime_type_of(element_type_of(declared));
    if (element != nullptr && value.type_info() == *element) {
        return PortTypeMatch::ELEMENT_FOR_VECTOR;
    }
    return PortTypeMatch::MISMATCH;
}

std::string describe_any_type(const ov::Any& value) {
    if (value.empty()) {
        return "<empty>";
    }
    const std::type_info& actual = value.type_info();
#define OV_PIPELINE_MODULE_DATA_TYPE_DESCRIBE_ITEM(name, unused_value)     \
    {                                                                      \
        const std::type_info* candidate = runtime_type_of(DataType::name); \
        if (candidate != nullptr && *candidate == actual) {                \
            return #name;                                                  \
        }                                                                  \
    }
    OV_PIPELINE_MODULE_DATA_TYPE_LIST(OV_PIPELINE_MODULE_DATA_TYPE_DESCRIBE_ITEM)
#undef OV_PIPELINE_MODULE_DATA_TYPE_DESCRIBE_ITEM
    const char* undeclarable = describe_undeclarable_type(actual);
    return undeclarable != nullptr ? std::string(undeclarable) : std::string(actual.name());
}

}  // namespace utils
}  // namespace pipeline
}  // namespace ov
