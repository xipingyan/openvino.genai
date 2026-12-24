// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Module data type definitions — canonical public header.
// Single source of truth for data types that flow between module ports.

#pragma once

#include "openvino/runtime/tensor.hpp"

#include <functional>
#include <string>

namespace ov {
namespace pipeline {

// X-macro: single source of truth for DataType names/values.
//
// GenerationConfigOverride (36) tags the runtime 'generation_config' port of the
// generation modules. Its payload is a sparse ov::AnyMap of override keys that is
// merged onto the module's YAML/generation_config.json baseline. It replaced the
// former GenerationConfigPtr tag, whose std::shared_ptr<ov::genai::GenerationConfig>
// payload replaced the whole config and therefore silently discarded every YAML value
// the caller did not restate.
#ifndef OV_PIPELINE_MODULE_DATA_TYPE_LIST
#define OV_PIPELINE_MODULE_DATA_TYPE_LIST(X) \
    X(Unknown, 0)                            \
    X(OVTensor, 1)                           \
    X(VecOVTensor, 2)                        \
    X(OVRemoteTensor, 3)                     \
    X(VecOVRemoteTensor, 4)                  \
    X(String, 10)                            \
    X(VecString, 11)                         \
    X(Int, 20)                               \
    X(VecInt, 21)                            \
    X(VecVecInt, 22)                         \
    X(Int64, 23)                             \
    X(VecInt64, 24)                          \
    X(VecVecInt64, 25)                       \
    X(Float, 30)                             \
    X(VecFloat, 31)                          \
    X(TbbConcurrentBoundedQueuePtr, 32)      \
    X(AudioStreamerVariantPtr, 33)           \
    X(StreamerVariantPtr, 34)                \
    X(ChatHistory, 35)                       \
    X(GenerationConfigOverride, 36)          \
    X(TensorSourcePtr, 37)                   \
    X(TensorSinkPtr, 38)                     \
    X(VideoStreamerVariantPtr, 39)
#endif

enum class DataType : int {
#define OV_PIPELINE_MODULE_DATA_TYPE_ENUM_ITEM(name, value) name = value,
    OV_PIPELINE_MODULE_DATA_TYPE_LIST(OV_PIPELINE_MODULE_DATA_TYPE_ENUM_ITEM)
#undef OV_PIPELINE_MODULE_DATA_TYPE_ENUM_ITEM
};

struct DataTypeConverter {
    static std::string toString(DataType type);
    static DataType fromString(const std::string& str);
};

inline std::string to_string(DataType type) {
    return DataTypeConverter::toString(type);
}

inline DataType data_type_from_string(const std::string& str) {
    return DataTypeConverter::fromString(str);
}

}  // namespace pipeline
}  // namespace ov
