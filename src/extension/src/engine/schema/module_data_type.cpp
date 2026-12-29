// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/schema/module_data_type.hpp"

#include "openvino/core/except.hpp"

#include <string>
#include <string_view>
#include <unordered_map>

namespace ov {
namespace pipeline {

namespace {

const std::unordered_map<DataType, std::string> kDataTypeToString = {
#define OV_PIPELINE_MODULE_DATA_TYPE_MAP_ITEM(name, value) {DataType::name, #name},
    OV_PIPELINE_MODULE_DATA_TYPE_LIST(OV_PIPELINE_MODULE_DATA_TYPE_MAP_ITEM)
#undef OV_PIPELINE_MODULE_DATA_TYPE_MAP_ITEM
};

std::unordered_map<std::string, DataType> build_string_to_data_type_map() {
    std::unordered_map<std::string, DataType> map;
    for (const auto& pair : kDataTypeToString) {
        map[pair.second] = pair.first;
    }
    return map;
}

const std::unordered_map<std::string, DataType> kStringToDataType = build_string_to_data_type_map();

}  // namespace

std::string DataTypeConverter::toString(DataType type) {
    auto it = kDataTypeToString.find(type);
    OPENVINO_ASSERT(it != kDataTypeToString.end(), "Unknown DataType value: " + std::to_string(static_cast<int>(type)));
    return it->second;
}

DataType DataTypeConverter::fromString(const std::string& str) {
    std::string_view sv{str};
    const auto begin = sv.find_first_not_of(" \t\n\r");
    const auto end = sv.find_last_not_of(" \t\n\r");
    OPENVINO_ASSERT(begin != std::string_view::npos, "Unknown DataType string: <empty>");
    sv = sv.substr(begin, end - begin + 1);

    auto it = kStringToDataType.find(std::string(sv));
    OPENVINO_ASSERT(it != kStringToDataType.end(), "Unknown DataType string: " + std::string(sv));
    return it->second;
}

}  // namespace pipeline
}  // namespace ov
