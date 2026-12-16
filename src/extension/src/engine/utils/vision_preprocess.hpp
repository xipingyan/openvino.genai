// Copyright (C) 2026 Intel Corporation

#pragma once

#include <openvino/runtime/tensor.hpp>
#include <vector>

namespace ov::pipeline {
namespace utils {

class IVideoProcessor {
public:
    virtual ~IVideoProcessor() = default;

    virtual void preprocess(const std::vector<ov::Tensor>& frames) = 0;
};

}  // namespace utils
}  // namespace ov::pipeline
