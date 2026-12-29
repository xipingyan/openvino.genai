// Copyright (C) 2026 Intel Corporation

#pragma once

#include "modeling/visibility.hpp"

#include <openvino/openvino.hpp>
#include <string>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {
namespace weights {

class OV_PIPELINE_MODELING_API WeightSource {
public:
    virtual ~WeightSource() = default;

    virtual std::vector<std::string> keys() const = 0;
    virtual bool has(const std::string& name) const = 0;
    virtual const ov::Tensor& get_tensor(const std::string& name) const = 0;

    // Optional memory-management hooks for streaming/large-weight sources.
    // Default implementation is no-op.
    virtual void release_tensor(const std::string& name) { (void)name; }

    virtual void release_all_cached_tensors() {}
};

}  // namespace weights
}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
