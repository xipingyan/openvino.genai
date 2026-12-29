// Copyright (C) 2026 Intel Corporation
//

#pragma once

#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/infer_request.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace ov {
namespace pipeline {

struct ModelIOEntry {
    std::string name;
    ov::PartialShape shape;
    ov::element::Type element_type;
};

struct ModelIOSpec {
    std::vector<ModelIOEntry> inputs;
    std::vector<ModelIOEntry> outputs;
};

class IModelBackend {
public:
    virtual ~IModelBackend() = default;

    virtual std::string backend_type() const = 0;
    virtual std::shared_ptr<ov::Model> build_model() = 0;
    virtual void compile(const std::string& device, const ov::AnyMap& properties = {}) = 0;
    virtual ov::InferRequest create_infer_request() = 0;
    virtual ModelIOSpec get_io_spec() const = 0;
    virtual void load_weights(const std::filesystem::path& path) = 0;
};

}  // namespace pipeline
}  // namespace ov
