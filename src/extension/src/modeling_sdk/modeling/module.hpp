// Copyright (C) 2026 Intel Corporation

#pragma once

#include "modeling/builder_context.hpp"
#include "modeling/visibility.hpp"
#include "modeling/weights/weight_parameter.hpp"

#include <memory>
#include <openvino/openvino.hpp>
#include <string>
#include <vector>

namespace ov {
namespace pipeline {
namespace modeling {

struct PackedRule {
    std::string match;
    std::string replace;
    int shard_id = 0;
};

struct PackedMapping {
    std::vector<PackedRule> rules;
};

class OV_PIPELINE_MODELING_API Module {
public:
    Module() = default;
    Module(std::string name, BuilderContext& ctx, Module* parent = nullptr);
    virtual ~Module() = default;

    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    Module(Module&&) = default;
    Module& operator=(Module&&) = default;

    const std::string& name() const;
    const std::string& full_path() const;

    WeightParameter& register_parameter(const std::string& name);
    WeightParameter& get_parameter(const std::string& full_name);
    void register_module(const std::string& name, Module* child);
    std::vector<std::pair<std::string, Module*>> named_modules(bool include_self = true) const;
    std::vector<std::pair<std::string, WeightParameter*>> named_parameters(bool recurse = true) const;

    BuilderContext& ctx();
    const BuilderContext& ctx() const;

    PackedMapping& packed_mapping();
    const PackedMapping& packed_mapping() const;

    void finalize_parameters();

protected:
    BuilderContext* ctx_ = nullptr;
    Module* parent_ = nullptr;
    std::string name_;
    std::string full_path_;
    std::vector<std::unique_ptr<WeightParameter>> parameters_;
    std::vector<std::pair<std::string, Module*>> children_;
    PackedMapping packed_mapping_;
};

}  // namespace modeling
}  // namespace pipeline
}  // namespace ov
