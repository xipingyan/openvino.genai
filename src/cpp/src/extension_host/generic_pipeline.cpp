// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/genai/dev/generic_pipeline.hpp"

#include "extension_host/generic_adapter.hpp"

namespace ov {
namespace genai {
namespace dev {

class GenericPipeline::Impl {
public:
    Impl(const std::string& task,
         const std::filesystem::path& models_path,
         const std::string& device,
         const ov::AnyMap& properties)
        : m_adapter(detail::ExtensionRegistry::instance().resolve(task, models_path),
                    models_path,
                    device,
                    properties) {}

    detail::ExtensionGenericAdapter m_adapter;
};

GenericPipeline::GenericPipeline(const std::string& task_type,
                                 const std::filesystem::path& models_path,
                                 const std::string& device,
                                 const ov::AnyMap& properties)
    : m_impl(std::make_shared<Impl>(task_type, models_path, device, properties)) {}

GenericPipeline::GenericPipeline(const std::filesystem::path& models_path,
                                 const std::string& device,
                                 const ov::AnyMap& properties)
    : m_impl(std::make_shared<Impl>(std::string{}, models_path, device, properties)) {}

GenericPipeline::~GenericPipeline() = default;

std::string GenericPipeline::task_type() const {
    return m_impl->m_adapter.task();
}

ov::AnyMap GenericPipeline::generate(const ov::AnyMap& inputs) {
    return m_impl->m_adapter.generate(inputs);
}

}  // namespace dev
}  // namespace genai
}  // namespace ov
