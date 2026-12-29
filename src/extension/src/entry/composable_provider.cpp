// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "entry/composable_provider.hpp"

#include <algorithm>

#include "entry/pipeline_runner.hpp"
#include "capabilities/module_registrar.hpp"
#include "capabilities/register_capabilities.hpp"
#include "modules/common/register_common_modules.hpp"
#include "openvino/core/except.hpp"

namespace ov {
namespace genai {
namespace pipeline {
namespace ext {

ComposablePipelineProvider::ComposablePipelineProvider(extension_sdk::IHostServices* host,
                                                       const std::vector<FamilyDescriptor>& families)
    : m_host(host),
      m_families(families) {
    for (const auto& family : m_families) {
        m_tasks.insert(family.tasks.begin(), family.tasks.end());
    }
}

std::vector<std::string> ComposablePipelineProvider::declared_tasks() const {
    return {m_tasks.begin(), m_tasks.end()};
}

std::unique_ptr<extension_sdk::IGenericRunner> ComposablePipelineProvider::create_runner(
    const std::string& task,
    const std::filesystem::path& models_path,
    const std::string& device,
    const ov::AnyMap& canonical_props) {
    OPENVINO_ASSERT(m_tasks.count(task), "task '", task, "' is not served by this extension");
    auto factory = std::make_shared<ov::pipeline::ModuleFactory>();
    ov::pipeline::register_common_modules(*factory);
    // Capabilities first: a family only plugs its model_type into them.
    ov::pipeline::ModuleRegistrar registrar(*factory);
    ov::pipeline::register_builtin_capabilities(registrar);
    for (const auto& family : m_families) {
        if (std::find(family.tasks.begin(), family.tasks.end(), task) != family.tasks.end()) {
            family.register_family(registrar);
        }
    }
    return std::make_unique<PipelineRunner>(models_path,
                                            task,
                                            device,
                                            canonical_props,
                                            *m_host,
                                            std::move(factory));
}

}  // namespace ext
}  // namespace pipeline
}  // namespace genai
}  // namespace ov
