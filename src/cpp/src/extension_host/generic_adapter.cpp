// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "extension_host/generic_adapter.hpp"

#include "extension_host/canonical_value.hpp"
#include "openvino/core/except.hpp"

namespace ov {
namespace genai {
namespace detail {

ExtensionGenericAdapter::ExtensionGenericAdapter(const RouteMatch& route,
                                                 const std::filesystem::path& models_path,
                                                 const std::string& device,
                                                 const ov::AnyMap& properties)
    : m_extension(route.extension),
      m_task(route.task) {
    const auto canonical_props = canonicalize_inputs(properties, "properties");
    try {
        m_runner = m_extension->provider->create_runner(m_task, models_path, device, canonical_props);
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception& e) {
        OPENVINO_THROW("GenAI extension '", m_extension->name, "': create_runner failed: ", e.what());
    } catch (...) {
        // Anything but std::exception (a foreign exception from another runtime, an int, ...) must not cross the ABI
        // boundary into the host's callers.
        OPENVINO_THROW("GenAI extension '", m_extension->name, "': create_runner failed with an unknown exception");
    }
    OPENVINO_ASSERT(m_runner != nullptr, "GenAI extension '", m_extension->name, "': create_runner returned null");
}

ov::AnyMap ExtensionGenericAdapter::generate(const ov::AnyMap& inputs) {
    const auto canonical_inputs = canonicalize_inputs(inputs, "inputs");
    ov::AnyMap outputs;
    try {
        outputs = m_runner->generate(canonical_inputs);
    } catch (const ov::Exception&) {
        throw;
    } catch (const std::exception& e) {
        OPENVINO_THROW("GenAI extension '", m_extension->name, "': generate failed: ", e.what());
    } catch (...) {
        OPENVINO_THROW("GenAI extension '", m_extension->name, "': generate failed with an unknown exception");
    }
    return rewrap_outputs(outputs, "outputs");
}

}  // namespace detail
}  // namespace genai
}  // namespace ov
