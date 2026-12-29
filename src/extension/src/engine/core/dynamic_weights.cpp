// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "engine/core/dynamic_weights.hpp"

#include "logger.hpp"
#include "pipeline/engine/core/exceptions.hpp"

#include "engine/utils/profiler.hpp"

#include "openvino/core/except.hpp"
#include "openvino/runtime/remote_tensor.hpp"
#include "openvino/runtime/tensor.hpp"

#include <exception>
#include <string>
#include <vector>

namespace ov {
namespace pipeline {
namespace dynamic_weights {

namespace {

// A port declared OVTensor can still carry an ov::RemoteTensor at runtime (RemoteTensor
// derives from Tensor), so validate_module()'s declared-type gate cannot catch this. It is a
// module contract violation rather than a recoverable condition, hence an assert: the
// file/line it embeds survives into the message finish() re-reports.
ov::Tensor clone_tensor(const ov::Tensor& src, const IBaseModule& module, const std::string& port_name) {
    if (!src) {
        return src;
    }
    OPENVINO_ASSERT(!src.is<ov::RemoteTensor>(),
                    module.module_desc->get_module_name_and_type(),
                    "output port '",
                    port_name,
                    "' carries an ov::RemoteTensor at runtime, which the engine cannot detach from the module's "
                    "compiled model. Remove 'enable_dynamic_weights: true' from this module.");
    ov::Tensor dst(src.get_element_type(), src.get_shape());
    src.copy_to(dst);
    return dst;
}

}  // namespace

bool is_offload_safe_output_type(DataType dt) {
    switch (dt) {
        case DataType::Unknown:
        case DataType::OVRemoteTensor:
        case DataType::VecOVRemoteTensor:
        // A queue payload is consumed asynchronously by another module on another thread,
        // so it outlives run() and no deep copy taken at detach time can make it safe.
        case DataType::TbbConcurrentBoundedQueuePtr:
            return false;
        default:
            return true;
    }
}

void validate_module(const IBaseModule& module) {
    const std::string prefix = module.module_desc->get_module_name_and_type();

    // Boundary modules republish the very same ov::Any into the pipeline's output sink
    // (ModuleExecutionContext), which detach_outputs() cannot reach. They also hold no
    // weights, so per-run offload is meaningless for them.
    if (module.boundary_role() != ModuleBoundaryRole::NORMAL) {
        throw PipelineException(prefix +
                                "cannot use 'enable_dynamic_weights: true': boundary (input/output) modules publish "
                                "data directly into the pipeline output map, which the engine cannot detach from the "
                                "module's compiled model.");
    }

    const bool needs_detach = module.outputs_need_detach();
    for (const auto& [port_name, port] : module.outputs) {
        // A module that guarantees its outputs are allocated independently of its compiled model
        // (outputs_need_detach() == false) never goes through clone_tensor(), so the "can the
        // engine deep-copy this?" gate does not apply to it. Concurrent-queue ports stay rejected
        // regardless: their payload is popped and read by the peer module on another thread after
        // run() returned, which no output-ownership guarantee can cover.
        if (!needs_detach && port.dt_type != DataType::TbbConcurrentBoundedQueuePtr) {
            continue;
        }
        if (is_offload_safe_output_type(port.dt_type)) {
            continue;
        }
        throw PipelineException(prefix + "cannot use 'enable_dynamic_weights: true': output port '" + port_name +
                                "' has type '" + DataTypeConverter::toString(port.dt_type) +
                                "', which the engine cannot deep-copy before releasing the module's weights. Declare a "
                                "concrete, non-remote, non-queue output type or drop the param.");
    }

    // A module wired to a concurrent queue publishes through it: whatever run() pushes is
    // popped and read by the peer module on another thread, after run() returned. That
    // window extends past the release, and unlike a declared output port the engine cannot
    // detach the queue's contents. Gate it statically, exactly like a remote-tensor port.
    for (const auto& [port_name, port] : module.inputs) {
        if (port.dt_type != DataType::TbbConcurrentBoundedQueuePtr) {
            continue;
        }
        throw PipelineException(prefix + "cannot use 'enable_dynamic_weights: true': input port '" + port_name +
                                "' is a concurrent queue, whose payload is read by another module on another thread "
                                "after run() returned. The engine cannot detach that data before releasing the "
                                "module's weights. Drop the param.");
    }
}

void detach_outputs(IBaseModule& module) {
    // This step used to be invisible in the trace, which made its cost look like it belonged to
    // the neighbouring release_weights() scope. It is clip-sized work for some modules, so it gets
    // its own scope.
    PROFILE_ARGS(pm,
                 "dynamic_weights::detach_outputs",
                 {{"outputs_need_detach", module.outputs_need_detach() ? "true" : "false"}});
    if (!module.outputs_need_detach()) {
        // The module guarantees every published output is allocated independently of its compiled
        // model / infer request, so there is nothing to detach. Skipping the clone is the point:
        // for a clip-sized output the clone is a full extra copy taken while the module's own copy
        // is still alive, i.e. it doubles that port's footprint at the pipeline's peak.
        return;
    }
    for (auto& [port_name, port] : module.outputs) {
        if (port.data.empty()) {
            continue;
        }
        if (port.data.is<ov::Tensor>()) {
            port.data = ov::Any(clone_tensor(port.data.as<ov::Tensor>(), module, port_name));
            continue;
        }
        if (port.data.is<std::vector<ov::Tensor>>()) {
            const auto& src = port.data.as<std::vector<ov::Tensor>>();
            std::vector<ov::Tensor> cloned;
            cloned.reserve(src.size());
            for (const auto& tensor : src) {
                cloned.push_back(clone_tensor(tensor, module, port_name));
            }
            port.data = ov::Any(std::move(cloned));
        }
        // Any other payload is either a value type (ov::Any copy is already a deep copy)
        // or a handle whose lifetime is not owned by the module's compiled model.
    }
}

ScopedWeights::ScopedWeights(IBaseModule& module) : m_module(module) {
    if (!m_module.dynamic_weights_enabled()) {
        return;
    }
    m_module.ensure_weights_acquired();
    m_active = true;
}

// release_weights() is documented as non-throwing, but a contract violation must not turn
// into a lost compiled model or a second exception, so it is always contained here.
void ScopedWeights::release_best_effort() {
    try {
        m_module.release_weights_if_loaded();
    } catch (const std::exception& e) {
        PIPELINE_ERR("Module '%s': release_weights() threw (it must not): %s", m_module.get_name().c_str(), e.what());
    } catch (...) {
        PIPELINE_ERR("Module '%s': release_weights() threw an unknown exception (it must not)",
                     m_module.get_name().c_str());
    }
}

void ScopedWeights::finish() {
    if (!m_active) {
        return;
    }
    m_active = false;
    PROFILE(pm, "dynamic_weights::ScopedWeights::finish");

    // The error is carried as text rather than as an exception_ptr so the failure is
    // re-reported as a PipelineException with full module context.
    std::string detach_error;
    try {
        detach_outputs(m_module);
    } catch (const std::exception& e) {
        detach_error = e.what();
    } catch (...) {
        detach_error = "unknown exception";
    }

    // Release even when the detach failed: the module's outputs are already unusable, and
    // keeping the compiled model alive would leak exactly the memory this feature exists
    // to reclaim.
    release_best_effort();

    if (!detach_error.empty()) {
        throw PipelineException(m_module.module_desc->get_module_name_and_type() +
                                "failed to detach output tensors before releasing weights, so downstream modules "
                                "would read memory owned by the released model: " +
                                detach_error);
    }
}

ScopedWeights::~ScopedWeights() {
    if (!m_active) {
        return;  // finish() already ran on the normal path
    }
    m_active = false;

    // Only reached while an exception from run() is unwinding. Nothing may escape a
    // destructor and the in-flight exception must not be masked, so both steps only log.
    try {
        detach_outputs(m_module);
    } catch (const std::exception& e) {
        PIPELINE_ERR("Module '%s': failed to detach outputs while unwinding a failed run: %s",
                     m_module.get_name().c_str(),
                     e.what());
    } catch (...) {
        PIPELINE_ERR("Module '%s': failed to detach outputs while unwinding a failed run (unknown exception)",
                     m_module.get_name().c_str());
    }

    release_best_effort();
}

}  // namespace dynamic_weights
}  // namespace pipeline
}  // namespace ov
