// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

#include "openvino/core/any.hpp"
#include "openvino/genai/streamer_base.hpp"
#include "openvino/genai/visibility.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace genai {

/**
 * @brief Streaming callback of GenericPipeline made only of standard types.
 *
 * `chunk` is a canonical AnyMap. Payload keys are defined by the pipeline's task (for example video generation sends
 * `{"video": ov::Tensor}` per chunk and `{"end": true}` at the end). Returning StreamingStatus::STOP or CANCEL asks the
 * pipeline to terminate. The callback is only valid during generate().
 */
using GenericStreamerCallback = std::function<StreamingStatus(const ov::AnyMap& chunk)>;

/**
 * @brief Task agnostic pipeline served by an extension registered with ov::genai::add_extension().
 *
 * Inputs and outputs of generate() are restricted to the canonical value set: monostate, bool, int64_t, uint64_t,
 * double, std::string, ov::Tensor, std::vector<ov::Tensor>, vectors of bool/int64_t/uint64_t/double/std::string,
 * ov::AnyMap, std::vector<ov::AnyMap> and (inputs only) GenericStreamerCallback. Narrow integers and float are
 * normalized to int64_t / double.
 */
class OPENVINO_GENAI_EXPORTS GenericPipeline {
public:
    /**
     * @brief Creates a pipeline for an explicitly named task.
     * @param task_type Task name declared by a registered extension.
     * @param models_path Model directory understood by the extension.
     * @param device Device name, for example "GPU".
     * @param properties Extension specific properties.
     */
    GenericPipeline(const std::string& task_type,
                    const std::filesystem::path& models_path,
                    const std::string& device,
                    const ov::AnyMap& properties = {});

    /** @brief Creates a pipeline; the task is chosen by the registered extensions from the content of models_path. */
    GenericPipeline(const std::filesystem::path& models_path,
                    const std::string& device,
                    const ov::AnyMap& properties = {});

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    GenericPipeline(const std::string& task_type,
                    const std::filesystem::path& models_path,
                    const std::string& device,
                    Properties&&... properties)
        : GenericPipeline(task_type, models_path, device, ov::AnyMap{std::forward<Properties>(properties)...}) {}

    template <typename... Properties,
              typename std::enable_if<ov::util::StringAny<Properties...>::value, bool>::type = true>
    GenericPipeline(const std::filesystem::path& models_path,
                    const std::string& device,
                    Properties&&... properties)
        : GenericPipeline(models_path, device, ov::AnyMap{std::forward<Properties>(properties)...}) {}

    ~GenericPipeline();

    /** @brief Task name chosen for this pipeline. */
    std::string task_type() const;

    /** @brief Runs the pipeline. Throws ov::Exception for non canonical inputs or extension failures. */
    ov::AnyMap generate(const ov::AnyMap& inputs);

    template <typename... Properties>
    ov::util::EnableIfAllStringAny<ov::AnyMap, Properties...> generate(Properties&&... properties) {
        return generate(ov::AnyMap{std::forward<Properties>(properties)...});
    }

private:
    class Impl;
    std::shared_ptr<Impl> m_impl;
};

}  // namespace genai
}  // namespace ov
