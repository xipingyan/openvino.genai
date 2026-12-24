// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/core/except.hpp"

#include <any>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace ov {
namespace pipeline {

class PipelineResourceCache {
public:
    PipelineResourceCache() = default;
    ~PipelineResourceCache() = default;

    PipelineResourceCache(const PipelineResourceCache&) = delete;
    PipelineResourceCache& operator=(const PipelineResourceCache&) = delete;

    template <typename T>
    std::pair<std::shared_ptr<T>, bool> get_or_create(std::size_t cache_key,
                                                      std::function<std::shared_ptr<T>()> creator) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_cache.find(cache_key);
        if (it != m_cache.end()) {
            auto typed = std::any_cast<std::shared_ptr<T>>(&it->second);
            if (!typed) {
                OPENVINO_THROW("PipelineResourceCache: cache key collision for key ", cache_key);
            }
            return {*typed, true};
        }
        auto resource = creator();
        m_cache[cache_key] = resource;
        return {resource, false};
    }

    // Thread-safe API: all cache operations are synchronized by m_mutex.
    bool contains(std::size_t cache_key) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_cache.find(cache_key) != m_cache.end();
    }

    template <typename T>
    std::shared_ptr<T> get(std::size_t cache_key) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_cache.find(cache_key);
        if (it == m_cache.end()) {
            return nullptr;
        }

        auto typed = std::any_cast<std::shared_ptr<T>>(&it->second);
        if (!typed) {
            OPENVINO_THROW("PipelineResourceCache: cache key collision for key ", cache_key);
        }
        return *typed;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_cache.clear();
    }

private:
    mutable std::mutex m_mutex;
    std::unordered_map<std::size_t, std::any> m_cache;
};

}  // namespace pipeline
}  // namespace ov
