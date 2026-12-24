// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ov {
namespace pipeline {

/// Per-module performance metrics collected during the last generate().
///
/// Mirrors the shape of get_outputs(): the pipeline exposes these keyed by the
/// YAML module name. init_time and run_time are always populated for every module.
struct PipelinePerfMetrics {
    /// Module create() + initialize() wall-clock time in milliseconds.
    double init_time = 0;
    /// Module run() wall-clock time in milliseconds (from the last generate()).
    double run_time = 0;

    /// Integer event counters the module reported for the last generate() (via
    /// IBaseModule::get_perf_counters()), keyed by counter name; empty when the module reports none.
    ///
    /// Purpose: timings say how long a module took, counters say WHAT it did, so callers and tests
    /// can assert on work done rather than on wall-clock time. Example: in multi-turn chat every turn
    /// replays all media of the conversation, and the media preprocess / encoder modules report
    /// "items" (media items received), "computed" (items actually processed) and "cache_hits"
    /// (items served from their per-item cache); "computed" equal to the number of NEW media of the
    /// turn proves the history was not recomputed. Counter names and meaning are defined by each
    /// module (see doc/module-guide.md); a counter that a module did not report is absent, not 0.
    ///
    /// Single-flight: the values describe the last generate() only. generate() is not re-entrant on one
    /// pipeline instance (a concurrent call is rejected, see doc/concurrency.md), so they are never a mix
    /// of two calls.
    std::map<std::string, int64_t> counters;
};

/// Insertion-ordered map keyed by YAML module name.
///
/// Unlike std::map, iteration preserves the order in which entries were first
/// inserted, so per-module metrics appear in pipeline execution order rather
/// than alphabetical order.
class PipelinePerfMetricsMap {
public:
    using value_type = std::pair<std::string, PipelinePerfMetrics>;
    using container_type = std::vector<value_type>;
    using iterator = container_type::iterator;
    using const_iterator = container_type::const_iterator;

    /// Access or insert the metrics for a module. New keys are appended,
    /// preserving insertion order.
    PipelinePerfMetrics& operator[](const std::string& key) {
        auto idx_it = m_index.find(key);
        if (idx_it != m_index.end()) {
            return m_items[idx_it->second].second;
        }
        m_index.emplace(key, m_items.size());
        m_items.emplace_back(key, PipelinePerfMetrics{});
        return m_items.back().second;
    }

    /// Look up a module by name; returns end() when absent.
    const_iterator find(const std::string& key) const {
        auto idx_it = m_index.find(key);
        if (idx_it == m_index.end()) {
            return m_items.end();
        }
        return m_items.begin() + static_cast<std::ptrdiff_t>(idx_it->second);
    }

    iterator begin() { return m_items.begin(); }
    iterator end() { return m_items.end(); }
    const_iterator begin() const { return m_items.begin(); }
    const_iterator end() const { return m_items.end(); }

    bool empty() const { return m_items.empty(); }
    std::size_t size() const { return m_items.size(); }

private:
    container_type m_items;
    std::unordered_map<std::string, std::size_t> m_index;
};

}  // namespace pipeline
}  // namespace ov
