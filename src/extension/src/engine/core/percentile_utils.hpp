// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Tiny, dependency-free statistics helpers shared by anything that wants to summarize a series of
// per-iteration timing samples (e.g. LoopModule's per-tick Real-Time-Factor tracking). Kept
// header-only and engine-agnostic (no pipeline types) so it is trivially unit-testable on its own.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ov {
namespace pipeline {
namespace stats {

/// Arithmetic mean. Returns 0.0 for an empty input (callers should check emptiness first if that
/// distinction matters).
inline double average(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (const double value : values) {
        sum += value;
    }
    return sum / static_cast<double>(values.size());
}

/// Nearest-rank percentile (e.g. percentile(values, 99.0) == "P99"): sorts a copy of `values` and
/// picks the element at index ceil(p/100 * N) - 1, clamped to [0, N-1]. This is the simplest and
/// most common definition for small-to-medium sample counts and matches what most perf dashboards
/// mean by "p99" (at least 99% of samples are <= the returned value).
inline double percentile(const std::vector<double>& values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::vector<double> sorted_values = values;
    std::sort(sorted_values.begin(), sorted_values.end());
    if (std::isnan(p) || p <= 0.0) {
        return sorted_values.front();
    }
    if (p >= 100.0) {
        return sorted_values.back();
    }
    const double rank = (p / 100.0) * static_cast<double>(sorted_values.size());
    std::size_t index = static_cast<std::size_t>(std::ceil(rank)) - 1;
    index = std::min(index, sorted_values.size() - 1);
    return sorted_values[index];
}

}  // namespace stats
}  // namespace pipeline
}  // namespace ov
