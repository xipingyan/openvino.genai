// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// ITT profiling support (Intel Tracing Technology for VTune)
#ifdef ENABLE_PROFILING_ITT
#include "openvino/itt.hpp"
#endif

namespace ov {
namespace pipeline {

#ifdef ENABLE_PROFILING_ITT
namespace itt {
namespace domains {
// ITT domain for the pipeline engine — all profiling spans appear under "ov::pipeline" in VTune
OV_ITT_DOMAIN(Pipeline, "ov::pipeline");
}  // namespace domains
}  // namespace itt
#endif

class Profile {
public:
    // PIPELINE_ENABLE_PROFILE=1 writes timing traces. On Linux, PIPELINE_ENABLE_PROFILE_MEM=ON
    // (also TRUE or 1, case-insensitive) additionally samples process RSS per
    // active scope and writes start/end/delta/peak values and segmented memory counters.
    // The unprefixed legacy spellings (ENABLE_PROFILE / ENABLE_PROFILE_MEM) still work but warn.
    Profile() : _active(false) {}
    Profile(const std::string& name,
            const std::vector<std::pair<std::string, std::string>>& args =
                std::vector<std::pair<std::string, std::string>>());
    ~Profile();

    // An active Profile registers its own address with the RssSampler (see profiler.cpp), so a
    // copy would leave the sampler holding a pointer that outlives, or diverges from, the scope
    // that owns the measurement. Copying is therefore forbidden. The PROFILE/PROFILE_ARGS macros
    // construct the scope in place when profiling is enabled.
    Profile(const Profile&) = delete;
    Profile& operator=(const Profile&) = delete;

    static bool enabled();

private:
    std::string _name;
    uint64_t _ts1 = 0;
    std::vector<std::pair<std::string, std::string>> _args;
    bool _active = true;
#ifdef __linux__
    friend class RssSampler;
    uint64_t _rss_start_bytes = 0;
    uint64_t _rss_peak_bytes = 0;
    uint64_t _rss_min_bytes = 0;
    bool _has_rss_start = false;
#endif

    // ITT task handle for VTune profiling
    void* _itt_handle = nullptr;
};

#define PROFILE(VAR, NAME)                                               \
    std::optional<ov::pipeline::Profile> VAR;                            \
    if (ov::pipeline::Profile::enabled()) {                              \
        VAR.emplace(NAME + std::string(":") + std::to_string(__LINE__)); \
    }
#define PROFILE_ARGS(VAR, NAME, ...)                                                \
    std::optional<ov::pipeline::Profile> VAR;                                       \
    if (ov::pipeline::Profile::enabled()) {                                         \
        VAR.emplace(NAME + std::string(":") + std::to_string(__LINE__),             \
                    std::vector<std::pair<std::string, std::string>>(__VA_ARGS__)); \
    }

}  // namespace pipeline
}  // namespace ov
