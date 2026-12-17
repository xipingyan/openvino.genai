// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "profiler.hpp"

#include "engine/core/logger.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#ifdef __linux__
#include <cstring>
#include <strings.h>
#include <unistd.h>
#endif

// Chrome-trace profiling is timestamped with the x86 TSC (__rdtsc). It is not supported on other architectures:
// there PIPELINE_ENABLE_PROFILE is ignored with a warning (ITT profiling is unaffected).
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define PIPELINE_PROFILER_TSC_SUPPORTED 1
#if defined(_WIN32) || defined(WIN32)
#include <intrin.h>
#pragma intrinsic(__rdtsc)
#else
#include <x86intrin.h>
#endif
#else
#define PIPELINE_PROFILER_TSC_SUPPORTED 0
#endif

#ifdef ENABLE_PROFILING_ITT
#include <ittnotify.h>
#endif

namespace ov {
namespace pipeline {

static inline uint64_t read_tsc() {
#if PIPELINE_PROFILER_TSC_SUPPORTED
    return __rdtsc();
#else
    return 0;
#endif
}

// The profiler's switches were originally spelled ENABLE_PROFILE / ENABLE_PROFILE_MEM, without the
// PIPELINE_ prefix every other knob in this project uses. They are now PIPELINE_ENABLE_PROFILE /
// PIPELINE_ENABLE_PROFILE_MEM. The legacy spellings keep working so that existing scripts do not
// silently lose their profiling output, but using one warns once so the caller can migrate.
static const char* getenv_with_legacy_name(const char* name, const char* legacy_name) {
    if (const char* value = std::getenv(name)) {
        return value;
    }
    const char* legacy_value = std::getenv(legacy_name);
    if (legacy_value != nullptr) {
        PIPELINE_WARN("%s is deprecated; use %s instead.", legacy_name, name);
    }
    return legacy_value;
}

struct dump_items {
    std::string name;
    std::string cat;
    std::string ph = "X";
    std::string pid = "0";
    std::string tid;
    uint64_t ts1;
    uint64_t ts2;
    std::string tts;
#ifdef __linux__
    bool has_rss = false;
    double rss_start_mb = 0;
    double rss_end_mb = 0;
    double rss_peak_mb = 0;
#endif
    std::vector<std::pair<std::string, std::string>> vecArgs;
};

#ifdef __linux__
// Only sample memory for Chrome traces when explicitly requested; time-only profiling stays cheap.
static bool chrome_trace_enabled();
static bool memory_profiling_enabled() {
    static const bool enabled = [] {
        const char* value = getenv_with_legacy_name("PIPELINE_ENABLE_PROFILE_MEM", "ENABLE_PROFILE_MEM");
        return value != nullptr &&
               (strcasecmp(value, "ON") == 0 || strcasecmp(value, "TRUE") == 0 || std::strcmp(value, "1") == 0);
    }();
    return enabled;
}

static bool read_rss_bytes(uint64_t& rss_bytes) {
    FILE* file = fopen("/proc/self/statm", "r");
    if (file == nullptr) {
        return false;
    }
    unsigned long long total_pages = 0;
    unsigned long long resident_pages = 0;
    const int read_count = fscanf(file, "%llu %llu", &total_pages, &resident_pages);
    fclose(file);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (read_count != 2 || page_size <= 0) {
        return false;
    }
    rss_bytes = resident_pages * static_cast<uint64_t>(page_size);
    return true;
}

struct RssSegment {
    uint64_t start_tsc;
    uint64_t end_tsc;
    uint64_t start_bytes;
    uint64_t end_bytes;
    uint64_t peak_bytes;
    uint64_t min_bytes;
    size_t depth;
};

// A single worker samples all active scopes. The lock protects both scope extrema and
// visible-interval summaries from concurrent updates during scope destruction.
class RssSampler {
    struct ActiveScope {
        Profile* profile;
        std::thread::id thread;
        size_t depth;
    };

    const bool m_enabled;
    std::mutex m_mutex;
    std::condition_variable m_wake;
    std::vector<ActiveScope> m_active;
    std::map<std::thread::id, size_t> m_thread_depth;
    std::vector<RssSegment> m_segments;  // One per visible interval, not one per sample.
    Profile* m_visible = nullptr;
    RssSegment m_current{};
    bool m_stopping = false;
    std::thread m_worker;

    void observe(uint64_t bytes, uint64_t timestamp) {
        for (const auto& active : m_active) {
            Profile* profile = active.profile;
            profile->_rss_peak_bytes = std::max(profile->_rss_peak_bytes, bytes);
            profile->_rss_min_bytes = std::min(profile->_rss_min_bytes, bytes);
        }
        if (m_visible) {
            m_current.end_tsc = timestamp;
            m_current.end_bytes = bytes;
            m_current.peak_bytes = std::max(m_current.peak_bytes, bytes);
            m_current.min_bytes = std::min(m_current.min_bytes, bytes);
        }
    }

    void switch_visible(uint64_t timestamp, uint64_t bytes) {
        const ActiveScope* selected = nullptr;
        for (const auto& active : m_active) {
            if (!selected || active.depth >= selected->depth) {
                selected = &active;  // Latest entry wins at equal depths.
            }
        }
        Profile* next = selected ? selected->profile : nullptr;
        if (next == m_visible) {
            return;
        }
        if (m_visible) {
            m_segments.push_back(m_current);
        }
        m_visible = next;
        if (selected) {
            m_current = {timestamp, timestamp, bytes, bytes, bytes, bytes, selected->depth};
        }
    }

    void run() {
        std::unique_lock<std::mutex> lock(m_mutex);
        while (!m_stopping) {
            if (m_active.empty()) {
                m_wake.wait(lock, [this] { return m_stopping || !m_active.empty(); });
                continue;
            }
            if (m_wake.wait_for(
                    lock, std::chrono::milliseconds(1), [this] { return m_stopping || m_active.empty(); })) {
                continue;
            }
            uint64_t rss_bytes = 0;
            if (read_rss_bytes(rss_bytes)) {
                const uint64_t timestamp = read_tsc();
                observe(rss_bytes, timestamp);
                if (!m_visible) {
                    switch_visible(timestamp, rss_bytes);
                }
            }
        }
    }

public:
    RssSampler() : m_enabled(chrome_trace_enabled() && memory_profiling_enabled()) {
        if (m_enabled) {
            m_worker = std::thread(&RssSampler::run, this);
        }
    }
    RssSampler(const RssSampler&) = delete;
    RssSampler& operator=(const RssSampler&) = delete;
    ~RssSampler() {
        if (!m_enabled) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stopping = true;
        }
        m_wake.notify_one();
        m_worker.join();
    }

    bool enabled() const { return m_enabled; }

    bool add(Profile* profile) {
        bool has_start;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            uint64_t rss_bytes = 0;
            has_start = read_rss_bytes(rss_bytes);
            profile->_ts1 = read_tsc();
            if (has_start) {
                observe(rss_bytes, profile->_ts1);
                profile->_rss_start_bytes = rss_bytes;
                profile->_rss_peak_bytes = rss_bytes;
                profile->_rss_min_bytes = rss_bytes;
                const auto thread = std::this_thread::get_id();
                m_active.push_back({profile, thread, ++m_thread_depth[thread]});
                switch_visible(profile->_ts1, rss_bytes);
            }
        }
        if (has_start) {
            m_wake.notify_one();
        }
        return has_start;
    }

    bool finish(Profile* profile, uint64_t& rss_end_bytes, uint64_t& end_tsc) {
        std::lock_guard<std::mutex> lock(m_mutex);
        const bool has_end = read_rss_bytes(rss_end_bytes);
        end_tsc = read_tsc();
        if (has_end) {
            observe(rss_end_bytes, end_tsc);
        }
        const auto it = std::find_if(m_active.begin(), m_active.end(), [profile](const ActiveScope& active) {
            return active.profile == profile;
        });
        if (it != m_active.end()) {
            if (--m_thread_depth[it->thread] == 0) {
                m_thread_depth.erase(it->thread);
            }
            m_active.erase(it);
        }
        if (has_end) {
            switch_visible(end_tsc, rss_end_bytes);
        } else if (m_visible && std::none_of(m_active.begin(), m_active.end(), [this](const ActiveScope& active) {
                       return active.profile == m_visible;
                   })) {
            // End the last measured interval; the next successful sample starts a new one.
            m_segments.push_back(m_current);
            m_visible = nullptr;
        }
        if (m_active.empty()) {
            m_wake.notify_one();
        }
        return has_end;
    }

    std::vector<RssSegment> segments() {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_segments;
    }
};
static RssSampler g_rss_sampler;
#endif

static inline std::string get_thread_id() {
    std::stringstream ss;
    ss << std::this_thread::get_id();
    return ss.str();
}

static uint64_t rdtsc_calibrate(int seconds = 1) {
    uint64_t start_ticks = read_tsc();
    std::this_thread::sleep_for(std::chrono::seconds(seconds));
    return (read_tsc() - start_ticks) / seconds;
}

// Check if Chrome-trace profiling is enabled via the PIPELINE_ENABLE_PROFILE env var
static bool chrome_trace_enabled() {
    static bool checked = false;
    static bool active = false;
    if (!checked) {
        const char* env = getenv_with_legacy_name("PIPELINE_ENABLE_PROFILE", "ENABLE_PROFILE");
        if (env && std::string(env) == "1") {
#if PIPELINE_PROFILER_TSC_SUPPORTED
            active = true;
#else
            PIPELINE_WARN("PIPELINE_ENABLE_PROFILE is only supported on x86; chrome-trace profiling is disabled.");
#endif
        }
        checked = true;
    }
    return active;
}

class ProfilerManager {
protected:
    std::vector<dump_items> _vecItems;
    std::atomic<uint64_t> tsc_ticks_per_second{0};
    std::atomic<uint64_t> tsc_ticks_base{0};
    std::mutex _mutex;
    double m_infer_time = 0;

public:
    ProfilerManager() {
        if (chrome_trace_enabled() && tsc_ticks_per_second == 0) {
            uint64_t expected = 0;
            auto tps = rdtsc_calibrate();
            tsc_ticks_per_second.compare_exchange_strong(expected, tps);
            PIPELINE_INFO("=== ProfilerManager: tsc_ticks_per_second = " + std::to_string(tsc_ticks_per_second.load()));
            tsc_ticks_base.compare_exchange_strong(expected, read_tsc());
            PIPELINE_INFO("=== ProfilerManager: tsc_ticks_base = " + std::to_string(tsc_ticks_base.load()));
        }
    }

    ProfilerManager(ProfilerManager& other) = delete;
    void operator=(const ProfilerManager&) = delete;
    ~ProfilerManager() {
        if (chrome_trace_enabled()) {
            PIPELINE_INFO("=== ProfilerManager: unconstruct...............");
            save_to_json();
            PIPELINE_INFO("Infer time: " + std::to_string(m_infer_time) + " ms");
        }
    }

    void add(const dump_items& val) {
        std::lock_guard<std::mutex> lk(_mutex);
        _vecItems.emplace_back(val);
        if (val.name.find("infer") != std::string::npos) {
            m_infer_time += (val.ts2 - val.ts1) * 1000.0 / tsc_ticks_per_second;
        }
    }

private:
    std::string tsc_to_nsec(uint64_t tsc_ticks) {
        double val = (tsc_ticks - tsc_ticks_base) * 1000000.0 / tsc_ticks_per_second;
        return std::to_string(val);
    }

    std::string tsc_to_nsec(uint64_t start, uint64_t end) {
        double val = (end - start) * 1000000.0 / tsc_ticks_per_second;
        return std::to_string(val);
    }

#ifdef __linux__
    void write_rss_counters(FILE* pf) {
        for (const auto& segment : g_rss_sampler.segments()) {
            const uint64_t level = segment.end_bytes > segment.start_bytes   ? segment.peak_bytes
                                   : segment.end_bytes < segment.start_bytes ? segment.min_bytes
                                                                             : segment.start_bytes;
            // First point is the visible block's own extreme; second resets to its actual end RSS.
            fprintf(pf,
                    ",\n{\"name\":\"Process "
                    "RSS\",\"cat\":\"memory\",\"ph\":\"C\",\"pid\":\"0\",\"ts\":%s,\"args\":{\"rss_mb\":%.6f,\"scope_"
                    "depth\":%zu}}",
                    tsc_to_nsec(segment.start_tsc).c_str(),
                    static_cast<double>(level) / 1000000.0,
                    segment.depth);
            fprintf(pf,
                    ",\n{\"name\":\"Process "
                    "RSS\",\"cat\":\"memory\",\"ph\":\"C\",\"pid\":\"0\",\"ts\":%s,\"args\":{\"rss_mb\":%.6f,\"scope_"
                    "depth\":%zu}}",
                    tsc_to_nsec(segment.end_tsc).c_str(),
                    static_cast<double>(segment.end_bytes) / 1000000.0,
                    segment.depth);
        }
    }
#endif

    void save_to_json() {
        std::string out_fn = std::string("profile_") + std::to_string(tsc_ticks_base) + ".json";
        FILE* pf = nullptr;
#ifdef _MSC_VER
        fopen_s(&pf, out_fn.c_str(), "wb");
#else
        pf = fopen(out_fn.c_str(), "wb");
#endif
        if (nullptr == pf) {
            PIPELINE_ERR("Can't fopen: " + out_fn);
            return;
        }

        // CONSOLE-ALLOWLIST: tracing log save path must always reach the console even when PIPELINE_INFO is suppressed
        // or redirected.
        printf("=== ProfilerManager: Save profile tracing log: %s\n", out_fn.c_str());

        fprintf(pf, "{\n\"schemaVersion\": 1,\n\"traceEvents\":[\n");

        for (size_t i = 0; i < _vecItems.size(); i++) {
            auto& itm = _vecItems[i];
            fprintf(pf, "{");
            fprintf(pf, "\"name\":\"%s\",", itm.name.c_str());
            fprintf(pf, "\"cat\":\"%s\",", itm.cat.c_str());
            fprintf(pf, "\"ph\":\"%s\",", itm.ph.c_str());
            fprintf(pf, "\"pid\":\"%s\",", itm.pid.c_str());
            fprintf(pf, "\"tid\":\"%s\",", itm.tid.c_str());
            fprintf(pf, "\"ts\":\"%s\",", tsc_to_nsec(itm.ts1).c_str());
            fprintf(pf, "\"dur\":\"%s\",", tsc_to_nsec(itm.ts1, itm.ts2).c_str());
            fprintf(pf, "\"args\":{");
#ifdef __linux__
            if (itm.has_rss) {
                fprintf(pf,
                        "\"rss_start_mb\":%.6f,\"rss_end_mb\":%.6f,\"rss_delta_mb\":%.6f,\"rss_peak_mb\":%.6f%s",
                        itm.rss_start_mb,
                        itm.rss_end_mb,
                        itm.rss_end_mb - itm.rss_start_mb,
                        itm.rss_peak_mb,
                        itm.vecArgs.empty() ? "" : ",");
            }
#endif
            for (size_t j = 0; j < itm.vecArgs.size(); j++) {
                fprintf(pf,
                        "\"%s\":\"%s\"%s",
                        itm.vecArgs[j].first.c_str(),
                        itm.vecArgs[j].second.c_str(),
                        j + 1 == itm.vecArgs.size() ? "" : ",");
            }
            fprintf(pf, "}}");
            fprintf(pf, "%s\n", i == _vecItems.size() - 1 ? "" : ",");
        }

#ifdef __linux__
        write_rss_counters(pf);
#endif
        fprintf(pf, "]\n}\n");
        fclose(pf);
    }
};
static ProfilerManager g_profileManage;

bool Profile::enabled() {
    static bool checked = false;
    static bool active = false;
    if (!checked) {
        if (chrome_trace_enabled()) {
            active = true;
        }
#ifdef ENABLE_PROFILING_ITT
        // When ITT is compiled in, check if VTune/ITT collector is actually attached
        // to avoid string allocation overhead when not profiling.
        // Note: This check is cached on first call. If VTune attaches after process start,
        // it won't be detected until restart.
        if (__itt_get_collection_state() == __itt_collection_init_successful) {
            active = true;
        }
#endif
        checked = true;
    }
    return active;
}

Profile::Profile(const std::string& name, const std::vector<std::pair<std::string, std::string>>& args) {
    _name = name;
    _args = args;
#ifdef __linux__
    if (chrome_trace_enabled() && g_rss_sampler.enabled()) {
        _has_rss_start = g_rss_sampler.add(this);
    } else {
        _ts1 = read_tsc();
    }
#else
    _ts1 = read_tsc();
#endif

#ifdef ENABLE_PROFILING_ITT
    // Start ITT task for VTune profiling
    _itt_handle = static_cast<void*>(openvino::itt::handle(name.c_str()));
    if (args.empty()) {
        openvino::itt::internal::taskBegin(ov::pipeline::itt::domains::Pipeline(),
                                           static_cast<openvino::itt::handle_t>(_itt_handle));
    } else {
        // If metadata exists, try to convert first value to uint64_t for ITT
        // ITT metadata only supports numeric values; non-numeric strings are skipped
        try {
            uint64_t numeric_value = std::stoull(args[0].second);
            openvino::itt::internal::taskBegin(ov::pipeline::itt::domains::Pipeline(),
                                               static_cast<openvino::itt::handle_t>(_itt_handle),
                                               args[0].first.c_str(),
                                               numeric_value);
        } catch (...) {
            // Non-numeric metadata — start task without metadata
            openvino::itt::internal::taskBegin(ov::pipeline::itt::domains::Pipeline(),
                                               static_cast<openvino::itt::handle_t>(_itt_handle));
        }
    }
#endif
}

Profile::~Profile() {
    if (!_active)
        return;

#ifdef ENABLE_PROFILING_ITT
    // End ITT task for VTune profiling
    openvino::itt::internal::taskEnd(ov::pipeline::itt::domains::Pipeline());
#endif

    // Chrome-trace profiling — only record if ENABLE_PROFILE=1 is set
    if (chrome_trace_enabled()) {
        dump_items itm;
#ifdef __linux__
        uint64_t rss_end_bytes = 0;
        const bool has_rss_end = _has_rss_start && g_rss_sampler.finish(this, rss_end_bytes, itm.ts2);
        if (!_has_rss_start) {
            itm.ts2 = read_tsc();
        }
        if (has_rss_end) {
            itm.has_rss = true;
            itm.rss_start_mb = static_cast<double>(_rss_start_bytes) / 1000000.0;
            itm.rss_end_mb = static_cast<double>(rss_end_bytes) / 1000000.0;
            itm.rss_peak_mb = static_cast<double>(_rss_peak_bytes) / 1000000.0;
        }
#else
        itm.ts2 = read_tsc();
#endif
        itm.ts1 = _ts1;
        itm.name = _name;
        itm.tid = get_thread_id();
        itm.cat = "PERF";
        itm.vecArgs = _args;
        g_profileManage.add(itm);
    }
}
}  // namespace pipeline
}  // namespace ov
