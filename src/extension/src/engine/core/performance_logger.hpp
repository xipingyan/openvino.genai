// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Performance Logger — independent performance metrics output that bypasses OPENVINO_LOG_LEVEL.
// Performance measurements should not be affected by logging overhead, so this outputs
// directly to stdout when DUMP_PERFORMANCE=1, regardless of the log level setting.

#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace ov {
namespace pipeline {

/// Checks if DUMP_PERFORMANCE environment variable is enabled.
/// The value is read on each call so tests and callers that toggle the
/// environment variable at runtime are observed correctly.
///
/// @return true if DUMP_PERFORMANCE=1, false otherwise
inline bool is_performance_dump_enabled() {
    const char* env = std::getenv("DUMP_PERFORMANCE");
    if (!env) {
        return false;
    }
    // For simplicity, only check for "1" — consistent with existing check_env_variable usage
    return env[0] == '1' && env[1] == '\0';
}

/// Outputs performance metrics directly to stdout, bypassing the Logger system.
/// This ensures performance measurements are not affected by OPENVINO_LOG_LEVEL settings
/// or logging I/O overhead.
///
/// @param format Printf-style format string
/// @param ... Variable arguments for formatting
inline void perf_printf(const char* format, ...) {
    va_list args;
    va_start(args, format);
    // CONSOLE-ALLOWLIST: Performance metrics must bypass OPENVINO_LOG_LEVEL to avoid measurement pollution
    vprintf(format, args);
    va_end(args);
}

}  // namespace pipeline
}  // namespace ov

/// Macro for performance logging that automatically adds [PERF] prefix and newline.
/// Only outputs when DUMP_PERFORMANCE environment variable is set to "1".
///
/// Usage:
///   PIPELINE_PERF("TTFT: %.2f ms", ttft_value);
///   // Output: [PERF] TTFT: 123.45 ms
///
///   PIPELINE_PERF("Mode: %s\nDevice: %s", mode.c_str(), device.c_str());
///   // Output: [PERF] Mode: cb / multimodal
///   //         Device: CPU
#define PIPELINE_PERF(format, ...)                                             \
    do {                                                                       \
        if (::ov::pipeline::is_performance_dump_enabled()) {                   \
            ::ov::pipeline::perf_printf("[PERF] " format "\n", ##__VA_ARGS__); \
        }                                                                      \
    } while (0)
