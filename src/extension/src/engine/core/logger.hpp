// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Logger — simplified logging macros for pipeline.
// Ported from openvino.genai/src/cpp/src/logger.hpp

#pragma once
#include "engine/pipeline_export.hpp"

#include "openvino/openvino.hpp"

#include <atomic>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ov {
namespace pipeline {

inline ov::log::Level get_openvino_env_log_level() {
    const char* env = std::getenv("OPENVINO_LOG_LEVEL");
    if (!env) {
        return ov::log::Level::ERR;
    }
    try {
        std::string env_str(env);
        size_t idx = 0;
        const auto env_var_value = std::stoi(env_str, &idx);
        if (idx != env_str.size()) {
            return ov::log::Level::ERR;
        }
        return static_cast<ov::log::Level>(env_var_value);
    } catch (...) {
        return ov::log::Level::ERR;
    }
}

inline ov::log::Level get_cur_log_level() {
    static ov::log::Level cur_log_level = get_openvino_env_log_level();
    return cur_log_level;
}

// Logger must resolve to exactly ONE process-wide instance even though this header is included
// (and its inline get_instance() ODR-emitted) into multiple translation units across DSO
// boundaries -- notably pipeline_tests, which is built with CXX_VISIBILITY_PRESET=hidden /
// VISIBILITY_INLINES_HIDDEN=ON and would otherwise get its own hidden, unmerged copy of the
// get_instance() function-local static distinct from libpipeline.so's copy (any runtime
// set_log_level() call made from test code would then silently not affect logging performed
// inside the library). The explicit default-visibility attribute overrides
// -fvisibility-inlines-hidden for this specific class so the symbol stays exported/mergeable
// regardless of the including target's visibility preset.
//
// On Windows, default/hidden ELF-style visibility does not apply at all: an inline function's
// function-local static is compiled independently into EVERY binary (.exe/.dll) that includes
// this header, full stop -- there is no MSVC equivalent of "-fvisibility=default" that merges
// them across module boundaries. So the GNU attribute above cannot fix pipeline_tests.exe vs.
// libpipeline.dll there; instead get_instance() is declared out-of-line and PIPELINE_API
// (dllexport while building libpipeline, dllimport for anything that links against it), with
// its ONE definition compiled once into libpipeline (logger.cpp) -- every linker of
// libpipeline.dll then observes the same imported symbol instead of instantiating its own copy.
// The isolated pipeline_genai_pkg_worker executable never links libpipeline (deliberate process
// isolation, see doc/release-package-guide.md), so it defines PIPELINE_LOGGER_STANDALONE (see
// genai_pkg_worker.cmake) to keep the fully self-contained inline definition instead -- it does
// not need to share log state with the library, only with itself.
#if defined(__GNUC__) || defined(__clang__)
class __attribute__((visibility("default"))) Logger {
#else
class Logger {
#endif
public:
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

#if defined(_WIN32) && !defined(PIPELINE_LOGGER_STANDALONE)
    static PIPELINE_API Logger& get_instance();
#else
    static Logger& get_instance() {
        static Logger instance;
        return instance;
    }
#endif
    ~Logger() = default;

    void do_log(ov::log::Level level, const char* file, int line, const std::string& msg) {
        write_message(level, file, line, msg);
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 5, 6)))
#endif
    void
    log_format(ov::log::Level level, const char* file, int line, const char* format, ...) {
        va_list args;
        va_start(args, format);
        if (!format) {
            va_end(args);
            return;
        }
        va_list args_copy;
        va_copy(args_copy, args);
        int required = std::vsnprintf(nullptr, 0, format, args_copy);
        va_end(args_copy);
        if (required <= 0) {
            va_end(args);
            return;
        }
        std::vector<char> buffer(static_cast<size_t>(required) + 1u);
        std::vsnprintf(buffer.data(), buffer.size(), format, args);
        va_end(args);
        write_message(level, file, line, std::string(buffer.data(), static_cast<size_t>(required)));
    }

    void set_log_level(ov::log::Level level) { log_level.store(level, std::memory_order_relaxed); }

    bool should_log(ov::log::Level level) const {
        const auto current_level = log_level.load(std::memory_order_relaxed);
        return current_level != ov::log::Level::NO && level != ov::log::Level::NO && level <= current_level;
    }

private:
    Logger() { log_level.store(get_cur_log_level(), std::memory_order_relaxed); }
    std::atomic<ov::log::Level> log_level{ov::log::Level::NO};
    std::mutex log_mutex;

    void write_message(ov::log::Level level, const char* /*file*/, int /*line*/, const std::string& msg) {
        std::lock_guard<std::mutex> lock(log_mutex);
        std::ostream& out = (level == ov::log::Level::ERR) ? std::cerr : std::cout;
        switch (level) {
            case ov::log::Level::DEBUG:
                out << "[DEBUG] ";
                break;
            case ov::log::Level::INFO:
                out << "[INFO] ";
                break;
            case ov::log::Level::WARNING:
                out << "[WARNING] ";
                break;
            case ov::log::Level::ERR:
                out << "[ERROR] ";
                break;
            default:
                out << "[LOG] ";
                break;
        }
        out << msg;
        if (msg.empty() || msg.back() != '\n') {
            if (level == ov::log::Level::ERR) {
                out << std::endl;
            } else {
                out << '\n';
            }
        }
    }
};

namespace detail {

inline void log_message(ov::log::Level level, const char* file, int line, const std::string& msg) {
    Logger::get_instance().do_log(level, file, line, msg);
}

inline void log_message(ov::log::Level level, const char* file, int line, const char* msg) {
    Logger::get_instance().do_log(level, file, line, msg ? std::string(msg) : std::string());
}

// Sanitize arguments before they are forwarded to the printf-style variadic
// log_format(). Passing std::string through C varargs is undefined behaviour,
// so convert it to a C string and leave all other arguments untouched.
template <typename T>
inline decltype(auto) sanitize_log_arg(T&& value) noexcept {
    if constexpr (std::is_same_v<std::decay_t<T>, std::string>) {
        return value.c_str();
    } else {
        return std::forward<T>(value);
    }
}

template <typename... Args, typename = std::enable_if_t<(sizeof...(Args) > 0)>>
inline void log_message(ov::log::Level level, const char* file, int line, const char* format, Args&&... args) {
    Logger::get_instance().log_format(level, file, line, format, sanitize_log_arg(std::forward<Args>(args))...);
}

}  // namespace detail

#define PIPELINE_CHECK_LOG_LEVEL(LOG_LEVEL, ...)                                         \
    if (::ov::pipeline::Logger::get_instance().should_log(LOG_LEVEL)) {                  \
        ::ov::pipeline::detail::log_message(LOG_LEVEL, __FILE__, __LINE__, __VA_ARGS__); \
    }

#define PIPELINE_DEBUG(...) PIPELINE_CHECK_LOG_LEVEL(ov::log::Level::DEBUG, __VA_ARGS__)
#define PIPELINE_INFO(...) PIPELINE_CHECK_LOG_LEVEL(ov::log::Level::INFO, __VA_ARGS__)
#define PIPELINE_WARN(...) PIPELINE_CHECK_LOG_LEVEL(ov::log::Level::WARNING, __VA_ARGS__)
#define PIPELINE_ERR(...) PIPELINE_CHECK_LOG_LEVEL(ov::log::Level::ERR, __VA_ARGS__)

}  // namespace pipeline
}  // namespace ov
