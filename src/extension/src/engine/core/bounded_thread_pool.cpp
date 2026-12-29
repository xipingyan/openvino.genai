// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// BoundedThreadPool implementation — bounded worker-thread pool reused across
// the engine's lifetime. See bounded_thread_pool.hpp for the design summary.

#include "engine/core/bounded_thread_pool.hpp"

#include "pipeline/engine/core/exceptions.hpp"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <utility>

namespace ov {
namespace pipeline {

namespace {
// Guards test_hooks::force_next_bounded_thread_pool_submit_failure_for_testing(); see that
// function's declaration in bounded_thread_pool.hpp for rationale.
std::atomic<bool> g_force_next_submit_failure{false};
}  // namespace

namespace test_hooks {

void force_next_bounded_thread_pool_submit_failure_for_testing() {
    g_force_next_submit_failure.store(true, std::memory_order_release);
}

}  // namespace test_hooks

BoundedThreadPool::BoundedThreadPool(size_t max_threads) {
    const size_t count = std::max<size_t>(1, max_threads);
    m_workers.reserve(count);
    try {
        for (size_t i = 0; i < count; ++i) {
            m_workers.emplace_back([this] { worker_loop(); });
        }
    } catch (...) {
        // A mid-construction std::thread failure (e.g. resource exhaustion) would otherwise
        // leave already-started joinable workers in m_workers; their destructor calls
        // std::terminate() on a joinable thread. Stop and join everything created so far,
        // then propagate the original failure.
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_cv.notify_all();
        for (auto& worker : m_workers) {
            if (worker.joinable()) {
                worker.join();
            }
        }
        throw;
    }
}

BoundedThreadPool::~BoundedThreadPool() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_cv.notify_all();
    for (auto& worker : m_workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }
}

void BoundedThreadPool::submit(std::function<void()> task) {
    if (g_force_next_submit_failure.exchange(false, std::memory_order_acq_rel)) {
        throw ov::pipeline::BackendError("BoundedThreadPool::submit: injected failure (test_hooks)");
    }
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_tasks.push(std::move(task));
    }
    m_cv.notify_one();
}

void BoundedThreadPool::worker_loop() {
    for (;;) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_cv.wait(lock, [this] { return !m_tasks.empty() || m_stop; });
            if (m_stop && m_tasks.empty()) {
                return;
            }
            task = std::move(m_tasks.front());
            m_tasks.pop();
        }
        try {
            task();
        } catch (...) {
            // A submitted task must never let an exception escape the worker loop: that would
            // call std::terminate() from a detached-looking pool thread the caller cannot catch.
            // Callers that need error propagation must capture it themselves inside the task
            // (see execute_dag_scheduler()'s `first_error` exception_ptr pattern) — submit() is
            // fire-and-forget with no return channel of its own.
        }
    }
}

}  // namespace pipeline
}  // namespace ov
