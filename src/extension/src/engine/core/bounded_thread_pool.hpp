// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// BoundedThreadPool — a generic, engine-lifetime-reused, fixed-size worker
// thread pool. Used by the dependency-driven DAG execution path (parallel
// ExecutionPlan segments) to replace the previous "new std::thread per ready
// node" behavior: every submitted task still runs to completion on a single
// dedicated worker thread with no interleaving/work-stealing across tasks,
// preserving isolation for modules whose own nested inference may use
// TBB/OpenMP internally.
//
// Caveat: unlike the previous thread-per-node scheduler (where every DAG node
// always got its own dedicated OS thread), this pool caps the number of tasks
// that can run *simultaneously* at construction time. If the graph submits
// more mutually-blocking tasks at once than the pool has workers (for example
// ConcurrentQueue producer/consumer module pairs that both need to make
// progress concurrently), the pool can stall or deadlock: all workers may end
// up blocked on one side of a pair while the other side is still queued with
// no free worker to run it. Callers that know their workload contains such
// blocking producer/consumer pairs must size the pool (or the caller-facing
// `dag_scheduler_max_threads` property) to cover the maximum number of
// participants that must run at the same time. The pool is the SOLE executor
// of submitted work (no caller-thread participation), so its worker count is
// the entire concurrency budget.
//
// Exception safety: a submitted task that throws is caught inside the pool's
// worker loop and does not crash the process; the caller is responsible for
// its own error propagation (e.g. via a captured exception_ptr), since
// `submit()` is fire-and-forget with no return channel.
#pragma once
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace ov {
namespace pipeline {

class BoundedThreadPool {
public:
    explicit BoundedThreadPool(size_t max_threads);
    ~BoundedThreadPool();
    BoundedThreadPool(const BoundedThreadPool&) = delete;
    BoundedThreadPool& operator=(const BoundedThreadPool&) = delete;

    // Enqueue a task for asynchronous execution on the pool. Non-blocking.
    void submit(std::function<void()> task);

    // Number of live worker threads in the pool (fixed at construction).
    size_t thread_count() const { return m_workers.size(); }

private:
    void worker_loop();

    std::mutex m_mutex;
    std::condition_variable m_cv;
    std::queue<std::function<void()>> m_tasks;
    std::vector<std::thread> m_workers;
    bool m_stop{false};
};

namespace test_hooks {

// Forces the *next* BoundedThreadPool::submit() call (on any instance, in this process) to throw
// a BackendError instead of enqueuing its task, then auto-resets to normal behavior. Real
// submit() failures (e.g. std::bad_alloc from the internal task queue) are effectively
// impossible to trigger deterministically in a test; this hook exists solely to exercise
// submit()-failure error paths such as execute_dag_scheduler()'s fail_unreachable_subgraph()
// cascade in ModulePipelineImpl.
void force_next_bounded_thread_pool_submit_failure_for_testing();

}  // namespace test_hooks

}  // namespace pipeline
}  // namespace ov
