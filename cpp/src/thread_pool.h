// Minimal reusable thread pool.
//
// The Python script uses ThreadPoolExecutor for I/O-bound frame writes and
// ProcessPoolExecutor for CPU-bound perspective-warp/crop/SIFT work (separate
// processes there only to route around the GIL). C++ has no GIL, so all of
// that collapses to this one pool. `map_ordered` mirrors
// `concurrent.futures.Executor.map`'s order-preserving semantics: results
// come back in input order regardless of completion order.
#pragma once

#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

class ThreadPool {
 public:
  explicit ThreadPool(size_t num_threads = 0) {
    if (num_threads == 0) {
      num_threads = std::thread::hardware_concurrency();
      if (num_threads == 0) num_threads = 4;
    }
    workers_.reserve(num_threads);
    for (size_t i = 0; i < num_threads; ++i) {
      workers_.emplace_back([this] { worker_loop(); });
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
  }

  template <class F>
  auto submit(F&& f) -> std::future<std::invoke_result_t<F>> {
    using R = std::invoke_result_t<F>;
    auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
    std::future<R> fut = task->get_future();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      tasks_.emplace([task] { (*task)(); });
    }
    cv_.notify_one();
    return fut;
  }

  // Runs fn(items[i]) for every i across the pool, blocks until all are
  // done, and returns results in the same order as `items` (like
  // executor.map(...)), not completion order.
  template <class T, class F>
  auto map_ordered(const std::vector<T>& items, F&& fn)
      -> std::vector<std::invoke_result_t<F, const T&>> {
    using R = std::invoke_result_t<F, const T&>;
    std::vector<std::future<R>> futures;
    futures.reserve(items.size());
    for (const auto& item : items) {
      futures.push_back(submit([&fn, &item] { return fn(item); }));
    }
    std::vector<R> results;
    results.reserve(items.size());
    for (auto& f : futures) results.push_back(f.get());
    return results;
  }

  // Same as map_ordered but for side-effecting tasks with no return value.
  template <class T, class F>
  void for_each(const std::vector<T>& items, F&& fn) {
    std::vector<std::future<void>> futures;
    futures.reserve(items.size());
    for (const auto& item : items) {
      futures.push_back(submit([&fn, &item] { fn(item); }));
    }
    for (auto& f : futures) f.get();
  }

 private:
  void worker_loop() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
        if (stop_ && tasks_.empty()) return;
        task = std::move(tasks_.front());
        tasks_.pop();
      }
      task();
    }
  }

  std::vector<std::thread> workers_;
  std::queue<std::function<void()>> tasks_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool stop_ = false;
};
