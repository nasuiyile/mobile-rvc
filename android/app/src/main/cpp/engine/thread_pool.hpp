// Small fork-join pool for data-parallel kernels (caller thread participates).
//
// The decoder issues a few hundred short parallel loops per audio block, back to back. Workers
// therefore keep spinning for a moment after a loop instead of going to sleep: a sleeping
// thread costs a futex wake plus, on a phone, the idle-state exit and a clock ramp of its
// core, every time. A loop also never waits for a worker that has not woken up yet: tasks
// are claimed one by one, and the caller finishes whatever nobody else took.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__ANDROID__) || defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace rvc {

inline void cpu_relax() {
#if defined(__aarch64__)
  __asm__ __volatile__("isb");  // a few ns on ARM cores; `yield` is a plain nop there
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#endif
}

// Restricts a thread of this process (tid 0: the calling one) to these logical CPUs. No-op
// for an empty list or off Linux.
inline void set_thread_affinity(const std::vector<int>& cpus, int tid = 0) {
#if defined(__ANDROID__) || defined(__linux__)
  if (cpus.empty()) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  for (int c : cpus)
    if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
  sched_setaffinity(tid, sizeof(set), &set);  // fails harmlessly when the cpuset allows none of them
#else
  (void)cpus;
  (void)tid;
#endif
}

inline int current_tid() {
#if defined(__ANDROID__) || defined(__linux__)
  return static_cast<int>(syscall(SYS_gettid));
#else
  return 0;
#endif
}

// What every compute helper thread of the realtime path does first: stay on the chosen (big)
// cores, just below the audio worker in priority, under a name that shows up in `top -H`.
inline void setup_compute_thread(const std::vector<int>& affinity, const char* name) {
  set_thread_affinity(affinity);
#if defined(__ANDROID__) || defined(__linux__)
  setpriority(PRIO_PROCESS, 0, -16);
  pthread_setname_np(pthread_self(), name);
#else
  (void)name;
#endif
}

class ThreadPool {
 public:
  explicit ThreadPool(int threads, std::vector<int> affinity = {}) : affinity_(std::move(affinity)) {
    int n = std::max(1, threads) - 1;
    tids_.assign(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) workers_.emplace_back([this, i] { loop(i); });
    // the tids are part of the pool's interface: wait until the workers have reported them
    std::unique_lock<std::mutex> lk(mu_);
    started_cv_.wait(lk, [&] { return started_ == n; });
  }
  ~ThreadPool() {
    quit_.store(true);
    state_.fetch_add(1ull << 32);
    {
      std::lock_guard<std::mutex> lk(mu_);
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  int size() const { return static_cast<int>(workers_.size()) + 1; }
  // Kernel thread ids of the workers (for scheduler hints such as ADPF).
  const std::vector<int>& thread_ids() const { return tids_; }

  // Runs fn(i) for i in [0, n); returns when all are done. One caller at a time.
  void parallel_for(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    if (workers_.empty() || n == 1) {
      for (int i = 0; i < n; ++i) fn(i);
      return;
    }
    fn_.store(&fn, std::memory_order_relaxed);
    n_.store(n, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    const uint32_t g = ++gen_;
    state_.store(static_cast<uint64_t>(g) << 32);
    if (sleepers_.load() > 0) {
      {
        std::lock_guard<std::mutex> lk(mu_);  // a worker between its last check and its wait
      }
      cv_.notify_all();
    }
    run_tasks(g);
    // tasks that workers claimed are still running: they are short, so spin; then make room
    // for a worker that was preempted in the middle of one
    for (int spin = 0; done_.load(std::memory_order_acquire) < n; ++spin) {
      if (spin < 4000) cpu_relax();
      else std::this_thread::yield();
    }
  }

 private:
  // How long an idle worker spins before it sleeps. Covers the serial code between two
  // loops of one decoder run (tens of microseconds); kept short so that, when there are
  // fewer free cores than threads, an idle worker soon leaves its core to a busy one.
  static constexpr int kSpinMicros = 150;

  std::vector<std::thread> workers_;
  std::vector<int> affinity_;
  std::vector<int> tids_;
  std::mutex mu_;
  std::condition_variable cv_, started_cv_;
  int started_ = 0;
  uint32_t gen_ = 0;  // caller thread only
  // (generation << 32) | next unclaimed task: claiming a task and noticing that the loop it
  // belonged to is over are one compare-exchange, so a worker that wakes up late can never
  // run a task of a loop that has already returned.
  std::atomic<uint64_t> state_{0};
  std::atomic<const std::function<void(int)>*> fn_{nullptr};
  std::atomic<int> n_{0}, done_{0}, sleepers_{0};
  std::atomic<bool> quit_{false};

  void run_tasks(uint32_t g) {
    uint64_t s = state_.load(std::memory_order_acquire);
    for (;;) {
      if (static_cast<uint32_t>(s >> 32) != g) return;
      const int i = static_cast<int>(static_cast<uint32_t>(s));
      if (i >= n_.load(std::memory_order_relaxed)) return;
      if (!state_.compare_exchange_weak(s, s + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
      (*fn_.load(std::memory_order_relaxed))(i);
      done_.fetch_add(1, std::memory_order_release);
      s = state_.load(std::memory_order_acquire);
    }
  }

  // Returns once a loop newer than `seen` has been posted (or the pool is shutting down).
  uint32_t wait_for_job(uint32_t seen) {
    auto gen_of = [](uint64_t s) { return static_cast<uint32_t>(s >> 32); };
    std::chrono::steady_clock::time_point deadline;
    for (int spins = 1;; ++spins) {
      uint64_t s = state_.load(std::memory_order_acquire);
      if (gen_of(s) != seen) return gen_of(s);
      cpu_relax();
      if ((spins & 63) == 0) {
        auto now = std::chrono::steady_clock::now();
        if (spins == 64) deadline = now + std::chrono::microseconds(kSpinMicros);
        else if (now >= deadline) break;
      }
    }
    std::unique_lock<std::mutex> lk(mu_);
    sleepers_.fetch_add(1);
    uint64_t s;
    cv_.wait(lk, [&] { return gen_of(s = state_.load()) != seen; });
    sleepers_.fetch_sub(1);
    return gen_of(s);
  }

  void loop(int idx) {
    setup_compute_thread(affinity_, "rvc-dec");
    {
      std::lock_guard<std::mutex> lk(mu_);
      tids_[static_cast<size_t>(idx)] = current_tid();
      ++started_;
    }
    started_cv_.notify_all();
    uint32_t seen = 0;
    for (;;) {
      seen = wait_for_job(seen);
      if (quit_.load()) return;
      run_tasks(seen);
    }
  }
};

}  // namespace rvc
