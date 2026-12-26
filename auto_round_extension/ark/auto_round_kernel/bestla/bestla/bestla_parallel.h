//  Copyright (c) 2023 Intel Corporation
//
//  Licensed under the Apache License, Version 2.0 (the "License");
//  you may not use this file except in compliance with the License.
//  You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
//  Unless required by applicable law or agreed to in writing, software
//  distributed under the License is distributed on an "AS IS" BASIS,
//  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//  See the License for the specific language governing permissions and
//  limitations under the License.
#pragma once
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <thread>
#include <vector>
#if BTLA_OPENMP
#include <omp.h>
#endif
#ifndef _WIN32
#include <sched.h>
#endif
#include <immintrin.h>
#include "bestla_utils.h"
#include "bestla_device.h"
#include <mutex>

namespace bestla {
namespace parallel {

using thread_func = std::function<void(int tid)>;

class IThreading {
 public:
  explicit IThreading(bool supportPE) : isSupportPE(supportPE) {}

  // equal to "for(int i=begin1;i<end1;i+=step1)"
  void parallel_for_collapse(const int& begin1, const int& end1, const int& step1,
                             const std::function<void(int)>& func) {
    assert(end1 >= begin1 && step1 > 0);
    parallel_for([&](int tidx) {
      const int length = (end1 - begin1 + step1 - 1) / step1;
      const int block_size = length / mThreadNum;
      const int block_remain = length % mThreadNum;
      const int offset = std::min(tidx, block_remain) + tidx * block_size;
      for (int i = begin1 + offset * step1; i < begin1 + (offset + block_size + (tidx < block_remain)) * step1;
           i += step1)
        func(i);
    });
  }

  // equal to "for(int i=begin1;i<end1;i+=step1)for(int j=begin2;i<end2;i+=step2)"
  void parallel_for_collapse(const int& begin1, const int& end1, const int& step1, const int& begin2, const int& end2,
                             const int& step2, const std::function<void(int, int)>& func) {
    assert(end1 >= begin1 && step1 > 0 && end2 >= begin2 && step2 > 0);
    parallel_for([&](int tidx) {
      const int length1 = (end1 - begin1 + step1 - 1) / step1;
      const int length2 = (end2 - begin2 + step2 - 1) / step2;
      const int block_size = (length1 * length2) / mThreadNum;
      const int block_remain = (length1 * length2) % mThreadNum;
      const int offset = std::min(tidx, block_remain) + tidx * block_size;
      for (int i = offset; i < offset + block_size + (tidx < block_remain); ++i)
        func(begin1 + (i / length2) * step1, begin2 + (i % length2) * step2);
    });
  }
  virtual void parallel_for(const thread_func& func) = 0;
  virtual inline void sync(int tidx, int idx = 0) = 0;
  virtual int num_threads() const { return mThreadNum; };
  virtual int is_support_PE() const { return isSupportPE; };
  virtual void set_threads(int nthreads, bool _hyper = false) = 0;
  virtual std::pair<float, float> get_PEtime() const { return {0.0f, 0.0f}; };
  // NUMA node (OS id) that thread tidx is bound to. Returns 0 for single-node or
  // implementations that do not track per-thread NUMA placement. A nonzero return
  // is only meaningful when the backend actually confines each worker to a node
  // (bestla pinning, or confined OMP binding); otherwise it must stay 0 so
  // set_numa keeps the safe single-node path.
  virtual int get_thread_numa_node(int tidx) const { (void)(tidx); return 0; };
  // Enable deterministic NUMA-aware placement of the workers (one core per tid,
  // interleaved across nodes) and return true when the host has >1 node. Only the
  // OpenMP backend implements it; a backend that returns false leaves the NUMA-TP
  // callers on their single-node fallback.
  virtual bool enable_numa_binding(int nthreads) { (void)nthreads; return false; };

 protected:
  int mThreadNum = 1;
  const bool isSupportPE = false;
};
struct Config {
  size_t size_ = 0;
  size_t step_ = 1;
  int kernel_id_ = -1;
};
struct ThreadInfo {
  int group_idx_;
  int thread_idx_;
};
struct ThreadRange {
  size_t loc_ = 0;
  size_t size_ = 0;
  ThreadInfo info_;
};

using tr_thread_func = std::function<void(const ThreadRange&)>;

class IGroupThreading {
 public:
  // virtual void parallel_for(const gthread_func& func, const int _kernel_id = -1) = 0;
  virtual inline void sync(int tidx, int idx = 0) = 0;
  virtual int num_threads() const { return num_threads_; };
  virtual void set_threads(const device::CpuRange& _thread_group) = 0;

 protected:
  std::vector<std::vector<int>> thread_groups_;
  int num_groups_ = 0;
  int num_threads_ = 0;
};

#if BTLA_OPENMP

class OMPThreading : public IThreading {
 public:
  explicit OMPThreading() : IThreading(false) {
    GetCPUDevice();
    // Adopt the team size the process already configured instead of forcing
    // one: omp_get_max_threads() already reflects OMP_NUM_THREADS, the
    // thread's affinity mask, AND any torch.set_num_threads() call. Forcing
    // get_actual_usable_cores() here used to silently re-tune every OpenMP
    // operator (torch's attention / layernorm included) when ARK first ran.
    mThreadNum = omp_get_max_threads();
    if (mThreadNum < 1) mThreadNum = _cd->get_actual_usable_cores();
    omp_set_num_threads(mThreadNum);
  }

  void parallel_for(const thread_func& func) override {
    if (mThreadNum > 1) {
      // If a bigger team than the one NUMA binding was probed for appears
      // (e.g. torch.set_num_threads raised after prepare), the recorded
      // tid->node map no longer describes the live threads. Disable NUMA
      // binding and restore the master's mask so get_thread_numa_node falls
      // back to its conservative single-node answer and the TP callers fall
      // back to the single-node kernel, instead of sharding with a stale map.
      if (numa_enabled_ && mThreadNum > numa_num_threads_) disable_numa_binding();
#pragma omp parallel num_threads(mThreadNum)
      {
        int tidx = omp_get_thread_num();
        if (numa_enabled_) pin_worker_once(tidx);  // no-op after the first region
        func(tidx);
        (void)(tidx);
        (void)(0);
      }
    } else {
      func(0);
      void(0);
    }
  }
  virtual void set_threads(int nthreads, bool _hyper) override {
    if (nthreads == 0) {
      nthreads = device::CpuDevice::getInstance()->getCores();
    }
    mThreadNum = nthreads;
    omp_set_num_threads(nthreads);
  }

  // NUMA-aware placement on the *shared* OpenMP pool (used by the NUMA-TP
  // int4 WOQ path). Reusing the pool that torch / bestla already own means
  // zero extra OS threads and no busy-wait, so NUMA-TP cannot starve the
  // non-GEMM operators (attention / layernorm / lm_head) that run on the same
  // pool. The thread count is the pool's own (OMP_NUM_THREADS /
  // torch.set_num_threads) — this function never changes it, so enabling TP
  // does not perturb the rest of the model.
  //
  // Each worker (tid > 0) is pinned ONCE to a deterministic core picked
  // round-robin across NUMA nodes; the resulting per-tid node map is recorded
  // during a probe region and is stable across later parallel regions (the
  // scheduler and the packed B shards must agree on it).
  //
  // The master (tid 0) needs its own core too when the team fills every core:
  // with n == #cores the workers take n-1 cores and an unpinned master would
  // collide with one of them (measured at 66 threads: master landed on a
  // pinned worker's core). When there is at least one spare core it stays
  // unconfined, because pinning the calling thread makes any thread libgomp
  // creates later inherit a single-core mask (pthreads inherit the creator's
  // affinity). The pre-binding mask is saved so disable_numa_binding can undo
  // it.
  bool enable_numa_binding(int nthreads) override {
#ifdef _WIN32
    (void)nthreads;
    return false;
#else
    auto* cd = device::CpuDevice::getInstance();
    if (cd->numa_node_count() <= 1) return false;
    // On the shared OpenMP pool the pool size is owned by OMP_NUM_THREADS /
    // torch.set_num_threads; `nthreads` is only a hint and is deliberately not
    // applied here (changing it would silently re-tune every other operator in
    // the process). The map always describes the pool we actually have.
    (void)nthreads;
    int n = mThreadNum;
    if (numa_enabled_ && numa_num_threads_ == n) return true;
    if (n < 2) return false;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return false;
    // Allowed cores grouped by OS node id, then round-robin interleaved so a
    // team of n threads spreads evenly over the nodes.
    std::map<int, std::vector<int>> by_node;
    for (int c = 0; c < CPU_SETSIZE; c++) {
      if (!CPU_ISSET(c, &mask)) continue;
      by_node[cd->numa_node_of_core(c)].push_back(c);
    }
    std::vector<int> order;
    for (size_t i = 0;; i++) {
      bool any = false;
      for (auto& kv : by_node) {
        if (i < kv.second.size()) {
          order.push_back(kv.second[i]);
          any = true;
        }
      }
      if (!any) break;
    }
    if ((int)order.size() < n) return false;
    if (by_node.size() <= 1) return false;  // all allowed cores on one node
    numa_cores_ = order;
    numa_num_threads_ = n;
    saved_master_mask_ = mask;
    numa_enabled_ = true;
    numa_thread_nodes_.assign(n, 0);
    // Probe: create the full team and record the node each tid actually landed
    // on. The master is still unconfined here so the workers spawned during
    // this region inherit the full mask; workers pin themselves to their
    // deterministic core on first entry.
    std::vector<int> placed(n, 0);
#pragma omp parallel num_threads(n)
    {
      int t = omp_get_thread_num();
      if (t > 0) pin_worker_once(t);
      placed[t] = cd->numa_node_of_core(sched_getcpu());
    }
    // Full occupancy (team == allowed cores): give the master its own core,
    // otherwise it collides with a pinned worker. With a spare core left over
    // leave the master unconfined (see above).
    if ((int)order.size() <= n) {
      cpu_set_t m;
      CPU_ZERO(&m);
      CPU_SET(numa_cores_[0], &m);
      if (sched_setaffinity(0, sizeof(m), &m) == 0) placed[0] = cd->numa_node_of_core(numa_cores_[0]);
    }
    numa_thread_nodes_ = placed;
    return true;
#endif
  }

  // Undo enable_numa_binding: drop the recorded map (so get_thread_numa_node
  // falls back to the conservative affinity-based answer and the TP callers fall
  // back to the single-node kernel) and restore the master's original mask (so
  // a later, larger OpenMP team does not inherit a single-core mask). Workers
  // keep their pinning, which is harmless.
  void disable_numa_binding() {
#ifndef _WIN32
    if (numa_enabled_) sched_setaffinity(0, sizeof(saved_master_mask_), &saved_master_mask_);
#endif
    numa_enabled_ = false;
    numa_thread_nodes_.clear();
  }

  // Pin a worker thread once (keyed by owning pool + tid) to its deterministic
  // core. Thread-local so later parallel regions are a no-op; the master
  // (tid 0) is never pinned (see enable_numa_binding).
  void pin_worker_once(int tidx) {
#ifndef _WIN32
    if (!numa_enabled_ || tidx <= 0 || tidx >= (int)numa_cores_.size()) return;
    static thread_local const OMPThreading* tl_owner = nullptr;
    static thread_local int tl_tid = -1;
    if (tl_owner == this && tl_tid == tidx) return;
    cpu_set_t m;
    CPU_ZERO(&m);
    CPU_SET(numa_cores_[tidx], &m);
    if (sched_setaffinity(0, sizeof(m), &m) == 0) {
      tl_owner = this;
      tl_tid = tidx;
    }
#endif
  }
  virtual inline void sync(int tidx, int idx = 0) override {
    (void)(tidx);
    (void)(idx);
#pragma omp barrier
    (void)(0);  // make msvc happy with c++20
  }

  // NUMA node (OS id) for thread tidx. When NUMA binding is enabled this is the
  // map recorded by enable_numa_binding's probe (what the scheduler must use so
  // it agrees with the packed B-shard segmentation). Otherwise it falls back to
  // the affinity of the calling thread: report the OS node when every core in
  // the mask belongs to ONE node (confined process, e.g. numactl --cpunodebind);
  // when the mask spans several nodes the placement is decided by libgomp at
  // region entry and cannot be recovered, so report 0 and keep the safe
  // single-node path.
  int get_thread_numa_node(int tidx) const override {
    if (numa_enabled_ && tidx >= 0 && tidx < (int)numa_thread_nodes_.size())
      return numa_thread_nodes_[tidx];
    (void)(tidx);
#ifdef _WIN32
    return 0;
#else
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return 0;
    auto* cd = device::CpuDevice::getInstance();
    int node = -1;
    for (int core = 0; core < CPU_SETSIZE; core++) {
      if (!CPU_ISSET(core, &mask)) continue;
      int cn = cd->numa_node_of_core(core);  // OS node id of that core
      if (node == -1) {
        node = cn;
      } else if (node != cn) {
        return 0;  // mask spans multiple nodes -> unconfined -> single-node fallback
      }
    }
    return node < 0 ? 0 : node;
#endif
  }

 private:
  bool numa_enabled_ = false;
  int numa_num_threads_ = 0;
  std::vector<int> numa_cores_;         // interleaved core order, indexed by tid
  std::vector<int> numa_thread_nodes_;  // recorded OS node per tid
#ifndef _WIN32
  cpu_set_t saved_master_mask_{};       // master's mask before NUMA binding
#endif
};

#endif

class StdThreading : public IThreading {
 public:
  using Timer_T = utils::timer<utils::microseconds>;
  explicit StdThreading() : IThreading(true) {
    cr = nullptr;
    memset(func_, 0, sizeof(func_));
    memset(flag, 0, sizeof(flag));
    stop = true;
    time_per_p = -1.f;
    time_per_e = -1.f;
  }

  void parallel_for(const thread_func& func) override {
    time_per_p = 0;
    time_per_e = 0;
    Timer_T tm;
    if (mThreadNum > 1) {
      running.store(mThreadNum - 1);
      for (int i = 0; i < 10; i++) flag[i].store(mThreadNum);
      if (cr->mHybrid) {
        int64_t time_p = 0, time_e = 0;

        for (size_t i = 0; i < mThreadNum - 1; i++) func_[i] = &func;
        thread_time[0] = 0;
        tm.start();
        func(0);
        thread_time[0] += int(tm.stop());
        while (true) {
          if (running.load() == 0)
            break;
          else
            std::this_thread::yield();
        }
        for (int i = 0; i < mThreadNum; i++)
          if (i >= cr->P_core_num && i < cr->P_core_num + cr->E_core_num)
            time_e += thread_time[i];
          else
            time_p += thread_time[i];
        time_per_p = (time_p) / (1.0f * (mThreadNum - cr->E_core_num));
        time_per_e = (time_e) / (1.0f * cr->E_core_num);
        // printf("%d %d %f %f\n", time_p, time_e, time_per_p, time_per_e);
      } else {
        for (size_t i = 0; i < mThreadNum - 1; i++) {
          func_[i] = &func;
        }
        func(0);
        while (true) {
          if (running.load() == 0)
            break;
          else
            std::this_thread::yield();
        }
      }
    } else {
      func(0);
    }
  }

  void set_threads(int nthreads, bool _hyper) override {
    if (nthreads == 0) {
      nthreads = device::CpuDevice::getInstance()->getCores();
    }
    if (nthreads != mThreadNum) {
      stop_threads();
      mThreadNum = nthreads;  // reset BEFORE create_threads so thread_cores_ has correct size
      cr = &device::CpuRuntime::getInstance(nthreads);
      create_threads();
    }
  }

  inline void sync(int tidx, int idx = 0) override {
    if (mThreadNum > 1) {
      flag[idx]--;
      if (cr->mHybrid) {
        Timer_T tm;
        tm.start();
        while (true) {
          if (flag[idx].load() == 0)
            break;
          else
            std::this_thread::yield();
        }
        thread_time[tidx] -= int(tm.stop());
      } else {
        while (true) {
          if (flag[idx].load() == 0)
            break;
          else
            std::this_thread::yield();
        }
      }
    }
  }

  std::pair<float, float> get_PEtime() const override { return {time_per_p, time_per_e}; };

  int get_thread_numa_node(int tidx) const override {
    if (tidx < 0 || tidx >= static_cast<int>(thread_cores_.size())) return 0;
    return device::CpuDevice::getInstance()->numa_node_of_core(thread_cores_[tidx]);
  }

  ~StdThreading() { stop_threads(); }

 private:
  void stop_threads() {
    stop = 1;
    for (int i = 0; i < mThreadNum - 1; i++) thdset[i].join();
    thdset.clear();
  }
  void create_threads() {
    thdset.resize(mThreadNum - 1);
    stop = 0;
    GetCPUDevice();
    std::vector<int> core_order;
    if (_cd->isHybrid()) {
      core_order.resize(_cd->getThreads());
      memcpy(reinterpret_cast<void*>(core_order.data()), reinterpret_cast<void*>(_cd->getPCores()),
             _cd->getPcoreNum() * sizeof(int));
      memcpy(reinterpret_cast<void*>(core_order.data() + _cd->getPcoreNum()), reinterpret_cast<void*>(_cd->getECores()),
             _cd->getEcoreNum() * sizeof(int));
      memcpy(reinterpret_cast<void*>(core_order.data() + _cd->getPcoreNum() + _cd->getEcoreNum()),
             reinterpret_cast<void*>(_cd->getSMTCores()), _cd->getSMTcoreNum() * sizeof(int));
    } else {
      core_order.resize(_cd->getCores() * 2);  // *2 for SMT
      if (_cd->isClient()) {
        for (int i = 0; i < _cd->getCores(); i++) {
          core_order[i] = 2 * i;
          core_order[i + _cd->getCores()] = 2 * i + 1;
        }
      } else {
        for (int i = 0; i < _cd->getCores() * 2; i++) core_order[i] = i;
      }
    }
    // Record the core each thread is bound to (thread tidx -> core_order[tidx])
    // so the scheduler can map threads to NUMA nodes.
    thread_cores_.assign(core_order.begin(), core_order.begin() + mThreadNum);
    // Master thread only: core_bond(pid 0) would narrow the WHOLE process to one
    // CPU, collapsing the workers we are about to spawn and any host-side work.
    _cd->core_bond_self(core_order[0]);
    if (cr->mHybrid) {
      thread_time.resize(mThreadNum);
      for (size_t i = 0; i < mThreadNum - 1; i++) {
        thdset[i] = std::thread(
            [&](int tidx, int core_id) {
              _cd->core_bond(core_id);
              Timer_T tm;
              while (true) {
                if (stop) break;
                if (func_[tidx] != nullptr) {
                  thread_time[tidx + 1] = 0;
                  tm.start();
                  (*func_[tidx])(tidx + 1);
                  func_[tidx] = nullptr;
                  thread_time[tidx + 1] += int(tm.stop());
                  running.fetch_sub(1);
                } else {
                  std::this_thread::yield();
                }
              }
            },
            int(i), core_order[i + 1]);
      }
    } else
      for (size_t i = 0; i < mThreadNum - 1; i++) {
        thdset[i] = std::thread(
            [&](int tidx, int core_id) {
              _cd->core_bond(core_id);
              while (true) {
                if (stop) break;
                if (func_[tidx] != nullptr) {
                  (*func_[tidx])(tidx + 1);
                  func_[tidx] = nullptr;
                  running--;
                } else {
                  std::this_thread::yield();
                }
              }
            },
            int(i), core_order[i + 1]);
      }
  }
  device::CpuRuntime* cr;
  std::atomic_int64_t running;
  std::atomic_int64_t flag[64];
  const thread_func* func_[1024];
  bool stop;
  std::vector<std::thread> thdset;
  std::vector<int64_t> thread_time;
  std::vector<int> thread_cores_;  // thread_cores_[tidx] = logical core bound to thread tidx
  float time_per_p, time_per_e;
};
#if 0
class GroupScheduler {
 public:
  void schedule(const Config& config, float*) {
    cfg_ = config;
    g_range_ = {0, cfg_.size};
    n_group_ = _th->group_threads_.size();
    if (n_group_ == 1) {
      group_range_[0].loc = 0;
      group_range_[0].size = cfg_.size;
    } else {
      size_t loc = 0;
      int off = 0;
      for (size_t i = 0; i < n_group_; i++) {
        group_off_[i] = off;
        off += _th->group_threads_[i];
        group_range_[i].loc = loc;
        size_t size = cfg_.size * _th->pe[i];
        size = utils::padto(size, cfg_.step);
        size = utils::remainsize(loc, cfg_.size, size);
        if (i == n_group_ - 1) {
          size = cfg_.size - loc;
        }
        group_range_[i].size = size;
        loc += size;
      }
    }

    for (size_t i = 0; i < n_group_; i++) {
      size_t loc = group_range_[i].loc;
      size_t size = group_range_[i].size;
      size_t off = group_off_[i];
      int nt = _th->group_threads_[i];
      size_t avg_size = utils::padto(size / nt, cfg_.step);
      for (size_t j = 0; j < nt; j++) {
        auto rsize = utils::remainsize(loc, group_range_[i].loc + size, avg_size);
        if (j == nt - 1) {
          rsize = group_range_[i].loc + size - loc;
        }
        threads_range_[off + j] = ThreadRange{loc, rsize};
        loc += rsize;
      }
    }
  }

  inline ThreadRange get_range(const GroupThread& gt) {
    return threads_range_[group_off_[gt.group_idx_] + gt.thread_idx_];
  }

  Config cfg_;
  static int constexpr MAX_GROUP = 8;
  static int constexpr MAX_THREADS = 256;
  ThreadRange group_range_[MAX_GROUP], threads_range_[MAX_THREADS];
  int group_off_[MAX_GROUP]{0};
  int n_group_ = 0;
  ThreadRange g_range_{0};
};
#endif
class StdGroupThreading : public IGroupThreading {
 public:
  using Timer_T = utils::timer<utils::microseconds>;
  StdGroupThreading() {
    memset(func_, 0, sizeof(func_));
    memset(flag, 0, sizeof(flag));
    stop = true;
  }
  ~StdGroupThreading() { stop_threads(); }
  Config cfg_;
  std::vector<ThreadRange> group_range_, threads_range_;
  std::vector<int> group_off_;
  void schedule(const Config& config) {
    cfg_ = config;
    bool bdynamic = (config.kernel_id_ >= 0 && config.kernel_id_ < MAX_KERNELS);
    if (num_groups_ == 1) {
      group_range_[0].loc_ = 0;
      group_range_[0].size_ = cfg_.size_;
    } else {
      size_t loc = 0;
      for (size_t i = 0; i < num_groups_; i++) {
        group_range_[i].loc_ = loc;
        float ratio = bdynamic ? group_kernelperf_[config.kernel_id_][i] : 1.f / num_groups_;
        size_t size = cfg_.size_ * ratio;
        size = utils::padto(size, cfg_.step_);
        size = utils::remainsize(loc, cfg_.size_, size);
        if (i == num_groups_ - 1) {
          size = cfg_.size_ - loc;
        }
        group_range_[i].size_ = size;
        loc += size;
      }
    }

    for (size_t i = 0; i < num_groups_; i++) {
      size_t loc = group_range_[i].loc_;
      size_t size = group_range_[i].size_;
      size_t off = group_off_[i];
      int nt = group_threads_[i];
      size_t avg_size = utils::padto(size / nt, cfg_.step_);
      for (size_t j = 0; j < nt; j++) {
        auto rsize = utils::remainsize(loc, group_range_[i].loc_ + size, avg_size);
        if (j == nt - 1) {
          rsize = group_range_[i].loc_ + size - loc;
        }
        threads_range_[off + j] = ThreadRange{loc, rsize};
        loc += rsize;
      }
    }
  }

  inline ThreadRange get_range(const ThreadInfo& ti) {
    auto tr = threads_range_[group_off_[ti.group_idx_] + ti.thread_idx_];
    tr.info_ = ti;
    return tr;
  }

  void parallel_for(const Config& config, const tr_thread_func& func) {
    Timer_T tm;
    profiling_ = profile_flag_ && (num_groups_ > 1) && (iter_ % update_iter_ == 0);
    schedule(config);
    if (thread_pool_.size() == 0) {
      func(ThreadRange{0, cfg_.size_});
    } else {
      running.store(thread_pool_.size());
      int64_t time_p = 0, time_e = 0;
      for (size_t i = 0; i < thread_pool_.size(); i++) func_[i] = &func;
      this_thread_time_ = 0;
      if (profiling_) tm.start();
      func(get_range(this_info_));
      if (profiling_) this_thread_time_ += int(tm.stop());
      while (true) {
        if (running.load() == 0)
          break;
        else
          std::this_thread::yield();
      }
    }
    iter_++;
    if (profiling_) {
      update_performance(config.kernel_id_);
    }
  }

  void update_performance(const int _kernel_id) {
    if (_kernel_id < 0 || _kernel_id >= MAX_KERNELS) {
      return;
    }
    std::fill(group_time_.begin(), group_time_.end(), 0);
    group_time_[this_info_.group_idx_] = this_thread_time_;
    for (size_t i = 0; i < thread_time_.size(); i++) {
      group_time_[thread_info_[i].group_idx_] = std::max(group_time_[thread_info_[i].group_idx_], thread_time_[i]);
    }
    float sum = 0;
    float eps = 1e-9;
    for (size_t i = 0; i < group_time_.size(); i++) {
      sum += group_kernelperf_[_kernel_id][i] / (group_time_[i] + eps);
    }
    sum = 1.f / sum;
    float constexpr filter = 0.7f;
    for (size_t i = 0; i < group_time_.size(); i++) {
      auto new_perf = group_kernelperf_[_kernel_id][i] / (group_time_[i] + eps) * sum;
      // printf("Group %d, from %f to %f\n", i, group_kernelperf_[_kernel_id][i], new_perf);
      group_kernelperf_[_kernel_id][i] = new_perf * filter + (1 - filter) * group_kernelperf_[_kernel_id][i];
    }
  }

  void set_threads(const device::CpuRange& _crange) override {
    stop_threads();
    cpu_range_ = _crange;
    thread_groups_ = cpu_range_.get_groups();
    num_groups_ = thread_groups_.size();
    this_core_ = thread_groups_[0][0];
    num_threads_ = 0;
    for (size_t i = 0; i < num_groups_; i++) {
      for (size_t j = 0; j < thread_groups_[i].size(); j++) {
        num_threads_++;
      }
    }
    create_threads();
  }

  void enable_profiling(int update_iter = 1) {
    update_iter_ = update_iter;
    profile_flag_ = true;
  }

  void disable_profiling() { profile_flag_ = false; }

  inline void sync(int tidx, int idx = 0) override {
    if (thread_pool_.size()) {
      flag[idx].fetch_add(-1);
      Timer_T tm;
      if (profiling_) tm.start();
      while (true) {
        if (flag[idx].load() == 0)
          break;
        else
          std::this_thread::yield();
      }
      if (profiling_) thread_time_[tidx] -= int(tm.stop());
    }
  }

  void stop_threads() {
    stop = true;
    for (int i = 0; i < thread_pool_.size(); i++) thread_pool_[i].join();
  }

  void create_threads() {
    stop = false;
    iter_ = 0;
    thread_pool_.clear();
    // Master thread only — see StdThreading::create_threads for why the pid-0
    // form must not be used here.
    cpu_range_.core_bond_self(this_core_);
    auto sub_thread_func = [&](int tidx, int core_id) {
      cpu_range_.core_bond(core_id);
      Timer_T tm;
      while (true) {
        if (func_[tidx] != nullptr) {
          if (profiling_) {
            thread_time_[tidx] = 0;
            tm.start();
          }
          (*func_[tidx])(get_range(thread_info_[tidx]));
          if (profiling_) {
            thread_time_[tidx] += int(tm.stop());
          }
          func_[tidx] = nullptr;
          running--;
        } else {
          std::this_thread::yield();
        }
        if (stop) break;
      }
    };
    for (size_t i = 0; i < MAX_KERNELS; i++) {
      group_kernelperf_[i].resize(num_groups_);
      std::fill(group_kernelperf_[i].begin(), group_kernelperf_[i].end(), 1.f / num_groups_);
    }
    group_threads_.resize(num_groups_, 1);
    group_time_.resize(num_groups_, 0);
    group_off_.resize(num_groups_);
    group_range_.resize(num_groups_);
    group_thread_idx_ = thread_groups_;
    this_info_.group_idx_ = 0;
    this_info_.thread_idx_ = 0;
    threads_range_.resize(num_threads_);
    if (num_threads_ > 1) {
      thread_pool_.resize(num_threads_ - 1);
      thread_time_.resize(num_threads_ - 1);
      thread_info_.resize(num_threads_ - 1);
      int a = 0;
      int off = 0;
      for (size_t i = 0; i < num_groups_; i++) {
        group_off_[i] = off;
        off += thread_groups_[i].size();
        group_threads_[i] = thread_groups_[i].size();
        for (size_t j = 0; j < thread_groups_[i].size(); j++) {
          group_thread_idx_[i][j] = a;
          if (thread_groups_[i][j] == this_core_) {
            group_thread_idx_[i][j] = -1;
            continue;
          }
          thread_info_[a] = ThreadInfo{(int)i, (int)j};
          thread_pool_[a] = std::thread(sub_thread_func, a, thread_groups_[i][j]);
          a++;
        }
      }
    }
  }
  std::atomic_int64_t running;
  std::atomic_int64_t flag[64];
  const tr_thread_func* func_[1024];
  volatile bool stop;
  volatile bool profiling_ = false;
  bool profile_flag_ = false;
  std::vector<std::vector<int>> group_thread_idx_;
  std::vector<std::thread> thread_pool_;
  std::vector<ThreadInfo> thread_info_;
  ThreadInfo this_info_;
  int this_core_;
  std::vector<int64_t> thread_time_, group_time_;
  int64_t this_thread_time_;
  uint32_t iter_ = 0, update_iter_ = 1;
  device::CpuRange cpu_range_;
  std::vector<int> group_threads_;
  static int constexpr MAX_KERNELS = 256;
  std::vector<float> group_kernelperf_[256];
};

class SingleThread : public IThreading {
 public:
  SingleThread() : IThreading(false) { mThreadNum = 1; }

  void set_threads(int nthreads, bool _hyper) override {
    assert(0);
    (void)(nthreads);
  }

  inline void parallel_for(const thread_func& func) override { func(0); }

  inline void sync(int tidx, int idx = 0) override {
    (void)(tidx);
    (void)(idx);
  }
};

struct Config2D {
  int threads;
  int size[2];
  int step[2];
  int offset[2];
};
struct ThreadProblem2D {
  int tid;
  int tidx[2];
  int loc[2];
  int size[2];
  bool valid;
  void print() {
    printf("Thread %d indice:(%d,%d)\n", tid, tidx[0], tidx[1]);
    printf("Thread location:(%d,%d)\n", loc[0], loc[1]);
    printf("Thread problem size:(%d,%d)\n", size[0], size[1]);
  }
};
class Scheduler2D {
 public:
  Scheduler2D() = default;
  Scheduler2D(const Config2D& config) { update(config); }
  using ThreadProblem = ThreadProblem2D;

  virtual void getIndex(ThreadProblem& problem) const {
    if (problem.tid >= mThdValid) {
      problem.size[0] = 0;
      problem.size[1] = 0;
      problem.valid = false;
      return;
    }
    auto& tid = problem.tid;
    problem.tidx[1] = tid % mThdPerRow;
    problem.tidx[0] = tid / mThdPerRow;
    problem.loc[0] = problem.tidx[0] * mThdSize[0];
    problem.loc[1] = problem.tidx[1] * mThdSize[1];
    problem.size[0] = utils::remainsize(problem.loc[0], mSize[0], mThdSize[0]);
    problem.size[1] = utils::remainsize(problem.loc[1], mSize[1], mThdSize[1]);
    problem.loc[0] += moffset[0];
    problem.loc[1] += moffset[1];
    problem.valid = true;
  }

  virtual void update(const Config2D& config) {
    mThdCount = config.threads;
    for (size_t i = 0; i < 2; i++) {
      mSize[i] = config.size[i];
      mStep[i] = config.step[i];
      moffset[i] = config.offset[i];
    }
    schedule();
  }

  constexpr static BTLA_ISA gemm_ISA() { return BTLA_ISA::NoSIMD; }

  void print() {
    printf("Thread Block:(%d,%d)\n", mThdSize[0], mThdSize[1]);
    printf("Thread in use:%d of %d, Nx%d\n", mThdValid, mThdCount, mThdPerRow);
  }

  constexpr int* thread_size() { return mThdSize; }

 protected:
  void set(const int* thdsize, const int* size, const int* step) {
    for (size_t i = 0; i < 2; i++) {
      mThdSize[i] = thdsize[i];
      mSize[i] = size[i];
      mStep[i] = step[i];
    }
  }
  void schedule() {
    int rownum = utils::updiv(mSize[0], mStep[0]);
    int colnum = utils::updiv(mSize[1], mStep[1]);
    float ratio = colnum * rownum / static_cast<float>(mThdCount);
    if (ratio <= 1) {
      mThdSize[0] = mStep[0];
      mThdSize[1] = mStep[1];
      mThdPerRow = colnum;
      calc_valid_threads();
      return;
    }
    float colratio = ratio > colnum ? colnum : ceil(ratio);
    mThdSize[1] = static_cast<int>(colratio * mStep[1]);
    mThdPerRow = static_cast<int>(ceil(static_cast<float>(colnum) / colratio));
    mThdSize[0] = static_cast<int>(ceil(rownum / (static_cast<float>(mThdCount) / mThdPerRow)) * mStep[0]);
    calc_valid_threads();
  }
  void calc_valid_threads() {
    mThdValid = mThdPerRow * static_cast<int>(std::ceil(static_cast<float>(mSize[0]) / mThdSize[0]));
  }

  int mThdPerRow = 0;
  int mThdValid = 0;
  int mThdCount = 0;
  int moffset[2] = {0, 0};

 private:
  int mThdSize[2] = {0, 0};
  int mSize[2] = {0, 0};
  int mStep[2] = {0, 0};
};

namespace gemm {

struct Config {
  const int threads;
  const utils::GemmProblem problem;
  const int offset[2];
  const size_t l2cache = 1024ULL * 1024;
  const size_t l1cache = 32ULL * 1024;
};

struct ThreadProblemBase : ThreadProblem2D {
  int block[3];
  size_t stacksize;
  size_t tmpcachesize;
  int node = 0;  // NUMA node this thread's M-segment belongs to (0 = single node)
};

template <class _GemmCore_T>
class SchedulerBase : public Scheduler2D {
 public:
  using ThreadProblem = ThreadProblemBase;
  SchedulerBase() = default;
  SchedulerBase(const Config& config) { update(config); }

  // NUMA-aware segmentation. split_m=true (row-parallel): the M rows are split, so
  // each node owns its A rows and C rows while B stays shared. split_m=false
  // (column-parallel / TP): the N columns are split, so each node owns its B
  // shard, C columns and reads the shared A. Either way, when all threads are on
  // one node this is a no-op and the base single-node scheduler is unchanged.
  // The per-node scheduler mode is activated ONLY when `resolved` is true, i.e. the
  // caller has built a fully-resolved per-node operand layout (node_params) whose
  // segmentation equals the one computed here. When resolved==false the base
  // single-node scheduler stays in place, so a multi-node pool that has NOT wired
  // per-node Params keeps using the shared operands against the full problem (no
  // duplicated / missing global rows). Single-node is always a no-op.
  void set_numa(const std::vector<int>& thread_nodes, bool split_m = true, bool resolved = false) {
    numa_node_count_ = 1;
    node_schedulers_.clear();
    thread_seg_.clear();
    thread_ordinal_.clear();
    if (thread_nodes.empty() || !resolved) return;
    // Shared segmentation (identical to the memory allocator's). Split the M rows
    // (step=MTILE) or the N columns (step=NTILE).
    int total = split_m ? mSize[0] : mSize[1];
    int step = split_m ? mStep[0] : mStep[1];
    auto seg = device::compute_numa_segments(total, step, thread_nodes);
    if (seg.numa_node_count <= 1) return;  // single node: keep base scheduler
    numa_node_count_ = seg.numa_node_count;
    split_m_ = split_m;
    node_seg_offset_ = seg.offset;
    node_seg_size_ = seg.size;
    node_thread_start_ = seg.thread_start;
    node_thread_count_ = seg.thread_count;
    // Per-thread compressed placement: thread_seg_[tid] is the segment index (position
    // in node_ids) that thread tid belongs to, thread_ordinal_[tid] its ordinal within
    // that segment. Indexed by segment, NOT by OS node id, so node_schedulers_ /
    // node_thread_count_ lookups are correct even when the first active node id is not
    // 0 or ids are out of order; the ordinal avoids assuming a node's threads are
    // contiguous (they may be interleaved across nodes).
    thread_seg_ = seg.thread_seg;
    thread_ordinal_ = seg.thread_ordinal;
    // Per-node sub-scheduler: the split dim is this node's slice; the other dim is
    // full. Offsets are {0,0} because the launcher resolves the split-dim operand
    // (A or B) and C to per-node bases — loc is local within the node's segment,
    // and the full dim (N for M-split, M for N-split) is read from the shared base.
    node_problems_.resize(numa_node_count_);
    for (int i = 0; i < numa_node_count_; i++) {
      int sub_m = split_m ? node_seg_size_[i] : mSize[0];
      int sub_n = split_m ? mSize[1] : node_seg_size_[i];
      node_problems_[i] = utils::GemmProblem(1, sub_m, sub_n, mSize[2]);
      if (mProblem_.n > 4) node_problems_[i].dims[4] = mProblem_.dims[4];
      node_problems_[i].n = mProblem_.n;
      Config node_cfg{node_thread_count_[i], node_problems_[i], {0, 0}, mL2Size, mL1Size};
      node_schedulers_.push_back(create_node_scheduler(node_cfg));
    }
  }

  virtual void getIndex(ThreadProblem& problem) {
    problem.tmpcachesize = mL2Size - mL2Use;
    problem.stacksize = mL2Size;
    problem.block[0] = mBlock[0];
    problem.block[1] = mBlock[1];
    problem.block[2] = mBlock[2];
    if (numa_node_count_ > 1) {
      // Indexed by compressed segment position (thread_seg_), never by the OS node id,
      // so the lookups below stay in range. thread_ordinal_ is the per-thread ordinal, so
      // no contiguity of a node's threads is assumed (they may be interleaved).
      int node = thread_seg_[problem.tid];
      int local_tid = thread_ordinal_[problem.tid];
      if (local_tid >= node_thread_count_[node]) {
        problem.valid = false;
        problem.size[0] = 0;
        problem.size[1] = 0;
        return;
      }
      int global_tid = problem.tid;  // save the real tid; under interleaving it is NOT
                                     // start+local, so we must restore it exactly
      problem.node = node;
      problem.tid = local_tid;
      node_schedulers_[node]->getIndex(problem);
      problem.tid = global_tid;  // restore the exact global tid
      return;
    }
    Scheduler2D::getIndex(problem);
  }

  // Virtual factory: creates a per-node sub-scheduler of the same type.
  virtual std::unique_ptr<SchedulerBase> create_node_scheduler(const Config& config) {
    return std::make_unique<SchedulerBase>(config);
  }

  virtual void update(const Config& config) {
    mProblem_ = config.problem;  // copyable; Config itself is not (const member)
    for (size_t i = 0; i < 3; i++) {
      mSize[i] = config.problem.dims[i + 1];  // skip 0th batch
      mSizePadded[i] = utils::padto(mSize[i], mStep[i]);
    }
    mThdCount = config.threads;
    mL2Size = config.l2cache;
    mL1Size = config.l1cache;
    Scheduler2D::moffset[0] = config.offset[0];
    Scheduler2D::moffset[1] = config.offset[1];
    if (mSize[0] <= 0 || mSize[1] <= 0 || mSize[2] <= 0) {
      return;
    }
    schedule();
    assert(this->mL2Use <= this->mL2Size - ReservedSize);
    assert(this->mBlock[0] > 0);
    assert(this->mBlock[1] > 0);
    assert(this->mBlock[2] > 0);
  }

  constexpr static BTLA_ISA gemm_ISA() { return _GemmCore_T::ISA; }

  constexpr int valid_theads() { return mThdValid; }

  virtual void print() {
    printf("Thread Block:(%d,%d)\n", mThdSize[0], mThdSize[1]);
    printf("Thread in use:%d of %d, Nx%d\n", mThdValid, mThdCount, mThdPerRow);
    printf("GEMM MStep:%d NStep:%d KStep:%d\n", mBlock[0], mBlock[1], mBlock[2]);
    printf("Cache Size:%zu used:%zu\n", mL2Size, mL2Use);
  }

  template <class T>
  friend class SchedulerDispatcher;

 protected:
  virtual void schedule() {
    int rownum = utils::updiv(mSize[0], mStep[0]);
    int colnum = utils::updiv(mSize[1], mStep[1]);
    mDensity = static_cast<float>(mSize[0]) * mSize[1] / (mSize[0] + mSize[1]);
    int maxN = 0;
    float maxScore = std::numeric_limits<float>::min();
    int core_enum = static_cast<int>(std::sqrt(mThdCount));
    for (int i = 1; i <= core_enum; i += 1) {
      generate_by_cores(i, mThdCount / i, rownum, colnum);
      auto thdscore = calculate_score();
      if (maxScore < thdscore) {
        maxScore = thdscore;
        maxN = i;
      }
      generate_by_cores(mThdCount / i, i, rownum, colnum);
      thdscore = calculate_score();
      if (maxScore < thdscore) {
        maxScore = thdscore;
        maxN = mThdCount / i;
      }
    }
    generate_by_cores(maxN, mThdCount / maxN, rownum, colnum);
    update_cache_blocking();
    Scheduler2D::set(mThdSize, mSize, mStep);
    mL2Use = static_cast<size_t>(mBlock[0]) * mBlock[1] * mEleSize[2];
    mL2Use += static_cast<size_t>(mBlock[1]) * mBlock[2] * mEleSize[1] * 2;
    mL2Use += static_cast<size_t>(mStep[0]) * mBlock[2] * mEleSize[0] * 2;
  }
  static float constexpr DensityThres = 16;
  static size_t constexpr ReservedSize = 32ULL * 1024ULL;

  virtual float calculate_score() {
    int tmpnstep = mThdSize[1] < _GemmCore_T::PREFERRED_N ? mThdSize[1] : _GemmCore_T::PREFERRED_N;
    float threadratio = static_cast<float>(mThdValid) / mThdCount;
    float density = static_cast<float>(tmpnstep) * mThdSize[0] / (tmpnstep + mThdSize[0]);
    if (mDensity < DensityThres) {
      return threadratio;
    }
    return (threadratio * 1.f + density * 0.0016f);
  }

  virtual void generate_by_cores(int ny, int nx, int rownum, int colnum) {
    mThdSize[0] = utils::updiv(rownum, ny) * mStep[0];
    mThdSize[1] = utils::updiv(colnum, nx) * mStep[1];
    mThdPerRow = utils::updiv(mSize[1], mThdSize[1]);
    mThdValid = utils::updiv(mSize[0], mThdSize[0]) * mThdPerRow;
  }

  // cache = mMStep * mNStep * CSize + mNStep * mKStep * BSize
  //       = mNStep * (mMStep*CSize + mKStep*BSize)
  // C Access = K/mKStep
  // B Access = M/mMStep
  // A Access = N/mNStep
  virtual void update_cache_blocking() {
    if (mDensity <= DensityThres) {
      return cache_blocking_memory();
    } else {
      return cache_blocking_compute();
    }
  }

  virtual void cache_blocking_compute() {
    size_t constexpr KRef = 256;
    size_t valid_total = mL2Size - ReservedSize;
    size_t asize = KRef * mStep[0] * mEleSize[0] * 2;
    size_t bsize = _GemmCore_T::PREFERRED_N * KRef * mEleSize[1] * 2;
    int maxM = static_cast<int>((valid_total - bsize - asize) / (_GemmCore_T::PREFERRED_N * mEleSize[2]));
    maxM = utils::downdiv(maxM, mStep[0]);
    int nthdm = mThdSize[0] / mStep[0];
    if (maxM < nthdm) {
      int niter = utils::updiv(nthdm, maxM);
      mBlock[0] = utils::updiv(nthdm, niter) * mStep[0];
    } else {
      mBlock[0] = mThdSize[0];
    }
    int maxN = static_cast<int>((valid_total - asize) / (mBlock[0] * mEleSize[2] + KRef * mEleSize[1] * 2));
    maxN = utils::downdiv(maxN, mStep[1]);
    int nthdn = mThdSize[1] / mStep[1];
    if (maxN < nthdn) {
      int niter = utils::updiv(nthdn, maxN);
      mBlock[1] = utils::updiv(nthdn, niter) * mStep[1];
    } else {
      mBlock[1] = mThdSize[1];
    }
    bsize = KRef * mBlock[1] * mEleSize[1] * 2;
    size_t csize = static_cast<size_t>(mBlock[0]) * mBlock[1] * mEleSize[2];
    auto rawk = static_cast<int>((valid_total - csize) / (mStep[0] * mEleSize[0] + mBlock[1] * mEleSize[1]) / 2);
    rawk = std::min(rawk, mSizePadded[2]);
    mBlock[2] = utils::padto_le(rawk, mStep[2]);
  }

  virtual void cache_blocking_memory() {
    mBlock[0] = mThdSize[0];
    mBlock[1] = mStep[1];
    size_t reservsize = static_cast<size_t>(mBlock[0]) * mBlock[1] * mEleSize[2];
    size_t maxK = (mL1Size - reservsize) / (mBlock[1] * mEleSize[1] + mBlock[0] * mEleSize[0]);
    size_t Bsize = maxK * mBlock[1] * mEleSize[1];
    size_t Bsize_1K = utils::padto_le(Bsize, 1024);
    mBlock[2] = static_cast<int>(Bsize_1K / mEleSize[1] / mBlock[1]);
    mBlock[2] = utils::padto_le(mBlock[2], mStep[2]);
  }

  size_t mL2Size = 0, mL1Size = 0, mL2Use = 0;
  float mDensity = 0.f;
  int mSize[3] = {0, 0, 0};
  int mThdSize[3] = {0, 0, 0};
  static constexpr int mStep[3] = {_GemmCore_T::MTILE, _GemmCore_T::NTILE, _GemmCore_T::KTILE};
  static constexpr int mEleSize[3] = {sizeof(typename _GemmCore_T::AType), sizeof(typename _GemmCore_T::BType),
                                      sizeof(typename _GemmCore_T::CType)};
  int mSizePadded[3] = {0, 0, 0};
  int mBlock[3] = {0, 0, 0};
  // NUMA-aware segmentation state (populated by set_numa).
  int numa_node_count_ = 1;
  bool split_m_ = true;  // true: M split (row-parallel) ; false: N split (column-parallel/TP)
  // Compressed per-thread placement (segment index + within-segment ordinal), not
  // the OS node id and not derived by subtracting a contiguous thread_start.
  std::vector<int> thread_seg_, thread_ordinal_;
  std::vector<int> node_seg_offset_, node_seg_size_, node_thread_start_, node_thread_count_;
  std::vector<utils::GemmProblem> node_problems_;  // declared first: outlives node_schedulers_
  std::vector<std::unique_ptr<SchedulerBase>> node_schedulers_;
  utils::GemmProblem mProblem_;
};

template <class _GemmCore_T>
class SchedulerIntKBlock : public SchedulerBase<_GemmCore_T> {
  // Block[2]: block size of K must be multiplier of mKBlock
  //           or factor of mKBlock
 public:
  using ThreadProblem = ThreadProblemBase;
  using BaseScheduler = SchedulerBase<_GemmCore_T>;
  SchedulerIntKBlock() = default;
  SchedulerIntKBlock(const Config& config) { update(config); }

  void update(const Config& config) {
    mKBlock = config.problem.dims[4];
    BaseScheduler::update(config);
    auto blks = utils::updiv(this->mBlock[2], mKBlock);
    this->mL2Use += static_cast<size_t>(blks) * (this->mBlock[1] + this->mStep[0]) *
                    (sizeof(float) + sizeof(int8_t) + sizeof(float));  // scale+zp+reduce
    assert(this->mL2Use <= this->mL2Size - ReservedSize);
    assert(this->mBlock[0] >= 0);
    assert(this->mBlock[1] >= 0);
    assert(this->mBlock[2] >= 0);
    assert(this->mBlock[2] % _GemmCore_T::KTILE == 0);
  }

  // Per-node sub-schedulers must be the same K-block type.
  std::unique_ptr<BaseScheduler> create_node_scheduler(const Config& config) override {
    return std::make_unique<SchedulerIntKBlock>(config);
  }

  constexpr static BTLA_ISA gemm_ISA() { return _GemmCore_T::ISA; }

  template <class T>
  friend class SchedulerDispatcher;

 protected:
  static float constexpr DensityThres = 16;
  static size_t constexpr ReservedSize = 32ULL * 1024ULL;

  virtual void update_cache_blocking() override {
    size_t KRef = this->mKBlock;
    size_t constexpr CorSize = sizeof(float) + sizeof(int8_t) + sizeof(float);
    size_t valid_total = this->mL2Size - ReservedSize;
    auto blks = utils::updiv(KRef, this->mKBlock);
    auto asize = KRef * this->mStep[0] * this->mEleSize[0] + blks * this->mStep[0] * CorSize;
    asize *= 2;
    auto bsize = _GemmCore_T::PREFERRED_N * KRef * this->mEleSize[1] + _GemmCore_T::PREFERRED_N * blks * CorSize;
    asize *= 2;
    size_t csize_total = valid_total - asize - bsize;
    int maxM = static_cast<int>(csize_total / _GemmCore_T::PREFERRED_N / this->mEleSize[2]);
    maxM = utils::downdiv(maxM, this->mStep[0]);
    int nthdm = this->mThdSize[0] / this->mStep[0];
    if (maxM < nthdm) {
      int niter = utils::updiv(nthdm, maxM);
      this->mBlock[0] = utils::updiv(nthdm, niter) * this->mStep[0];
    } else {
      this->mBlock[0] = this->mThdSize[0];
    }
    int maxN = static_cast<int>((valid_total - asize) / (this->mBlock[0] * this->mEleSize[2] +
                                                         (KRef * this->mEleSize[1] + blks * CorSize) * 2));
    maxN = utils::downdiv(maxN, this->mStep[1]);
    int nthdn = this->mThdSize[1] / this->mStep[1];
    if (maxN < nthdn) {
      int niter = utils::updiv(nthdn, maxN);
      this->mBlock[1] = utils::updiv(nthdn, niter) * this->mStep[1];
    } else {
      this->mBlock[1] = this->mThdSize[1];
    }
    size_t csize = static_cast<size_t>(this->mBlock[0]) * this->mBlock[1] * this->mEleSize[2];
    auto rawk = static_cast<int>((valid_total - csize) / 2 /
                                 (this->mStep[0] * this->mEleSize[0] +
                                  float(CorSize * (this->mStep[0] + this->mBlock[1])) / this->mKBlock +
                                  this->mBlock[1] * this->mEleSize[1]));
    assert(rawk >= this->mKBlock);
    rawk = std::min(rawk, this->mSizePadded[2]);
    this->mBlock[2] = utils::padto_le(rawk, this->mStep[2]);
    if (this->mBlock[2] > this->mKBlock) {
      this->mBlock[2] = utils::padto_le(this->mBlock[2], this->mKBlock);
    }
  }

  int mKBlock{0};
};

template <class Scheduler>
class SchedulerDispatcher {
 public:
  using ThreadProblem = ThreadProblemBase;
  SchedulerDispatcher() = default;
  ~SchedulerDispatcher() {
    std::pair<float, float> PEtime = th_->get_PEtime();
    if (needDispatch && int(PEtime.first) > 0 && int(PEtime.second) > 0)
      cr->adjustPE(Scheduler::gemm_ISA(), PEtime.second / PEtime.first);
  }
  // numa_resolved=true only when the caller built a fully-resolved per-node operand
  // layout (GemmRun resolved args.node_params), so the per-node scheduler mode is
  // activated. When false the base single-node scheduler stays, keeping an unwired
  // multi-node pool correct (no duplicated/missing global rows against shared args).
  SchedulerDispatcher(const IThreading* th, const utils::GemmProblem& problem, bool split_m = true,
                      bool numa_resolved = false) {
    th_ = th;
    cr = &device::CpuRuntime::getInstance(th->num_threads());
    needDispatch = cr->mHybrid && th->is_support_PE();
    if (!needDispatch) {
      Scheduler_P = std::move(Scheduler({th->num_threads(), problem, {0, 0}, cr->mL2Cache, cr->mL1Cache}));
      // NUMA-aware segmentation: map each thread to its node and split M (row-parallel)
      // or N (column-parallel / TP). Only active when the layout is resolved.
      if (numa_resolved) {
        std::vector<int> thread_nodes(th->num_threads());
        for (int t = 0; t < th->num_threads(); t++) thread_nodes[t] = th->get_thread_numa_node(t);
        Scheduler_P.set_numa(thread_nodes, split_m, true);
      }
    } else {
      Pcore_num = cr->P_core_num;
      Ecore_num = cr->E_core_num;
      utils::GemmProblem problem_P = problem, problem_E = problem;
      const int N = problem.dims[2];
      auto PE_Ratio = cr->getPE(Scheduler::gemm_ISA());
      int N_offset = utils::padto(N - int(N / (1 + PE_Ratio)), Scheduler::mStep[1]);
      N_offset = N_offset <= N ? N_offset : N;
      problem_P.dims[2] = N_offset;
      Scheduler_P =
          std::move(Scheduler({th->num_threads() - cr->E_core_num, problem_P, {0, 0}, cr->mL2Cache_P, cr->mL1Cache_P}));
      problem_E.dims[2] = N - N_offset;
      Scheduler_E = std::move(Scheduler({cr->E_core_num, problem_E, {0, N_offset}, cr->mL2Cache_E, cr->mL1Cache_E}));
    }
  }

  void getIndex(ThreadProblem& problem) {
    if (!needDispatch) {
      Scheduler_P.getIndex(problem);
    } else {
      if (problem.tid >= Pcore_num + Ecore_num) {
        problem.tid -= Ecore_num;
        Scheduler_P.getIndex(problem);
      } else if (problem.tid >= Pcore_num) {
        problem.tid -= Pcore_num;
        Scheduler_E.getIndex(problem);
      } else {
        Scheduler_P.getIndex(problem);
      }
    }
  }

  void print() {
    printf("dispatch to hybrid:%d\n", needDispatch);
    Scheduler_P.print();
    if (needDispatch) Scheduler_E.print();
  }

 private:
  Scheduler Scheduler_P, Scheduler_E;
  const IThreading* th_;
  device::CpuRuntime* cr;
  bool needDispatch = false;
  int Pcore_num = 0, Ecore_num = 0;
};

template <>
class SchedulerDispatcher<Scheduler2D> {
 public:
  using ThreadProblem = ThreadProblem2D;
  SchedulerDispatcher() = default;
  ~SchedulerDispatcher() {}
  SchedulerDispatcher(const IThreading* th, const Config2D& config) {
    device::CpuRuntime& cr = device::CpuRuntime::getInstance(config.threads);
    needDispatch = cr.mHybrid && th->is_support_PE();
    if (!needDispatch) {
      Scheduler_P = std::move(Scheduler2D(config));
    } else {
      Pcore_num = cr.P_core_num;
      Ecore_num = cr.E_core_num;
      Config2D config_P = config, config_E = config;
      const int N = config.size[1];
      const auto pe = cr.getPE(BTLA_ISA::NoSIMD);
      const int N_offset = utils::padto(N - int(N / (1 + pe)), config.step[1]);
      config_P.threads = config.threads - cr.E_core_num;
      config_P.size[1] = N_offset;
      Scheduler_P = std::move(Scheduler2D(config_P));
      config_E.threads = cr.E_core_num;
      config_E.size[1] = N - N_offset;
      config_E.offset[1] += N_offset;
      Scheduler_E = std::move(Scheduler2D(config_E));
    }
  }

  void getIndex(ThreadProblem& problem) {
    if (!needDispatch) {
      Scheduler_P.getIndex(problem);
    } else {
      if (problem.tid >= Pcore_num + Ecore_num) {
        problem.tid -= Ecore_num;
        Scheduler_P.getIndex(problem);
      } else if (problem.tid >= Pcore_num) {
        problem.tid -= Pcore_num;
        Scheduler_E.getIndex(problem);
      } else {
        Scheduler_P.getIndex(problem);
      }
    }
  }

  void print() {
    printf("dispatch to hybrid:%d\n", needDispatch);
    Scheduler_P.print();
    if (needDispatch) Scheduler_E.print();
  }

 private:
  Scheduler2D Scheduler_P, Scheduler_E;
  bool needDispatch = false;
  int Pcore_num = 0, Ecore_num = 0;
};
#if 0
class GroupScheduler {
 public:
  GroupScheduler(const utils::GemmProblem& _prob, device::CpuRange& _range) {
    cfg_ = config;
    g_range_ = {0, cfg_.size};
    n_group_ = n_group;
    if (n_group_ == 1) {
      group_range_[0].loc = 0;
      group_range_[0].size = cfg_.size;
    } else {
      size_t loc = 0;
      int off = 0;
      for (size_t i = 0; i < n_group; i++) {
        group_off_[i] = off;
        off += _gthreads[i];
        group_range_[i].loc = loc;
        size_t size = cfg_.size * _gperf[i];
        size = utils::padto(size, cfg_.step);
        size = utils::remainsize(loc, cfg_.size, size);
        if (i == n_group - 1) {
          size = cfg_.size - loc;
        }
        group_range_[i].size = size;
        loc += size;
      }
    }

    for (size_t i = 0; i < n_group_; i++) {
      size_t loc = group_range_[i].loc;
      size_t size = group_range_[i].size;
      size_t off = group_off_[i];
      int nt = _gthreads[i];
      size_t avg_size = utils::padto(size / nt, cfg_.step);
      for (size_t j = 0; j < nt; j++) {
        auto rsize = utils::remainsize(loc, group_range_[i].loc + size, avg_size);
        if (j == nt - 1) {
          rsize = group_range_[i].loc + size - loc;
        }
        threads_range_[off + j] = ThreadRange{loc, rsize};
        loc += rsize;
      }
    }
  }

  inline ThreadRange get_range(const GroupThread& gt) {
    return threads_range_[group_off_[gt.group_idx_] + gt.thread_idx_];
  }

  Config cfg_;
  static int constexpr MAX_GROUP = 8;
  static int constexpr MAX_THREADS = 256;
  ThreadRange group_range_[MAX_GROUP], threads_range_[MAX_THREADS];
  int group_off_[MAX_GROUP]{0};
  int n_group_ = 0;
  ThreadRange g_range_{0};
};
#endif
}  // namespace gemm

template <class Parallel_T, class Launch_T>
void GemmRun(const typename Launch_T::Param& args, parallel::IThreading* th, bool split_m = true) {
  // A fully-resolved per-node layout exists iff the launcher Params carry node_params;
  // that is the only condition under which the per-node (TP) scheduler mode is enabled.
  bool numa_resolved = (args.node_params != nullptr);
  gemm::SchedulerDispatcher<Parallel_T> para(th, args.problem, split_m, numa_resolved);
  static bool flag = false;
  if (flag) {
    printf("%s\n", __FUNCTION__);
    para.print();
    flag = false;
  }
  th->parallel_for([&](int tidx) {
    typename Parallel_T::ThreadProblem thdp{tidx};
    para.getIndex(thdp);
    if (thdp.valid) {
      Launch_T::run(args, thdp);
    }
  });
}

template <class Parallel_T, class Launch_T>
void GemmRunWithA(const typename Launch_T::Param& args, parallel::IThreading* th, bool split_m = true) {
  // Same gating as GemmRun: TP is enabled only when the launcher Params carry a
  // fully-resolved node_params array. split_m selects M-split (true) vs N-split/TP
  // (false) for the int4 kblock wrapper path that goes through GemmRunWithA.
  bool numa_resolved = (args.node_params != nullptr);
  gemm::SchedulerDispatcher<Parallel_T> para(th, args.problem, split_m, numa_resolved);
  using AParall = typename Launch_T::PrologueA::Parallel;
  AParall apara = Launch_T::PrologueA::createParallel(th->num_threads(), args.problem);
  static bool flag = false;
  if (flag) {
    printf("%s\n", __FUNCTION__);
    para.print();
    flag = false;
  }
  th->parallel_for([&](int tidx) {
    typename AParall::ThreadProblem thdpA{tidx};
    apara.getIndex(thdpA);
    if (thdpA.valid) {
      Launch_T::PrologueA::run(args.paramA, thdpA);
    }
    th->sync(tidx);
    typename Parallel_T::ThreadProblem thdp{tidx};
    para.getIndex(thdp);
    if (thdp.valid) {
      Launch_T::run(args, thdp);
    }
  });
}

}  // namespace parallel
}  // namespace bestla
