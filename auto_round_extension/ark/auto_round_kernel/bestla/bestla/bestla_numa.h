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
#include "bestla_device.h"
#include "bestla_utils.h"

// libnuma prototypes (the dev header numa.h is not always installed; only the
// runtime libnuma.so.1 is). Linked by full path in CMake.
extern "C" {
void* numa_alloc_onnode(size_t size, int node);
void numa_free(void* mem, size_t size);
}

namespace bestla {
namespace device {

// NUMA-aware GEMM operand allocator. Two split modes (matching the scheduler's
// set_numa split_m flag and the launcher's per-node Param):
//   M-split (split_m=true):  the split operand is A (activations) - per-node A
//     segment + per-node C segment; B (weights) is shared (read-only, node 0).
//     Each node reads the whole A segment it owns against full N.
//   N-split (split_m=false): the split operand is B (weights) - per-node B shard
//     + per-node C segment; A is shared (read-only, node 0). This is the TP
//     (tensor-parallel, column-parallel) pattern: each node holds only its own
//     slice of columns, so it owns its B shard and C columns and never reads B
//     across NUMA; the activation A (small in inference) is the only shared read.
//
// The split dimension is segmented with the exact same function the scheduler
// uses (compute_numa_segments, step = MTILE or NTILE), so the allocator and the
// scheduler always agree on which rows/columns each node owns.
template <typename SplitT, typename SharedT, typename CType>
class NumaAllocator {
 public:
  NumaAllocator() = default;
  ~NumaAllocator() { free(); }

  // Allocate the split-dim operand (per-node) + C (per-node) + shared operand
  // (node 0) for a problem of shape (M, N, K). `step` must match the kernel's
  // MTILE (split_m) or NTILE (N-split) so the segmentation equals the scheduler's.
  void allocate(int M, int N, int K, bool split_m, int step, const std::vector<int>& thread_nodes) {
    free();
    int total = split_m ? M : N;
    auto seg = compute_numa_segments(total, step, thread_nodes);
    if (seg.numa_node_count <= 1) return;  // single node: empty layout
    auto& L = layout_;
    L.numa_node_count = seg.numa_node_count;
    L.offset = seg.offset;
    L.size = seg.size;
    L.seg = seg;
    L.split.resize(seg.numa_node_count, nullptr);
    L.C.resize(seg.numa_node_count, nullptr);
    size_t shared_sz = static_cast<size_t>(split_m ? N : M) * K * sizeof(SharedT);
    L.shared = static_cast<SharedT*>(numa_alloc_onnode(shared_sz, 0));
    if (L.shared == nullptr) {
      free();
      return;
    }
    shared_size_ = shared_sz;
    for (int i = 0; i < seg.numa_node_count; i++) {
      int node_id = seg.node_ids[i];
      size_t split_sz = static_cast<size_t>(seg.size[i]) * K * sizeof(SplitT);
      size_t c_sz = static_cast<size_t>((split_m ? N : M) * seg.size[i]) * sizeof(CType);
      void* sptr = numa_alloc_onnode(split_sz, node_id);
      void* cptr = numa_alloc_onnode(c_sz, node_id);
      if (sptr == nullptr || cptr == nullptr) {
        if (sptr) numa_free(sptr, split_sz);
        if (cptr) numa_free(cptr, c_sz);
        free();  // node out of memory -> fall back to single-node
        return;
      }
      L.split[i] = static_cast<SplitT*>(sptr);
      L.C[i] = static_cast<CType*>(cptr);
      split_sizes_[i] = {sptr, split_sz};
      c_sizes_[i] = {cptr, c_sz};
    }
  }

  void free() {
    for (auto& kv : split_sizes_) numa_free(kv.second.first, kv.second.second);
    for (auto& kv : c_sizes_) numa_free(kv.second.first, kv.second.second);
    if (shared_size_ && layout_.shared) numa_free(const_cast<SharedT*>(layout_.shared), shared_size_);
    split_sizes_.clear();
    c_sizes_.clear();
    shared_size_ = 0;
    layout_ = NumaLayout<SplitT, SharedT, CType>();
  }

  const NumaLayout<SplitT, SharedT, CType>& layout() const { return layout_; }

 private:
  NumaLayout<SplitT, SharedT, CType> layout_;
  std::map<int, std::pair<void*, size_t>> split_sizes_, c_sizes_;
  size_t shared_size_ = 0;
};

}  // namespace device
}  // namespace bestla
