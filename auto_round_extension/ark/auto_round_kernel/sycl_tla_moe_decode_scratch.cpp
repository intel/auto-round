// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Global device scratch access for the int4 MoE decode fallbacks.
//
// Keep utils.hpp and its bestla JIT dependencies out of the decode headers.
// DeviceMemoryPool owns all allocations, locking and grow-on-demand reuse;
// no decode-specific state or manual create/release lifecycle is needed.

#include "sycl_tla_moe_decode_scratch.hpp"

#if defined(ARK_XPU) && defined(ARK_SYCL_TLA)

#include <stdexcept>
#include "utils.hpp"

namespace ark {
namespace moe_decode_detail {

namespace {

// Reuse the shared pool's per-queue allocation and growth path. Do not add a
// host wait here: a blocking queue wait is illegal during XPU graph capture.
// Growing an already-allocated slab during capture is rejected instead, so the
// caller must warm up the required shapes on the capture queue first.
void* acquire_slab(sycl::queue* q, size_t bytes, size_t buf_loc) {
  if (q == nullptr) {
    throw std::invalid_argument("moe_gemm_decode: device scratch requires a non-null SYCL queue");
  }
  if (bytes == 0) return nullptr;
  auto* pool = DeviceMemoryPool::Instance();
  const size_t held = pool->get_scratch_size(buf_loc, q);
  if (held != 0 && held < bytes &&
      q->ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording) {
    throw std::runtime_error(
        "moe_gemm_decode: cannot grow device scratch during XPU graph capture; "
        "warm up the required shapes on the capture queue before capture");
  }
  void* ptr = pool->get_scratch_mem(bytes, buf_loc, q);
  if (ptr == nullptr) {
    // The pool records the slot before checking the result, so a failed
    // allocation leaves a {bytes, nullptr} entry behind that would satisfy
    // every later request of this size or smaller without ever retrying.
    // Drop it so the next call allocates again.
    pool->detach_scratch_mem(buf_loc, q);
    throw std::runtime_error("moe_gemm_decode: failed to allocate device scratch buffer");
  }
  return ptr;
}

}  // namespace

uint8_t* acquire_int4_repack_scratch(sycl::queue* q, size_t bytes) {
  return static_cast<uint8_t*>(acquire_slab(q, bytes, kInt4RepackScratchLoc));
}

float* acquire_act_group_sum_scratch(sycl::queue* q, size_t bytes) {
  return static_cast<float*>(acquire_slab(q, bytes, kActGroupSumScratchLoc));
}

}  // namespace moe_decode_detail
}  // namespace ark

#endif
