// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sycl_tla_common.hpp"

#if defined(ARK_XPU) && defined(ARK_SYCL_TLA)

namespace ark {
namespace dense_woq_s4_dpas {

inline constexpr int kMinGroupSize = 32;
inline constexpr int kMaxGroupSize = 4096;
// Cap on group size for the group-major packed DPAS scale layout. Lifted to
// kMaxGroupSize so M=1 split-K4 dispatches at group sizes 256-4096 exactly like
// the M>2 / GEMV paths (which already reach 4096). The group-major scale layout
// is a row-major [group, n] memcpy of the scale tensor, valid for any group size;
// the kernel's per-group fold is the same branch as group 64/128 for group>=64.
inline constexpr int kPackedScaleMaxGroupSize = 4096;
inline constexpr int kSplitK4Parts = 4;

inline bool is_supported_group_size(int group_size) {
  return group_size >= kMinGroupSize && group_size <= kMaxGroupSize &&
         (group_size & (group_size - 1)) == 0;
}

namespace detail {

#define ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE(prefix)                                                           \
  void prefix##_group_n(sycl::queue* q, const void* activations, const void* weights, const void* scales,     \
                        const void* bias, void* outputs, int gemm_m, int gemm_n, int gemm_k, int group_size); \
  void prefix##_n_group(sycl::queue* q, const void* activations, const void* weights, const void* scales,     \
                        const void* bias, void* outputs, int gemm_m, int gemm_n, int gemm_k, int group_size)

ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE(run_m4_n128);
ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE(run_m8_n128);
ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE(run_m16);
ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE(run_m32);
ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE(run_m32_n256);
ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE(run_m64_n256);
ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE(run_m128);

#undef ARK_DECLARE_DENSE_WOQ_S4_DPAS_ROUTE

void run_m4_n128_k64_group_n(sycl::queue* queue, const void* activations, const void* weights, const void* scales,
                            const void* bias, void* outputs, float* partials, int gemm_m, int gemm_n, int gemm_k,
                            int group_size);
void run_m8_n128_k64_group_n(sycl::queue* queue, const void* activations, const void* weights, const void* scales,
                            const void* bias, void* outputs, float* partials, int gemm_m, int gemm_n, int gemm_k,
                            int group_size);
void run_m16_n128_k64_group_n(sycl::queue* queue, const void* activations, const void* weights, const void* scales,
                            const void* bias, void* outputs, float* partials, int gemm_m, int gemm_n, int gemm_k,
                            int group_size);
void run_m32_n128_k64_group_n(sycl::queue* queue, const void* activations, const void* weights, const void* scales,
                            const void* bias, void* outputs, float* partials, int gemm_m, int gemm_n, int gemm_k,
                            int group_size);
void run_m64_n256_k32_split4_group_n(sycl::queue* queue, const void* activations, const void* weights,
                                    const void* scales, const void* bias, void* outputs, float* partials, int gemm_m,
                                    int gemm_n, int gemm_k, int group_size);
void run_m64_n256_k64_group_n(sycl::queue* queue, const void* activations, const void* weights, const void* scales,
                            const void* bias, void* outputs, float* partials, int gemm_m, int gemm_n, int gemm_k,
                            int group_size);
void run_m128_n256_k32_split4_group_n(sycl::queue* queue, const void* activations, const void* weights,
                                     const void* scales, const void* bias, void* outputs, float* partials, int gemm_m,
                                     int gemm_n, int gemm_k, int group_size);
void run_m128_n256_k64_group_n(sycl::queue* queue, const void* activations, const void* weights, const void* scales,
                            const void* bias, void* outputs, float* partials, int gemm_m, int gemm_n, int gemm_k,
                            int group_size);

}  // namespace detail
}  // namespace dense_woq_s4_dpas
}  // namespace ark

#endif