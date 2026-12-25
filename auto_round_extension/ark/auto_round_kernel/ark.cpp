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

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "bestla/bestla/bestla.h"
typedef uintptr_t torch_ptr;
#if ARK_XPU
#include <sycl/sycl.hpp>
#include "xpu_wrapper.hpp"
#include "sycl_s8_wrapper.hpp"
#include "utils.hpp"
#include "xpu_mxfp4_hadamard.hpp"
#if ARK_SYCL_TLA
#include "xpu_mxfp4_hadamard_xmx.hpp"
// Only include declarations, implementations are in separate .cpp files
#include "sycl_tla_common.hpp"
#include "sparse_execution_schedule.hpp"
#endif
#else
#include "ark/cpu/sdpa.h"
#include "cpu_wrapper.hpp"
#endif

#if ARK_DNNL
#include "dnnl_wrapper.hpp"
#endif

namespace ark {
namespace py = pybind11;

constexpr int TENSOR_LAYOUT_HND = 0;  // [B, H, S, D]
constexpr int TENSOR_LAYOUT_NHD = 1;  // [B, S, H, D]

static std::vector<uint16_t> transpose_plain_half_k_for_homogeneous_fp16(torch_ptr K, int k_stride_s, int k_stride_d,
                                                                          int k_stride_h, int k_stride_b, int batch,
                                                                          int num_heads_kv, int seq_len_kv,
                                                                          int head_dim) {
  const auto* src = reinterpret_cast<const uint16_t*>(K);
  std::vector<uint16_t> transposed(static_cast<size_t>(batch) * num_heads_kv * seq_len_kv * head_dim);
  for (int ib = 0; ib < batch; ++ib) {
    for (int ih = 0; ih < num_heads_kv; ++ih) {
      const size_t head_base = (static_cast<size_t>(ib) * num_heads_kv + ih) * head_dim * seq_len_kv;
      for (int is = 0; is < seq_len_kv; ++is) {
        const size_t src_row = static_cast<size_t>(ib) * k_stride_b + static_cast<size_t>(ih) * k_stride_h +
                               static_cast<size_t>(is) * k_stride_s;
        for (int id = 0; id < head_dim; ++id) {
          transposed[head_base + static_cast<size_t>(id) * seq_len_kv + is] =
              src[src_row + static_cast<size_t>(id) * k_stride_d];
        }
      }
    }
  }
  return transposed;
}

static void matmul(torch_ptr stream, int m, int n, int k, torch_ptr A, int Adt, torch_ptr B, int Bdt, torch_ptr C,
                   int Cdt, torch_ptr bias, bool BT) {
#ifdef ARK_XPU
#if ARK_DNNL
  auto dt = ark::to_dt((BTLA_DTYPE)Adt);
  auto cdt = dt;
  if (Adt == (int)BTLA_DTYPE::S8) cdt = dnnl::memory::data_type::s32;
  ark::DnnlWrapper::gemm((sycl::queue*)stream, m, n, k, (void*)A, dt, (void*)B, dt, BT, (void*)C, cdt, (void*)bias);
#elif ARK_SYCL_TLA
  ark::sycl_tla_dense_gemm((sycl::queue*)stream, m, n, k, (void*)A, (BTLA_DTYPE)Adt, (void*)B, (BTLA_DTYPE)Bdt,
                           (void*)C, (BTLA_DTYPE)Cdt, (void*)bias, BT);
#else
  throw std::runtime_error("ark::matmul on XPU requires ARK_DNNL=ON or ARK_SYCL_TLA=ON");
#endif
#else
  CpuWrapper::gemm(m, n, k, (void*)A, (BTLA_DTYPE)Adt, (void*)B, BT, (float*)C, (const float*)bias);
#endif
}

static void woqgemm_s8(torch_ptr stream, int m, int n, int k, torch_ptr A, int ACdt, torch_ptr B, torch_ptr C,
                       torch_ptr bias, bool BT, torch_ptr scaleb) {
#if ARK_XPU
  ark::SyclS8Wrapper::woq_s8((sycl::queue*)stream, m, n, k, (void*)A, (void*)B, BT, (void*)C,
                             (BTLA_DTYPE)ACdt, (void*)scaleb, (void*)bias, k);
#elif ARK_DNNL
  auto dt = ark::to_dt((BTLA_DTYPE)ACdt);
  ark::DnnlWrapper::woq_s8((sycl::queue*)stream, m, n, k, (void*)A, (void*)B, BT, (void*)C, dt, (void*)scaleb,
                           (void*)bias, k);
#else
  throw std::runtime_error("ark::woqgemm_s8 requires ARK_XPU or ARK_DNNL");
#endif
}

static void woqgemm(torch_ptr stream, int m, int n, int k, torch_ptr A, int ACdt, torch_ptr BlobB, torch_ptr C,
                    torch_ptr bias, int blocksize, int compute_type, int weight_type, int scale_type, bool asym,
                   int blob_numel, const py::object& graph_workspace_factory) {
  QuantParam param{n, k, blocksize, compute_type, weight_type, scale_type, asym};
  size_t bc = static_cast<size_t>(blob_numel);
#ifdef ARK_XPU
  py::object graph_workspace;
  XpuWrapper::WoqGraphPartials allocate_graph_partials;
  if (!graph_workspace_factory.is_none()) {
    allocate_graph_partials = [&](size_t elements) -> float* {
      graph_workspace = graph_workspace_factory(elements);
      if (graph_workspace.is_none()) return nullptr;
      return reinterpret_cast<float*>(graph_workspace.attr("data_ptr")().cast<torch_ptr>());
    };
  }
  XpuWrapper::woq_gemm(m, (void*)A, (void*)BlobB, (void*)C, (void*)bias, (BTLA_DTYPE)ACdt, &param,
                       (sycl::queue*)stream, bc, allocate_graph_partials);
#else
  CpuWrapper::woq_gemm(m, (void*)A, (void*)BlobB, (void*)C, (void*)bias, (BTLA_DTYPE)ACdt, &param, bc);
#endif
}

static void repack_quantized_weight(torch_ptr stream, torch_ptr raws8, torch_ptr zp, torch_ptr scale, torch_ptr blob,
                                    int n, int k, int blocksize, int compute_type, int weight_type, int scale_type,
                                    bool asym) {
  QuantParam param{n, k, blocksize, compute_type, weight_type, scale_type, asym};
#ifdef ARK_XPU
  XpuWrapper::packq((int8_t*)raws8, (void*)scale, (int8_t*)zp, (int8_t*)blob, &param, (sycl::queue*)stream);
#else
  CpuWrapper::packq((int8_t*)raws8, (float*)scale, (int8_t*)zp, (int8_t*)blob, &param);
#endif
}

static void unpack_weight(torch_ptr stream, torch_ptr blob, torch_ptr output, int out_type, int n, int k, int blocksize,
                          int compute_type, int weight_type, int scale_type, bool asym, int blob_numel = 0) {
  QuantParam param{n, k, blocksize, compute_type, weight_type, scale_type, asym};
  size_t bc = static_cast<size_t>(blob_numel);
#ifdef ARK_XPU
  XpuWrapper::unpackq((BTLA_DTYPE)out_type, (int8_t*)blob, (void*)output, &param, (sycl::queue*)stream, bc);
#else
  CpuWrapper::unpackq((BTLA_DTYPE)out_type, (int8_t*)blob, (void*)output, &param, bc);
#endif
}

static size_t packed_weight_size(torch_ptr stream, int n, int k, int blocksize, int compute_type, int weight_type,
                                 int scale_type, bool asym) {
  QuantParam param{n, k, blocksize, compute_type, weight_type, scale_type, asym};
#ifdef ARK_XPU
  return XpuWrapper::get_packw_size(&param);
#else
  return CpuWrapper::get_packw_size(&param);
#endif
}

// NUMA-TP int4 kblock WOQ bindings (CPU-only). tp_woq_supported() == 0 on
// single-node hosts / when libnuma is missing: callers fall back to
// woqgemm unchanged.
static int tp_woq_supported() {
#ifdef ARK_XPU
  return 0;
#else
  return CpuWrapper::tp_woq_supported();
#endif
}

static int tp_woq_num_nodes() {
#ifdef ARK_XPU
  return 1;
#else
  return CpuWrapper::tp_woq_num_nodes();
#endif
}

// Handle registry for the prepared TpWoqState (per-NUMA weight-load). Python
// gets an integer handle from tp_woq_prepare, passes it to tp_woq_run /
// tp_woq_free; the registry owns the state and frees it on free/shutdown.
static std::vector<CpuWrapper::TpWoqState*> g_tp_woq_states;
static size_t g_tp_woq_state_free_list_head = 0;

// Weight-load: build the pinned StdThreading pool, per-node StorageWeightNInt
// B shards + NUMA-allocated backing buffers. Returns an integer handle (>=0)
// on success, -1 when TP is not supported (single-node) or the NUMA alloc
// fails — callers must fall back to plain woqgemm.
static int tp_woq_prepare(torch_ptr w_s8, torch_ptr scales, torch_ptr zp, int n, int k, int blocksize,
                          int weight_type, int scale_type, bool asym, int threads, int coreid) {
#ifdef ARK_XPU
  (void)w_s8;(void)scales;(void)zp;(void)n;(void)k;(void)blocksize;(void)weight_type;(void)scale_type;(void)asym;(void)threads;(void)coreid;
  return -1;
#else
  if (CpuWrapper::tp_woq_supported() == 0) return -1;
  auto* st = new (std::nothrow) CpuWrapper::TpWoqState();
  if (!st) return -1;
  auto rc = CpuWrapper::tp_woq_prepare(st, n, k, blocksize, (const int8_t*)w_s8,
                                       scales ? (const float*)scales : nullptr,
                                       zp ? (const int8_t*)zp : nullptr,
                                       (BTLA_DTYPE)weight_type, (BTLA_DTYPE)scale_type, asym, threads,
                                       (uint64_t)coreid);
  if (rc != BTLA_CODE::Success) {
    delete st;
    return -1;
  }
  g_tp_woq_states.push_back(st);
  return (int)(g_tp_woq_states.size() - 1);
#endif
}

// Per-forward call: shared A + per-node B-shard + per-node C offset. Writes
// into a single global [m, n] C / [n] bias; no Python-side gather.
// Returns true on success. A false result means the kernel did NOT write C, so
// the caller must fall back to the single-node path rather than use a buffer
// that is still all zeros. Swallowing this was how a no-op run came to look
// like a valid (and suspiciously fast) measurement.
static bool tp_woq_run(int handle, int m, torch_ptr A, torch_ptr C, torch_ptr bias) {
#ifdef ARK_XPU
  (void)handle;(void)m;(void)A;(void)C;(void)bias;
  return false;
#else
  if (handle < 0 || (size_t)handle >= g_tp_woq_states.size() || !g_tp_woq_states[handle]) return false;
  return CpuWrapper::tp_woq_run(g_tp_woq_states[handle], m, (const float*)A, (float*)C,
                                bias ? (const float*)bias : nullptr) == BTLA_CODE::Success;
#endif
}

// Debug: dump a shard's unpacked weight into a caller-provided int8 buffer of
// shape [k, seg_n].  Lets a Python host test compare global col = seg.offset + j
// against the original unpacked intweight, isolating pack from run.
static void tp_woq_dump_shard(int handle, int node, torch_ptr dst) {
#ifdef ARK_XPU
  (void)handle;(void)node;(void)dst;
#else
  if (handle < 0 || (size_t)handle >= g_tp_woq_states.size() || !g_tp_woq_states[handle]) return;
  CpuWrapper::tp_woq_dump_shard(g_tp_woq_states[handle], node, (int8_t*)dst);
#endif
}

// Same pinned pool and same prepared B-shards as tp_woq_run, but executed as
// ONE full-N problem with no node_params: this is the apples-to-apple baseline
// for "what does NUMA sharding itself buy?". Using it isolates the NUMA effect
// from the thread-count / thread-pool-type effects, which is why the plain
// woqgemm comparison was misleading (different pool, different per-call
// weight deserialization).
static bool tp_woq_solo(int handle, int m, torch_ptr A, torch_ptr C, torch_ptr bias) {
#ifdef ARK_XPU
  (void)handle;(void)m;(void)A;(void)C;(void)bias;
  return false;
#else
  if (handle < 0 || (size_t)handle >= g_tp_woq_states.size() || !g_tp_woq_states[handle]) {
    printf("[tp_woq_solo] bad handle %d (registry size %zu)\n", handle, g_tp_woq_states.size());
    return false;
  }
  auto rc = CpuWrapper::tp_woq_solo(g_tp_woq_states[handle], m, (const float*)A, (float*)C,
                                    bias ? (const float*)bias : nullptr);
  if (rc != BTLA_CODE::Success) printf("[tp_woq_solo] rc=%d m=%d\n", (int)rc, m);
  return rc == BTLA_CODE::Success;
#endif
}

static void tp_woq_free(int handle) {
#ifdef ARK_XPU
  (void)handle;
#else
  if (handle < 0 || (size_t)handle >= g_tp_woq_states.size()) return;
  CpuWrapper::tp_woq_free(g_tp_woq_states[handle]);
  g_tp_woq_states[handle] = nullptr;
#endif
}

#if ARK_XPU
static size_t debug_xpu_device_context_key(torch_ptr stream) {
  return DeviceMemoryPool::Instance()->get_device_context_key(reinterpret_cast<sycl::queue*>(stream));
}

static size_t debug_xpu_device_queue_key(torch_ptr stream) {
  return DeviceMemoryPool::Instance()->get_device_key(reinterpret_cast<sycl::queue*>(stream));
}

static size_t debug_xpu_pool_scratch_ptr(torch_ptr stream, size_t bytes, size_t slot) {
  auto* ptr = DeviceMemoryPool::Instance()->get_scratch_mem(bytes, slot, reinterpret_cast<sycl::queue*>(stream));
  return reinterpret_cast<size_t>(ptr);
}

#if ARK_DNNL
static size_t debug_xpu_dnnl_engine_ptr(torch_ptr stream) {
  auto* eng = DnnlContext::Instance()->get_eng(reinterpret_cast<sycl::queue*>(stream));
  return reinterpret_cast<size_t>(eng);
}

static size_t debug_xpu_dnnl_scratch_ptr(torch_ptr stream, size_t bytes, size_t slot) {
  auto* ptr = DnnlContext::Instance()->get_scratch_mem(bytes, slot, reinterpret_cast<sycl::queue*>(stream));
  return reinterpret_cast<size_t>(ptr);
}
#endif
#endif

#if defined(ARK_XPU) && defined(ARK_SYCL_TLA)

static void matmul_sycl_tla(torch_ptr stream, int m, int n, int k, torch_ptr A, int Adt, torch_ptr B,
                                       int Bdt, torch_ptr C, int Cdt, torch_ptr bias, bool BT) {
  ark::sycl_tla_dense_gemm((sycl::queue*)stream, m, n, k, (void*)A, (BTLA_DTYPE)Adt, (void*)B,
                                      (BTLA_DTYPE)Bdt, (void*)C, (BTLA_DTYPE)Cdt, (void*)bias, BT);
}


static void sdpa(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                 int q_dtype, int k_dtype, int o_dtype,
                 int batch, int num_heads_q, int num_heads_kv, int seq_len_q, int seq_len_kv, int head_dim,
                 float softmax_scale, bool is_causal,
                 int tensor_layout, torch_ptr lse = 0) {
  if (k_dtype != q_dtype || o_dtype != q_dtype) {
    throw std::invalid_argument("ark::sdpa: k_dtype and o_dtype must match q_dtype");
  }
  if(q_dtype != (int)BTLA_DTYPE::F16 && q_dtype != (int)BTLA_DTYPE::BF16) {
    throw std::invalid_argument("ark::sdpa: only FP16 and BF16 are supported");
  }
  if (mask && is_causal) {
    throw std::invalid_argument("ark::sdpa: mask and is_causal cannot both be set");
  }
  int q_stride_s, q_stride_d, q_stride_h, q_stride_b;
  int k_stride_s, k_stride_d, k_stride_h, k_stride_b;
  int v_stride_d, v_stride_s, v_stride_h, v_stride_b;
  int o_stride_s, o_stride_d, o_stride_h, o_stride_b;
  if (tensor_layout == TENSOR_LAYOUT_HND) {  // [B, H, S, D] -> (D, 1, S*D, H*S*D)
    int q_sh = seq_len_q * head_dim;
    int k_sh = seq_len_kv * head_dim;
    q_stride_s = head_dim;        q_stride_d = 1;    q_stride_h = q_sh;    q_stride_b = num_heads_q * q_sh;
    k_stride_s = head_dim;        k_stride_d = 1;    k_stride_h = k_sh;    k_stride_b = num_heads_kv * k_sh;
    v_stride_d = 1;               v_stride_s = head_dim;  v_stride_h = k_sh;    v_stride_b = num_heads_kv * k_sh;
    o_stride_s = head_dim;        o_stride_d = 1;    o_stride_h = q_sh;    o_stride_b = num_heads_q * q_sh;
  } else {  // NHD: [B, S, H, D] -> (H*D, 1, D, S*H*D)
    int q_hd = num_heads_q * head_dim;
    int k_hd = num_heads_kv * head_dim;
    q_stride_s = q_hd;            q_stride_d = 1;    q_stride_h = head_dim;  q_stride_b = seq_len_q * q_hd;
    k_stride_s = k_hd;            k_stride_d = 1;    k_stride_h = head_dim;  k_stride_b = seq_len_kv * k_hd;
    v_stride_d = 1;               v_stride_s = k_hd; v_stride_h = head_dim;  v_stride_b = seq_len_kv * k_hd;
    o_stride_s = q_hd;            o_stride_d = 1;    o_stride_h = head_dim;  o_stride_b = seq_len_q * q_hd;
  }
  ark::sdpa_impl((sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (BTLA_DTYPE)(q_dtype),
                 q_stride_s, q_stride_d, q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b,
                 v_stride_d, v_stride_s, v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b,
                 batch, num_heads_q, num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal,
                 (float*)lse);
}

static void sdpa_varlen(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                        int q_dtype, int k_dtype, int o_dtype,
                        int batch, int num_heads_q, int num_heads_kv,
                        int total_seqlen_q, int total_seqlen_kv,
                        int max_seqlen_q, int max_seqlen_kv,
                        int head_dim, float softmax_scale, bool is_causal,
                        torch_ptr cu_seqlens_q, torch_ptr cu_seqlens_k,
                        int tensor_layout, torch_ptr lse = 0) {
  if (k_dtype != q_dtype || o_dtype != q_dtype) {
    throw std::invalid_argument("ark::sdpa_varlen: k_dtype and o_dtype must match q_dtype");
  }
  if (q_dtype != (int)BTLA_DTYPE::F16 && q_dtype != (int)BTLA_DTYPE::BF16) {
    throw std::invalid_argument("ark::sdpa_varlen: only FP16 and BF16 are supported");
  }
  if (mask && is_causal) {
    throw std::invalid_argument("ark::sdpa_varlen: mask and is_causal cannot both be set");
  }
  if (tensor_layout != TENSOR_LAYOUT_HND && tensor_layout != TENSOR_LAYOUT_NHD) {
    throw std::invalid_argument("ark::sdpa_varlen: tensor_layout must be TENSOR_LAYOUT_HND or TENSOR_LAYOUT_NHD");
  }

  // Strides for flat 3-D layout [total, num_heads, head_dim].
  // Shape order expected by the kernel: (seq, head-dim, num_heads, batch=1).
  //   For a contiguous tensor [total, H, D]:
  //     stride(seq) = H*D,  stride(dim) = 1,  stride(head) = D,
  //     stride(batch) = total * H*D
  //   V uses transposed order: (dim, seq, head, batch).
  int hd = num_heads_q * head_dim;
  int k_hd = num_heads_kv * head_dim;
  int q_stride_s = hd,            q_stride_d = 1,          q_stride_h = head_dim, q_stride_b = hd * total_seqlen_q;
  int k_stride_s = k_hd,          k_stride_d = 1,          k_stride_h = head_dim, k_stride_b = k_hd * total_seqlen_kv;
  int v_stride_d = 1,             v_stride_s = k_hd,       v_stride_h = head_dim, v_stride_b = k_hd * total_seqlen_kv;
  int o_stride_s = hd,            o_stride_d = 1,          o_stride_h = head_dim, o_stride_b = hd * total_seqlen_q;

  ark::sdpa_varlen_impl(
      (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (BTLA_DTYPE)(q_dtype),
      q_stride_s, q_stride_d, q_stride_h, q_stride_b,
      k_stride_s, k_stride_d, k_stride_h, k_stride_b,
      v_stride_d, v_stride_s, v_stride_h, v_stride_b,
      o_stride_s, o_stride_d, o_stride_h, o_stride_b,
      batch, num_heads_q, num_heads_kv,
      total_seqlen_q, total_seqlen_kv,
      max_seqlen_q, max_seqlen_kv,
      head_dim, softmax_scale, is_causal,
      (const int*)cu_seqlens_q, (const int*)cu_seqlens_k,
      (float*)lse);
}

// Varlen SageV1 bridge: quantizes Q/K to INT8, then dispatches with varlen=true.
static void sagev1_varlen(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                          int scale_block_size, int q_dtype, int k_dtype, int v_dtype, int o_dtype,
                          int batch, int num_heads_q, int num_heads_kv,
                          int total_seqlen_q, int total_seqlen_kv, int max_seqlen_q, int max_seqlen_kv,
                          int head_dim, float softmax_scale, bool is_causal,
                          torch_ptr cu_seqlens_q, torch_ptr cu_seqlens_k,
                          int use_int8_pv, bool use_mean_bias, torch_ptr lse = 0) {
  if (mask && is_causal) {
    throw std::invalid_argument("ark::sagev1_varlen: mask and is_causal cannot both be set");
  }
  if (q_dtype != (int)BTLA_DTYPE::F16 && q_dtype != (int)BTLA_DTYPE::BF16) {
    throw std::invalid_argument("ark::sagev1_varlen: only FP16 and BF16 are supported for Q");
  }
  if (batch <= 0 || total_seqlen_q <= 0 || total_seqlen_kv <= 0) {
    throw std::invalid_argument("ark::sagev1_varlen: batch, total_seqlen_q, total_seqlen_kv must be > 0");
  }
  if (!cu_seqlens_q || !cu_seqlens_k) {
    throw std::invalid_argument("ark::sagev1_varlen: cu_seqlens_q and cu_seqlens_k must not be null");
  }

  // Flat 3-D [total, H, D] strides, kernel order: (seq, dim, head, batch).
  int q_hd = num_heads_q * head_dim;
  int k_hd = num_heads_kv * head_dim;
  int q_stride_s = q_hd,  q_stride_d = 1,  q_stride_h = head_dim,  q_stride_b = q_hd * total_seqlen_q;
  int k_stride_s = k_hd,  k_stride_d = 1,  k_stride_h = head_dim,  k_stride_b = k_hd * total_seqlen_kv;
  int v_stride_d = 1,     v_stride_s = k_hd,  v_stride_h = head_dim,  v_stride_b = k_hd * total_seqlen_kv;
  int o_stride_s = q_hd,  o_stride_d = 1,  o_stride_h = head_dim,  o_stride_b = q_hd * total_seqlen_q;

  BTLA_DTYPE dtype = static_cast<BTLA_DTYPE>(q_dtype);
  if (dtype == BTLA_DTYPE::BF16) {
    XpuWrapper::sagev1_varlen_impl<sycl::ext::oneapi::bfloat16>(
        (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask,
        scale_block_size, q_stride_s, q_stride_d, q_stride_h, q_stride_b,
        k_stride_s, k_stride_d, k_stride_h, k_stride_b,
        v_stride_d, v_stride_s, v_stride_h, v_stride_b,
        o_stride_s, o_stride_d, o_stride_h, o_stride_b,
        batch, num_heads_q, num_heads_kv,
        total_seqlen_q, total_seqlen_kv, max_seqlen_q, max_seqlen_kv,
        head_dim, softmax_scale, is_causal, bool(use_int8_pv),
        bool(use_mean_bias),
        (const int*)cu_seqlens_q, (const int*)cu_seqlens_k,
        (float*)lse);
  } else {
    XpuWrapper::sagev1_varlen_impl<sycl::half>(
        (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask,
        scale_block_size, q_stride_s, q_stride_d, q_stride_h, q_stride_b,
        k_stride_s, k_stride_d, k_stride_h, k_stride_b,
        v_stride_d, v_stride_s, v_stride_h, v_stride_b,
        o_stride_s, o_stride_d, o_stride_h, o_stride_b,
        batch, num_heads_q, num_heads_kv,
        total_seqlen_q, total_seqlen_kv, max_seqlen_q, max_seqlen_kv,
        head_dim, softmax_scale, is_causal, bool(use_int8_pv),
        bool(use_mean_bias),
        (const int*)cu_seqlens_q, (const int*)cu_seqlens_k,
        (float*)lse);
  }
}

static void sagev1_impl(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                        int scale_block_size, int q_dtype, int k_dtype, int v_dtype, int o_dtype,
                        int batch, int num_heads_q, int num_heads_kv, int seq_len_q, int seq_len_kv, int head_dim,
                        float softmax_scale, bool is_causal, bool use_int8_pv,
                        int tensor_layout, bool use_mean_bias, torch_ptr lse = 0,
                        int q_stride_s_in = -1, int q_stride_d_in = -1, int q_stride_h_in = -1, int q_stride_b_in = -1,
                        int k_stride_s_in = -1, int k_stride_d_in = -1, int k_stride_h_in = -1, int k_stride_b_in = -1,
                        int v_stride_d_in = -1, int v_stride_s_in = -1,
                        int v_stride_h_in = -1, int v_stride_b_in = -1) {
  if (mask && is_causal) {
    throw std::invalid_argument("ark::sagev1: mask and is_causal cannot both be set");
  }
  if (q_dtype != k_dtype || o_dtype != q_dtype || v_dtype != q_dtype) {
    throw std::invalid_argument("ark::sagev1: k_dtype and o_dtype must match q_dtype");
  }
  if (q_dtype != (int)BTLA_DTYPE::F16 && q_dtype != (int)BTLA_DTYPE::BF16) {
    throw std::invalid_argument("ark::sagev1: only F16 and BF16 are supported for q_dtype");
  }
  // Strides are expressed in elements following the tensor_layout dimension order.
  // A stride left at its default (-1) falls back to the canonical (packed) stride
  // derived from the shape, preserving the previous behaviour for contiguous inputs.
  // Passing the real tensor strides lets strided views (e.g. fused-QKV projections
  // with a non-canonical batch/head stride) reach the strided quantization kernels
  // without the caller materializing contiguous Q/K/V copies. The head-dimension
  // stride is always 1 for Q/K/V (enforced by the Python layer); O is freshly
  // allocated contiguous so its strides are always derived from the shape.
  int q_stride_s, q_stride_d, q_stride_h, q_stride_b;
  int k_stride_s, k_stride_d, k_stride_h, k_stride_b;
  int v_stride_d, v_stride_s, v_stride_h, v_stride_b;
  int o_stride_s, o_stride_d, o_stride_h, o_stride_b;
  if (tensor_layout == TENSOR_LAYOUT_HND) {
    int q_sh = seq_len_q * head_dim;
    int k_sh = seq_len_kv * head_dim;
    q_stride_s = head_dim;        q_stride_d = 1;    q_stride_h = q_sh;    q_stride_b = num_heads_q * q_sh;
    k_stride_s = head_dim;        k_stride_d = 1;    k_stride_h = k_sh;    k_stride_b = num_heads_kv * k_sh;
    v_stride_d = 1;               v_stride_s = head_dim;  v_stride_h = k_sh;    v_stride_b = num_heads_kv * k_sh;
    o_stride_s = head_dim;        o_stride_d = 1;    o_stride_h = q_sh;    o_stride_b = num_heads_q * q_sh;
  } else {  // NHD
    int q_hd = num_heads_q * head_dim;
    int k_hd = num_heads_kv * head_dim;
    q_stride_s = q_hd;            q_stride_d = 1;    q_stride_h = head_dim;  q_stride_b = seq_len_q * q_hd;
    k_stride_s = k_hd;            k_stride_d = 1;    k_stride_h = head_dim;  k_stride_b = seq_len_kv * k_hd;
    v_stride_d = 1;               v_stride_s = k_hd; v_stride_h = head_dim;  v_stride_b = seq_len_kv * k_hd;
    o_stride_s = q_hd;            o_stride_d = 1;    o_stride_h = head_dim;  o_stride_b = seq_len_q * q_hd;
  }
  // Override canonical strides with caller-supplied ones where provided.
  if (q_stride_s_in >= 0) q_stride_s = q_stride_s_in;
  if (q_stride_d_in >= 0) q_stride_d = q_stride_d_in;
  if (q_stride_h_in >= 0) q_stride_h = q_stride_h_in;
  if (q_stride_b_in >= 0) q_stride_b = q_stride_b_in;
  if (k_stride_s_in >= 0) k_stride_s = k_stride_s_in;
  if (k_stride_d_in >= 0) k_stride_d = k_stride_d_in;
  if (k_stride_h_in >= 0) k_stride_h = k_stride_h_in;
  if (k_stride_b_in >= 0) k_stride_b = k_stride_b_in;
  if (v_stride_d_in >= 0) v_stride_d = v_stride_d_in;
  if (v_stride_s_in >= 0) v_stride_s = v_stride_s_in;
  if (v_stride_h_in >= 0) v_stride_h = v_stride_h_in;
  if (v_stride_b_in >= 0) v_stride_b = v_stride_b_in;
  if (q_stride_d != 1 || k_stride_d != 1 || v_stride_d != 1) {
    throw std::invalid_argument("ark::sagev1: head-dim stride must be 1 for Q/K/V");
  }
#ifdef ARK_XPU
  if (use_int8_pv) {
    XpuWrapper::sagev1_pvi8((sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask,
                            scale_block_size, q_stride_s, q_stride_d, q_stride_h, q_stride_b, k_stride_s,
                            k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s, v_stride_h, v_stride_b,
                            o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv,
                            seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, (BTLA_DTYPE)q_dtype,
                            (float*)lse);
  } else {
    XpuWrapper::sagev1((sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, scale_block_size,
                       q_stride_s, q_stride_d, q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h,
                       k_stride_b, v_stride_d, v_stride_s, v_stride_h, v_stride_b, o_stride_s, o_stride_d,
                       o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv, seq_len_q, seq_len_kv, head_dim,
                       softmax_scale, is_causal, (BTLA_DTYPE)q_dtype, (float*)lse, use_mean_bias);
  }
#else
  throw std::runtime_error("ark::sagev1 is only supported on XPU");
#endif
}

static void sagev1(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                   int scale_block_size,
                   int q_dtype, int k_dtype, int v_dtype, int o_dtype, int batch, int num_heads_q, int num_heads_kv,
                   int seq_len_q, int seq_len_kv, int head_dim, float softmax_scale, bool is_causal,
                   int tensor_layout, bool use_mean_bias, torch_ptr lse = 0,
                   int q_stride_s_in = -1, int q_stride_d_in = -1, int q_stride_h_in = -1, int q_stride_b_in = -1,
                   int k_stride_s_in = -1, int k_stride_d_in = -1, int k_stride_h_in = -1, int k_stride_b_in = -1,
                   int v_stride_d_in = -1, int v_stride_s_in = -1,
                   int v_stride_h_in = -1, int v_stride_b_in = -1) {
  sagev1_impl(stream, Q, K, V, O, mask, scale_block_size, q_dtype, k_dtype, v_dtype, o_dtype, batch,
              num_heads_q, num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, false,
              tensor_layout, use_mean_bias, lse, q_stride_s_in, q_stride_d_in, q_stride_h_in, q_stride_b_in,
              k_stride_s_in, k_stride_d_in, k_stride_h_in, k_stride_b_in, v_stride_d_in, v_stride_s_in,
              v_stride_h_in, v_stride_b_in);
}

static void sagev1_pvi8(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                        int scale_block_size,
                        int q_dtype, int k_dtype, int v_dtype, int o_dtype, int batch, int num_heads_q, int num_heads_kv,
                        int seq_len_q, int seq_len_kv, int head_dim, float softmax_scale, bool is_causal,
                        int tensor_layout, bool use_mean_bias, torch_ptr lse = 0,
                        int q_stride_s_in = -1, int q_stride_d_in = -1, int q_stride_h_in = -1, int q_stride_b_in = -1,
                        int k_stride_s_in = -1, int k_stride_d_in = -1, int k_stride_h_in = -1, int k_stride_b_in = -1,
                        int v_stride_d_in = -1, int v_stride_s_in = -1,
                        int v_stride_h_in = -1, int v_stride_b_in = -1) {
  sagev1_impl(stream, Q, K, V, O, mask, scale_block_size, q_dtype, k_dtype, v_dtype, o_dtype, batch,
              num_heads_q, num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, true,
              tensor_layout, use_mean_bias, lse, q_stride_s_in, q_stride_d_in, q_stride_h_in, q_stride_b_in,
              k_stride_s_in, k_stride_d_in, k_stride_h_in, k_stride_b_in, v_stride_d_in, v_stride_s_in,
              v_stride_h_in, v_stride_b_in);
}

static void sage(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                 int scale_block_size, torch_ptr qscale, torch_ptr kscale,
                 int q_dtype, int k_dtype, int o_dtype, int batch, int num_heads_q,
                 int num_heads_kv, int seq_len_q, int seq_len_kv, int head_dim, float softmax_scale,
                 bool is_causal, int tensor_layout, torch_ptr lse = 0) {
  if (mask && is_causal) {
    throw std::invalid_argument("ark::sage: mask and is_causal cannot both be set");
  }
  int q_stride_s, q_stride_d, q_stride_h, q_stride_b;
  int k_stride_s, k_stride_d, k_stride_h, k_stride_b;
  int v_stride_d, v_stride_s, v_stride_h, v_stride_b;
  int o_stride_s, o_stride_d, o_stride_h, o_stride_b;
  if (tensor_layout == TENSOR_LAYOUT_HND) {
    int q_sh = seq_len_q * head_dim;
    int k_sh = seq_len_kv * head_dim;
    q_stride_s = head_dim;        q_stride_d = 1;    q_stride_h = q_sh;    q_stride_b = num_heads_q * q_sh;
    k_stride_s = head_dim;        k_stride_d = 1;    k_stride_h = k_sh;    k_stride_b = num_heads_kv * k_sh;
    v_stride_d = 1;               v_stride_s = head_dim;  v_stride_h = k_sh;    v_stride_b = num_heads_kv * k_sh;
    o_stride_s = head_dim;        o_stride_d = 1;    o_stride_h = q_sh;    o_stride_b = num_heads_q * q_sh;
  } else {  // NHD
    int q_hd = num_heads_q * head_dim;
    int k_hd = num_heads_kv * head_dim;
    q_stride_s = q_hd;            q_stride_d = 1;    q_stride_h = head_dim;  q_stride_b = seq_len_q * q_hd;
    k_stride_s = k_hd;            k_stride_d = 1;    k_stride_h = head_dim;  k_stride_b = seq_len_kv * k_hd;
    v_stride_d = 1;               v_stride_s = k_hd; v_stride_h = head_dim;  v_stride_b = seq_len_kv * k_hd;
    o_stride_s = q_hd;            o_stride_d = 1;    o_stride_h = head_dim;  o_stride_b = seq_len_q * q_hd;
  }
  ark::sdpa_impl_qks8_pvhalf((sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask,
                             scale_block_size, (void*)qscale, (void*)kscale, q_stride_s, q_stride_d, q_stride_h,
                             q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
                             v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch,
                             num_heads_q, num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal,
                             (BTLA_DTYPE)o_dtype, (float*)lse);
}

static void sage_pvi8(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                      int scale_block_size, torch_ptr qscale, torch_ptr kscale, torch_ptr vscale,
                      int q_dtype, int k_dtype, int o_dtype, int batch, int num_heads_q, int num_heads_kv, int seq_len_q,
                      int seq_len_kv, int head_dim, float softmax_scale, bool is_causal,
                 int tensor_layout, torch_ptr lse = 0) {
  if (mask && is_causal) {
    throw std::invalid_argument("ark::sage_pvi8: mask and is_causal cannot both be set");
  }
  int q_stride_s, q_stride_d, q_stride_h, q_stride_b;
  int k_stride_s, k_stride_d, k_stride_h, k_stride_b;
  int v_stride_d, v_stride_s, v_stride_h, v_stride_b;
  int o_stride_s, o_stride_d, o_stride_h, o_stride_b;
  if (tensor_layout == TENSOR_LAYOUT_HND) {
    int q_sh = seq_len_q * head_dim;
    int k_sh = seq_len_kv * head_dim;
    q_stride_s = head_dim;        q_stride_d = 1;    q_stride_h = q_sh;    q_stride_b = num_heads_q * q_sh;
    k_stride_s = head_dim;        k_stride_d = 1;    k_stride_h = k_sh;    k_stride_b = num_heads_kv * k_sh;
    v_stride_d = 1;               v_stride_s = head_dim;  v_stride_h = k_sh;    v_stride_b = num_heads_kv * k_sh;
    o_stride_s = head_dim;        o_stride_d = 1;    o_stride_h = q_sh;    o_stride_b = num_heads_q * q_sh;
  } else {  // NHD
    int q_hd = num_heads_q * head_dim;
    int k_hd = num_heads_kv * head_dim;
    q_stride_s = q_hd;            q_stride_d = 1;    q_stride_h = head_dim;  q_stride_b = seq_len_q * q_hd;
    k_stride_s = k_hd;            k_stride_d = 1;    k_stride_h = head_dim;  k_stride_b = seq_len_kv * k_hd;
    v_stride_d = 1;               v_stride_s = k_hd; v_stride_h = head_dim;  v_stride_b = seq_len_kv * k_hd;
    o_stride_s = q_hd;            o_stride_d = 1;    o_stride_h = head_dim;  o_stride_b = seq_len_q * q_hd;
  }
  ark::sdpa_impl_qks8_pvi8((sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask,
                           scale_block_size, (void*)qscale, (void*)kscale, (void*)vscale, q_stride_s, q_stride_d,
                           q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d,
                           v_stride_s, v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b,
                           batch, num_heads_q, num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale,
                           is_causal, (BTLA_DTYPE)o_dtype, (float*)lse);
}

static void sage_sparse(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                        int scale_block_size, torch_ptr qscale, torch_ptr kscale, torch_ptr lut,
                        torch_ptr valid_block_num, int num_q_blocks, int num_k_blocks, int q_tile_override, int q_stride_s, int q_stride_d,
                        int q_stride_h, int q_stride_b, int k_stride_s, int k_stride_d, int k_stride_h, int k_stride_b,
                        int v_stride_d, int v_stride_s, int v_stride_h, int v_stride_b, int o_stride_s,
                        int o_stride_d, int o_stride_h, int o_stride_b, int q_dtype, int k_dtype, int o_dtype,
                        int batch, int num_heads_q, int num_heads_kv, int seq_len_q, int seq_len_kv, int head_dim,
                        float softmax_scale, bool is_causal) {
  if (mask && is_causal) {
    throw std::invalid_argument("ark::sage_sparse: mask and is_causal cannot both be set");
  }
  if (!lut || !valid_block_num) {
    throw std::invalid_argument("ark::sage_sparse: lut and valid_block_num must be provided");
  }
  auto matches_block_size = [](int seq_len, int num_blocks, int block_size) {
    return block_size > 0 && num_blocks == ((seq_len + block_size - 1) / block_size);
  };
  const bool key_block_is_64 = matches_block_size(seq_len_kv, num_k_blocks, 64);
  if (!key_block_is_64) {
    throw std::invalid_argument("ark::sage_sparse: only key block size 64 is supported");
  }
  if (head_dim == 64) {
    if (!matches_block_size(seq_len_q, num_q_blocks, 64)) {
      throw std::invalid_argument("ark::sage_sparse: head_dim=64 requires query block size 64");
    }
    ark::sdpa_impl_qks8_sparse_d64_pvhalf(
        (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, scale_block_size, (void*)qscale,
        (void*)kscale, (void*)lut, (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s,
        q_stride_d, q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
        v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv,
        seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, (BTLA_DTYPE)o_dtype);
    return;
  }
  if (head_dim == 128) {
    if (matches_block_size(seq_len_q, num_q_blocks, 256)) {
      ark::sdpa_impl_qks8_sparse_qtile256_row64k_pvhalf(
          (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, scale_block_size, (void*)qscale,
          (void*)kscale, (void*)lut, (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s,
          q_stride_d, q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
          v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv,
          seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, (BTLA_DTYPE)o_dtype);
      return;
    }
    if (matches_block_size(seq_len_q, num_q_blocks, 64)) {
      ark::sdpa_impl_qks8_sparse_row_linear_pvhalf(
          (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, scale_block_size, (void*)qscale,
          (void*)kscale, (void*)lut, (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s,
          q_stride_d, q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
          v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv,
          seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, (BTLA_DTYPE)o_dtype);
      return;
    }
    throw std::invalid_argument("ark::sage_sparse: head_dim=128 supports query block sizes 64 and 256 only");
  }
  throw std::invalid_argument("ark::sage_sparse: unsupported head_dim; supported values are 64 and 128");
}

static void block_sparse_sdpa(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                              torch_ptr lut, torch_ptr valid_block_num, int num_q_blocks, int num_k_blocks,
                              int q_tile_override, int q_stride_s, int q_stride_d, int q_stride_h, int q_stride_b,
                              int k_stride_s, int k_stride_d, int k_stride_h, int k_stride_b, int v_stride_d,
                              int v_stride_s, int v_stride_h, int v_stride_b, int o_stride_s, int o_stride_d,
                              int o_stride_h, int o_stride_b, int q_dtype, int batch, int num_heads_q,
                              int num_heads_kv, int seq_len_q, int seq_len_kv, int head_dim, float softmax_scale,
                              bool is_causal, torch_ptr execution_schedule, torch_ptr execution_schedule_rounds,
                              int execution_schedule_max_rounds, torch_ptr k_block_valid) {
  if (q_dtype != (int)FlashAttnDtype::FP16 && q_dtype != (int)FlashAttnDtype::BF16) {
    throw std::invalid_argument("ark::block_sparse_sdpa: q_dtype must be FP16 or BF16");
  }
  if (mask && is_causal) {
    throw std::invalid_argument("ark::block_sparse_sdpa: mask and is_causal cannot both be set");
  }
  if (!lut || !valid_block_num) {
    throw std::invalid_argument("ark::block_sparse_sdpa: lut and valid_block_num must be provided");
  }
  auto matches_block_size = [](int seq_len, int num_blocks, int block_size) {
    return block_size > 0 && num_blocks == ((seq_len + block_size - 1) / block_size);
  };
  const bool is_bf16 = (q_dtype == (int)FlashAttnDtype::BF16);
  const bool query_block_is_128 = head_dim == 128 && is_bf16 && !is_causal && !mask &&
                                  q_tile_override == 128 && matches_block_size(seq_len_q, num_q_blocks, 128);
  const bool key_block_is_64 = matches_block_size(seq_len_kv, num_k_blocks, 64);
  if (!key_block_is_64 &&
      !(query_block_is_128 && matches_block_size(seq_len_kv, num_k_blocks, 128))) {
    throw std::invalid_argument(
        "ark::block_sparse_sdpa: key block size must be 64, or 128 with non-causal, unmasked BF16 Q128 routing");
  }
  if (k_block_valid && !key_block_is_64) {
    throw std::invalid_argument(
        "ark::block_sparse_sdpa: k_block_valid requires a 64-token key block grid");
  }
  if ((execution_schedule || execution_schedule_rounds) && !is_bf16) {
    throw std::invalid_argument("ark::block_sparse_sdpa: execution schedules are currently BF16-only");
  }
  if (head_dim == 64) {
    if (!matches_block_size(seq_len_q, num_q_blocks, 64)) {
      throw std::invalid_argument("ark::block_sparse_sdpa: head_dim=64 requires query block size 64");
    }
    if (is_bf16) {
      ark::sdpa_impl_bf16_sparse_sdpa_d64(
          (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
          (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d, q_stride_h,
          q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s, v_stride_h,
          v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv, seq_len_q,
          seq_len_kv, head_dim, softmax_scale, is_causal, (void*)k_block_valid);
    } else {
      ark::sdpa_impl_fp16_sparse_sdpa_d64(
          (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
          (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d, q_stride_h,
          q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s, v_stride_h,
          v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv, seq_len_q,
          seq_len_kv, head_dim, softmax_scale, is_causal, (void*)k_block_valid);
    }
    return;
  }
  if (head_dim == 128) {
    if (query_block_is_128) {
      if (execution_schedule || execution_schedule_rounds) {
        throw std::invalid_argument("ark::block_sparse_sdpa: Q128 routing does not support execution schedules");
      }
      ark::sdpa_impl_bf16_sparse_sdpa_qtile128_row64k(
          (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, nullptr, (void*)lut,
          (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d, q_stride_h,
          q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s, v_stride_h,
          v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv, seq_len_q,
          seq_len_kv, head_dim, softmax_scale, false, 128, (void*)k_block_valid);
      return;
    }
    if (matches_block_size(seq_len_q, num_q_blocks, 256)) {
      if (q_tile_override != 256) {
        throw std::invalid_argument(
            "ark::block_sparse_sdpa: head_dim=128 query block size 256 requires q_tile_override=256");
      }
      if (is_bf16) {
        ark::sdpa_impl_bf16_sparse_sdpa_qtile256_row64k(
            (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
            (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d, q_stride_h,
            q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s, v_stride_h,
            v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv, seq_len_q,
            seq_len_kv, head_dim, softmax_scale, is_causal, 256, (int const*)execution_schedule,
            (int const*)execution_schedule_rounds, execution_schedule_max_rounds, (void*)k_block_valid);
      } else {
        ark::sdpa_impl_fp16_sparse_sdpa_qtile256_row64k(
            (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
            (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d, q_stride_h,
            q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s, v_stride_h,
            v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv, seq_len_q,
            seq_len_kv, head_dim, softmax_scale, is_causal, 256, (void*)k_block_valid);
      }
      return;
    }
    if (matches_block_size(seq_len_q, num_q_blocks, 64)) {
      if (q_tile_override == 512) {
        if (!is_bf16) {
          throw std::invalid_argument("ark::block_sparse_sdpa: q_tile_override=512 is BF16-only");
        }
        ark::sdpa_impl_bf16_sparse_sdpa_qtile256_row64k(
            (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
            (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d,
            q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
            v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q,
            num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, 64,
            (int const*)execution_schedule, (int const*)execution_schedule_rounds,
            execution_schedule_max_rounds, (void*)k_block_valid);
        return;
      }
      if (q_tile_override == 256) {
        if (is_bf16) {
          ark::sdpa_impl_bf16_sparse_sdpa_qtile256_row64k(
              (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
              (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d,
              q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
              v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q,
              num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, 64,
              (int const*)execution_schedule, (int const*)execution_schedule_rounds,
              execution_schedule_max_rounds, (void*)k_block_valid);
        } else {
          ark::sdpa_impl_fp16_sparse_sdpa_qtile256_row64k(
              (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
              (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d,
              q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
              v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q,
              num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, 64, (void*)k_block_valid);
        }
        return;
      }
      if (q_tile_override == 128) {
        if (is_bf16) {
          ark::sdpa_impl_bf16_sparse_sdpa_qtile128_row64k(
              (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
              (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d,
              q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
              v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q,
              num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, 64, (void*)k_block_valid);
        } else {
          ark::sdpa_impl_fp16_sparse_sdpa_qtile128_row64k(
              (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
              (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d,
              q_stride_h, q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s,
              v_stride_h, v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q,
              num_heads_kv, seq_len_q, seq_len_kv, head_dim, softmax_scale, is_causal, 64, (void*)k_block_valid);
        }
        return;
      }
      if (is_bf16) {
        ark::sdpa_impl_bf16_sparse_sdpa_row_linear(
            (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
            (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d, q_stride_h,
            q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s, v_stride_h,
            v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv, seq_len_q,
            seq_len_kv, head_dim, softmax_scale, is_causal, (void*)k_block_valid);
      } else {
        ark::sdpa_impl_fp16_sparse_sdpa_row_linear(
            (sycl::queue*)stream, (void*)Q, (void*)K, (void*)V, (void*)O, (void*)mask, (void*)lut,
            (void*)valid_block_num, num_q_blocks, num_k_blocks, q_tile_override, q_stride_s, q_stride_d, q_stride_h,
            q_stride_b, k_stride_s, k_stride_d, k_stride_h, k_stride_b, v_stride_d, v_stride_s, v_stride_h,
            v_stride_b, o_stride_s, o_stride_d, o_stride_h, o_stride_b, batch, num_heads_q, num_heads_kv, seq_len_q,
            seq_len_kv, head_dim, softmax_scale, is_causal, (void*)k_block_valid);
      }
      return;
    }
    throw std::invalid_argument(
        "ark::block_sparse_sdpa: head_dim=128 supports query block sizes 64 and 256, "
        "or 128 for non-causal, unmasked BF16");
  }
  throw std::invalid_argument("ark::block_sparse_sdpa: unsupported head_dim; supported values are 64 and 128");
}

static void moe_gemm_wrapper(torch_ptr stream, torch_ptr activations, torch_ptr weights, torch_ptr scales,
                             torch_ptr outputs, int dtype, int N, int K, torch_ptr num_tokens_per_expert,
                             int num_experts) {
  ark::moe_gemm((sycl::queue*)stream, (void*)activations, (void*)weights, scales ? (void*)scales : nullptr,
                (void*)outputs, (BTLA_DTYPE)(dtype), N, K, (int*)num_tokens_per_expert, num_experts);
}

static void moe_gemm_decode_wrapper(torch_ptr stream, torch_ptr activations, torch_ptr weights, torch_ptr scales,
                                    torch_ptr zeros, torch_ptr outputs, torch_ptr expert_id_per_token_buf,
                                    int act_dtype, int weight_dtype, int N, int K, int group_size,
                                    torch_ptr num_tokens_per_expert, int num_experts, int total_tokens, bool asym) {
  ark::moe_gemm_decode((sycl::queue*)stream, (void*)activations, (void*)weights, scales ? (void*)scales : nullptr,
                       zeros ? (void*)zeros : nullptr, (void*)outputs, (int*)expert_id_per_token_buf,
                       (BTLA_DTYPE)(act_dtype), (BTLA_DTYPE)(weight_dtype), N, K, group_size,
                       (int*)num_tokens_per_expert, num_experts, total_tokens, asym);
}

static void moe_gemm_prefill_wrapper(torch_ptr stream, torch_ptr activations, torch_ptr weights, torch_ptr scales,
                                     torch_ptr zeros, torch_ptr outputs, torch_ptr dequant_workspace, int act_dtype,
                                     int weight_dtype, int N, int K, int group_size, torch_ptr num_tokens_per_expert,
                                     int num_experts, int total_tokens, bool asym) {
  ark::moe_gemm_prefill((sycl::queue*)stream, (void*)activations, (void*)weights, scales ? (void*)scales : nullptr,
                        zeros ? (void*)zeros : nullptr, (void*)outputs,
                        dequant_workspace ? (void*)dequant_workspace : nullptr, (BTLA_DTYPE)(act_dtype),
                        (BTLA_DTYPE)(weight_dtype), N, K, group_size, (int*)num_tokens_per_expert, num_experts,
                        total_tokens, asym);
}

// Variant A: FP8 per-tensor DPAS grouped GEMM (mirrors vllm-xpu-kernels'
// `cutlass_grouped_gemm_xe2_impl` FP8 branch). `scales` is [E] FP32.
// Weights are [E, K, N] row-major uint8. STATUS: NEEDS-HARDWARE-VALIDATION.
static void moe_gemm_prefill_fp8_dpas_wrapper(torch_ptr stream, torch_ptr activations, torch_ptr weights,
                                              torch_ptr scales, torch_ptr outputs, int act_dtype, int weight_dtype,
                                              int N, int K, torch_ptr num_tokens_per_expert, int num_experts,
                                              int total_tokens) {
  ark::moe_gemm_prefill_fp8_dpas((sycl::queue*)stream, (void*)activations, (void*)weights, (void*)scales,
                                 (void*)outputs, (BTLA_DTYPE)(act_dtype), (BTLA_DTYPE)(weight_dtype), N, K,
                                 (int*)num_tokens_per_expert, num_experts, total_tokens);
}

// INT8 sibling of `moe_gemm_prefill_fp8_dpas`: `scales` is [E] FP32,
// weights are [E, K, N] row-major int8. Storage-only INT8 (DPAS still
// runs on activation dtype after in-register upcast). STATUS:
// NEEDS-HARDWARE-VALIDATION.
static void moe_gemm_prefill_int_dpas_wrapper(torch_ptr stream, torch_ptr activations, torch_ptr weights,
                                              torch_ptr scales, torch_ptr outputs, int act_dtype, int weight_dtype,
                                              int N, int K, torch_ptr num_tokens_per_expert, int num_experts,
                                              int total_tokens) {
  ark::moe_gemm_prefill_int_dpas((sycl::queue*)stream, (void*)activations, (void*)weights, (void*)scales,
                                 (void*)outputs, (BTLA_DTYPE)(act_dtype), (BTLA_DTYPE)(weight_dtype), N, K,
                                 (int*)num_tokens_per_expert, num_experts, total_tokens);
}

// W4A8 MoE: int4 weights re-scaled to int8 (AUTO_S8), int8 DPAS compute,
// per-token dynamically quantized int8 activations. `weights_s8` is
// [E, N, K] int8 and `wscales` is [E, N, K/rescale_block] FP32, both produced
// by `moe_w4a8_prepack`. STATUS: NEEDS-HARDWARE-VALIDATION.
static void moe_w4a8_prepack_wrapper(torch_ptr stream, torch_ptr weights_s4, torch_ptr scales,
                                     torch_ptr weights_s8, torch_ptr wscales, int act_dtype, int num_experts,
                                     int N, int K, int group_size, int rescale_group_size) {
  ark::moe_w4a8_prepack((sycl::queue*)stream, (void*)weights_s4, (void*)scales, (void*)weights_s8,
                        (void*)wscales, (BTLA_DTYPE)(act_dtype), num_experts, N, K, group_size,
                        rescale_group_size);
}

// `qact`/`ascale` are optional pre-quantized activations (0 = quantize in the
// call); `row_to_token`/`routing_weights`/`fused_out` are the optional fused
// top-k reduction (0 = write the unreduced `[T, N]` output).
static void moe_gemm_w4a8_wrapper(torch_ptr stream, torch_ptr activations, torch_ptr weights_s8,
                                  torch_ptr wscales, torch_ptr outputs, int act_dtype, int N, int K,
                                  int rescale_block_size, torch_ptr num_tokens_per_expert, int num_experts,
                                  int total_tokens, int phase, torch_ptr qact, torch_ptr ascale,
                                  torch_ptr row_to_token, torch_ptr routing_weights, torch_ptr fused_out,
                                  int fused_batch) {
  ark::moe_gemm_w4a8((sycl::queue*)stream, (void*)activations, (void*)weights_s8, (void*)wscales, (void*)outputs,
                     (BTLA_DTYPE)(act_dtype), N, K, rescale_block_size, (int*)num_tokens_per_expert, num_experts,
                     total_tokens, phase, (const void*)qact, (const float*)ascale, (const int*)row_to_token,
                     (const float*)routing_weights, (float*)fused_out, fused_batch);
}

// Standalone per-token activation quantization -- the pass `moe_gemm_w4a8`
// runs internally, exposed so it can be timed on its own and so a caller can
// pre-quantize once and hand the result back as `qact`/`ascale`.
static void moe_w4a8_quant_act_wrapper(torch_ptr stream, torch_ptr activations, torch_ptr qact, torch_ptr ascale,
                                       int act_dtype, int total_tokens, int K) {
  ark::moe_w4a8_quant_act((sycl::queue*)stream, (const void*)activations, (void*)qact, (void*)ascale,
                          (BTLA_DTYPE)(act_dtype), total_tokens, K);
}

static void sage_dynamic_quant(torch_ptr stream, torch_ptr input, torch_ptr bias, torch_ptr output, torch_ptr scale_out,
                               int num_rows, int head_dim, int block_size) {
  auto* q = (sycl::queue*)stream;
  auto* in_ptr = (sycl::half*)input;
  auto* bias_ptr = bias ? (sycl::half*)bias : nullptr;
  auto* out_ptr = (int8_t*)output;
  auto* scale_ptr = (float*)scale_out;

  int num_blocks = num_rows / block_size;
  int elems_per_block = block_size * head_dim;

  // Work-group size: use 256 threads (16 sub-groups × 16 lanes).
  // For block_size=1, head_dim=128: 128 elements / 256 threads < 1, so we use smaller WG.
  // For block_size=64, head_dim=128: 8192 elements / 256 threads = 32 elements per thread.
  constexpr int SG_SIZE = 32;
  constexpr int MAX_Reg = 64;
  constexpr int MAX_WG_SIZE = 512;
  constexpr int Unroll = 8;
  if (elems_per_block > MAX_Reg * MAX_WG_SIZE) {
    int wg_size = (elems_per_block <= 256) ? SG_SIZE : 256;
    // Ensure wg_size is a multiple of SG_SIZE
    wg_size = ((wg_size + SG_SIZE - 1) / SG_SIZE) * SG_SIZE;

    q->parallel_for(sycl::nd_range<1>(num_blocks * wg_size, wg_size),
                    [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(SG_SIZE)]] {
                      int block_id = item.get_group(0);
                      int tid = item.get_local_id(0);
                      auto wg = item.get_group();
                      auto* block_in = in_ptr + (size_t)block_id * elems_per_block;
                      auto* block_bias = bias_ptr ? bias_ptr + (size_t)block_id * elems_per_block : nullptr;
                      auto* block_out = out_ptr + (size_t)block_id * elems_per_block;

                      // Phase 1: compute absmax across entire block
                      float local_max = 0.0f;
                      sycl::vec<sycl::half, Unroll> local_data, local_max_vec;
                      local_max_vec = sycl::vec<sycl::half, Unroll>(0.0f);
                      for (int i = tid * Unroll; i < elems_per_block; i += wg_size * Unroll) {
                        local_data = *(sycl::vec<sycl::half, Unroll>*)(&block_in[i]);
                        if (block_bias) {
                          local_data = local_data - *(sycl::vec<sycl::half, Unroll>*)(&block_bias[i]);
                        }
                        local_max_vec = sycl::fmax(local_max_vec, sycl::fabs(local_data));
                      }
                      for (int i = 0; i < Unroll; ++i) {
                        local_max = sycl::fmax(local_max, static_cast<float>(local_max_vec[i]));
                      }
                      float absmax = sycl::reduce_over_group(wg, local_max, sycl::maximum<float>{});

                      // Compute scale
                      float inv_scale = (absmax > 0.0f) ? (127.0f / absmax) : 0.0f;

                      // Store scale (one thread writes)
                      if (tid == 0) {
                        scale_ptr[block_id] = absmax / 127.0f;
                      }

                      // Phase 2: fused quantize
                      for (int i = tid * Unroll; i < elems_per_block; i += wg_size * Unroll) {
#pragma unroll
                        for (int j = 0; j < Unroll; ++j) {
                          float val = static_cast<float>(block_in[i + j]);
                          if (block_bias) {
                            val -= static_cast<float>(block_bias[i + j]);
                          }
                          val *= inv_scale;
                          int iv = static_cast<int>(val + (val >= 0.0f ? 0.5f : -0.5f));
                          iv = sycl::clamp(iv, -127, 127);
                          block_out[i + j] = static_cast<int8_t>(iv);
                        }
                      }
                    });
  } else {
    int wg_size = MAX_WG_SIZE;
    q->parallel_for(sycl::nd_range<1>(num_blocks * wg_size, wg_size),
                    [=](sycl::nd_item<1> item) [[intel::reqd_sub_group_size(SG_SIZE)]] {
                      int block_id = item.get_group(0);
                      int tid = item.get_local_id(0);
                      auto wg = item.get_group();
                      auto* block_in = in_ptr + (size_t)block_id * elems_per_block;
                      auto* block_bias = bias_ptr ? bias_ptr + (size_t)block_id * elems_per_block : nullptr;
                      auto* block_out = out_ptr + (size_t)block_id * elems_per_block;

                      // Phase 1: compute absmax across entire block
                      float local_max = 0.0f;
                      sycl::vec<sycl::half, Unroll> local_data[MAX_Reg / Unroll], local_max_vec;
                      local_max_vec = sycl::vec<sycl::half, Unroll>(0.0f);
                      int local_i = 0;
                      for (int i = tid * Unroll; i < elems_per_block; i += wg_size * Unroll, local_i++) {
                        local_data[local_i] = *(sycl::vec<sycl::half, Unroll>*)&block_in[i];
                        if (block_bias) {
                          local_data[local_i] = local_data[local_i] - *(sycl::vec<sycl::half, Unroll>*)(&block_bias[i]);
                        }
                        local_max_vec = sycl::fmax(local_max_vec, sycl::fabs(local_data[local_i]));
                      }
#pragma unroll
                      for (int i = 0; i < Unroll; ++i) {
                        local_max = sycl::fmax(local_max, static_cast<float>(local_max_vec[i]));
                      }
                      float absmax = sycl::reduce_over_group(wg, local_max, sycl::maximum<float>{});

                      // Compute scale
                      float inv_scale = (absmax > 0.0f) ? (127.0f / absmax) : 0.0f;

                      // Store scale (one thread writes)
                      if (tid == 0) {
                        scale_ptr[block_id] = absmax / 127.0f;
                      }

                      // Phase 2: fused quantize
                      local_i = 0;
                      for (int i = tid * Unroll; i < elems_per_block; i += wg_size * Unroll, local_i++) {
                        sycl::vec<float, Unroll> val =
                            local_data[local_i].template convert<float, sycl::rounding_mode::automatic>();
                        val = val * inv_scale;
                        val = sycl::round(val);
                        val = sycl::clamp(val, -127, 127);
                        sycl::vec<int8_t, Unroll> qv = val.template convert<int8_t, sycl::rounding_mode::automatic>();
                        *(sycl::vec<int8_t, Unroll>*)(&block_out[i]) = qv;
                      }
                    });
  }
}

static void sage_compute_seq_mean_bias_layout(torch_ptr stream, torch_ptr input, torch_ptr output, int batch,
                                              int num_heads, int seq, int head_dim, int stride_seq, int stride_dim,
                                              int stride_head, int stride_batch) {
  auto* q = (sycl::queue*)stream;
  auto* in_ptr = (sycl::half*)input;
  auto* out_ptr = (sycl::half*)output;
  if (stride_dim != 1) {
    throw std::invalid_argument("ark::sage_compute_seq_mean_bias_layout: head-dim stride must be 1");
  }
  if (ark::XpuWrapper::is_packed_hnd(stride_seq, stride_dim, stride_head, stride_batch, num_heads, seq, head_dim)) {
    ark::XpuWrapper::compute_seq_mean_bias<sycl::half>(q, in_ptr, out_ptr, batch * num_heads, seq, head_dim);
  } else {
    ark::XpuWrapper::compute_seq_mean_bias_strided<sycl::half>(q, in_ptr, out_ptr, batch, num_heads, seq, head_dim,
                                                               stride_seq, stride_dim, stride_head, stride_batch);
  }
}

static void sage_dynamic_quant_layout(torch_ptr stream, torch_ptr input, torch_ptr bias, torch_ptr output,
                                      torch_ptr scale_out, int batch, int num_heads, int seq, int head_dim,
                                      int block_size, int stride_seq, int stride_dim, int stride_head,
                                      int stride_batch) {
  auto* q = (sycl::queue*)stream;
  auto* in_ptr = (sycl::half*)input;
  auto* bias_ptr = bias ? (sycl::half*)bias : nullptr;
  auto* out_ptr = (int8_t*)output;
  auto* scale_ptr = (float*)scale_out;
  if (block_size <= 0) {
    throw std::invalid_argument("ark::sage_dynamic_quant_layout: block_size must be > 0");
  }
  if (stride_dim != 1) {
    throw std::invalid_argument("ark::sage_dynamic_quant_layout: head-dim stride must be 1");
  }
  int n_seq_blk = (seq + block_size - 1) / block_size;
  bool force_strided = ark::env_params::Instance()->sage_disable_packed_hnd_fast != 0;
  if (!force_strided &&
      ark::XpuWrapper::is_packed_hnd(stride_seq, stride_dim, stride_head, stride_batch, num_heads, seq, head_dim)) {
    ark::XpuWrapper::sage_dynamic_quant<sycl::half>(q, in_ptr, out_ptr, scale_ptr, batch * num_heads, seq, n_seq_blk,
                                                    head_dim, block_size, bias_ptr);
  } else {
    ark::XpuWrapper::sage_dynamic_quant_strided<sycl::half>(q, in_ptr, out_ptr, scale_ptr, batch, num_heads, seq,
                                                            n_seq_blk, head_dim, block_size, stride_seq, stride_dim,
                                                            stride_head, stride_batch, bias_ptr);
  }
}

static void sage_dynamic_quant_v_layout(torch_ptr stream, torch_ptr input, torch_ptr output, torch_ptr scale_out,
                                        int batch, int num_heads, int seq, int head_dim, int block_size,
                                        int stride_dim, int stride_seq, int stride_head, int stride_batch) {
  auto* q = (sycl::queue*)stream;
  auto* in_ptr = (sycl::half*)input;
  auto* out_ptr = (int8_t*)output;
  auto* scale_ptr = (float*)scale_out;
  if (block_size <= 0) {
    throw std::invalid_argument("ark::sage_dynamic_quant_v_layout: block_size must be > 0");
  }
  if (stride_dim != 1) {
    throw std::invalid_argument("ark::sage_dynamic_quant_v_layout: head-dim stride must be 1");
  }
  int n_seq_blk = (seq + block_size - 1) / block_size;
  bool force_strided = ark::env_params::Instance()->sage_disable_packed_hnd_fast != 0;
  if (!force_strided &&
      ark::XpuWrapper::is_packed_hnd(stride_seq, stride_dim, stride_head, stride_batch, num_heads, seq, head_dim)) {
    ark::XpuWrapper::sage_dynamic_quant_v<sycl::half>(q, in_ptr, out_ptr, scale_ptr, batch * num_heads, seq,
                                                      n_seq_blk, head_dim, block_size);
  } else {
    ark::XpuWrapper::sage_dynamic_quant_v_strided<sycl::half>(q, in_ptr, out_ptr, scale_ptr, batch, num_heads, seq,
                                                              n_seq_blk, head_dim, block_size, stride_dim, stride_seq,
                                                              stride_head, stride_batch);
  }
}

#if defined(ARK_SYCL_TLA)
// Scratch-pool slot for the ``[D, D]`` Hadamard staging buffer the XMX path
// below needs in the activation dtype. ``DeviceMemoryPool`` (``utils.hpp``)
// hands out one grow-on-demand slab per (slot, device UUID, context, queue)
// key, reused across every later call on that queue; slots 0-10 are already
// claimed (see the slot table on ``DeviceMemoryPool::MaxLocNum``), so this one
// takes 11 rather than aliasing a live scratch buffer.
constexpr size_t kHadamardStagingScratchLoc = 11;

// Body of the XMX path, templated over the activation dtype
// (``cute::half_t`` / ``cute::bfloat16_t``) so the FP16 and BF16 entry points
// share a single implementation.
//
// ``h_ptr`` is the caller's FP32 Hadamard matrix; the staging buffer holds its
// transpose in ``T``, which is the layout the ``C = A @ B^T`` GEMM needs (see
// ``convert_hadamard_to_dtype``). Every call rewrites all ``D * D`` elements,
// so reusing one slab across calls with different matrices is safe: the two
// launches that touch it go to the same queue, and the extension's queues are
// in-order (see the note in `DeviceMemoryPool::get_scratch_ptr`).
template <typename T>
static void xmx_hadamard_quant_impl(sycl::queue* q, torch_ptr x, const float* h_ptr, uint8_t* codes_ptr,
                                    uint8_t* scale_ptr, int64_t total_groups) {
  constexpr size_t kElems =
      static_cast<size_t>(XpuMxfp4Hadamard::kHadamardDim) * static_cast<size_t>(XpuMxfp4Hadamard::kHadamardDim);
  // The request size is a compile-time constant, so the slab is allocated on
  // the first call for a queue and then never grows -- the pool's grow path
  // (which frees the old slab in place) is unreachable from here.
  auto* pool = DeviceMemoryPool::Instance();
  auto* h_t = static_cast<T*>(pool->get_scratch_mem(sizeof(T) * kElems, kHadamardStagingScratchLoc, q));
  if (h_t == nullptr) {
    throw std::runtime_error("ark::mxfp4_hadamard_quant: failed to acquire the Hadamard staging buffer");
  }
  ark::xmx_hadamard_detail::convert_hadamard_to_dtype<T>(q, h_ptr, h_t);
  ark::xmx_hadamard_detail::mxfp4_hadamard_quant_xmx<T>(q, reinterpret_cast<const T*>(x), h_t, codes_ptr, scale_ptr,
                                                        total_groups);
}
#endif  // ARK_SYCL_TLA

// Activation-only fused kernel: normalized Hadamard + MXFP4 quant.
// x:         [num_rows, k]      FP16 or BF16
// hadamard:  [D, D]             FP32, row major, already normalized by 1/sqrt(D)
// hadamard_dim: D, one of 32 (GEMM activations), 64, 128 (attention head dim),
//            256 or 512. The quantization group stays at 32 for all of them, so
//            a D = 128 row yields 4 MXFP4 groups. Every D > 32 implements the
//            FWHT path only.
// use_fwht:  true when hadamard is the normalized Sylvester matrix, which is the
//            only matrix the butterfly network implements. The caller decides so
//            that the hot path does not pay for a device-side comparison.
// use_xmx:   opt-in XMX path (requires an ARK_SYCL_TLA build). Uses the
//            relaxed numerical contract of xpu_mxfp4_hadamard_xmx.hpp (H stored
//            in the activation dtype, DPAS accumulation); tolerance-based, not
//            bit-exact. D = 32 only.
// use_quant_only: strip the Hadamard transform and quantize the raw activation
//            (quant-only baseline: byte-identical traffic to the fused path, so
//            the bandwidth ratio isolates the cost of the transform). Ignored
//            on the XMX path.
// use_stream_only: strip the transform *and* the quantization math, keeping the
//            loads, the packing shape and the stores (traffic-matched roofline
//            baseline). Mutually exclusive with use_quant_only.
// out_codes: [num_rows, k / 2]  uint8, two packed FP4 codes per byte
// out_scale: [num_rows, k / 32] uint8, one E8M0 exponent per 32-element group
static void mxfp4_hadamard_quant(torch_ptr stream, torch_ptr x, torch_ptr hadamard, torch_ptr out_codes,
                                 torch_ptr out_scale, int64_t num_rows, int64_t k, int in_dtype, bool use_fwht,
                                 bool use_xmx, bool use_quant_only, int64_t hadamard_dim, bool use_stream_only) {
  if (!stream) {
    throw std::invalid_argument("ark::mxfp4_hadamard_quant: stream must not be null");
  }
  if (!x || !hadamard || !out_codes || !out_scale) {
    throw std::invalid_argument("ark::mxfp4_hadamard_quant: input/output pointers must not be null");
  }
  if (num_rows <= 0 || k <= 0) {
    throw std::invalid_argument("ark::mxfp4_hadamard_quant: num_rows and k must be positive");
  }
  if (k % ark::XpuMxfp4Hadamard::kGroupSize != 0) {
    throw std::invalid_argument("ark::mxfp4_hadamard_quant: k must be a multiple of 32");
  }
  if (use_quant_only && use_stream_only) {
    throw std::invalid_argument("ark::mxfp4_hadamard_quant: use_quant_only and use_stream_only are exclusive");
  }
  const bool baseline = use_quant_only || use_stream_only;
  // The baselines run on the flat [total_groups, 32] view, so the transform
  // dimension is irrelevant to them and is not validated in that case.
  if (!baseline) {
    if (!ark::XpuMxfp4Hadamard::is_supported_hadamard_dim(hadamard_dim)) {
      throw std::invalid_argument("ark::mxfp4_hadamard_quant: hadamard_dim must be 32, 64, 128, 256 or 512");
    }
    if (k % hadamard_dim != 0) {
      throw std::invalid_argument("ark::mxfp4_hadamard_quant: k must be a multiple of hadamard_dim");
    }
    if (hadamard_dim > ark::XpuMxfp4Hadamard::kGroupSize) {
      if (!use_fwht) {
        throw std::invalid_argument("ark::mxfp4_hadamard_quant: hadamard_dim > 32 requires the Sylvester matrix");
      }
      if (use_xmx) {
        throw std::invalid_argument("ark::mxfp4_hadamard_quant: use_xmx is not supported for hadamard_dim > 32");
      }
    }
  }
  auto* q = (sycl::queue*)stream;
  auto* h_ptr = (const float*)hadamard;
  auto* codes_ptr = (uint8_t*)out_codes;
  auto* scale_ptr = (uint8_t*)out_scale;
  const auto dtype = (BTLA_DTYPE)in_dtype;
  const int64_t total_groups = num_rows * (k / ark::XpuMxfp4Hadamard::kGroupSize);

  if (use_xmx && !baseline) {
#if defined(ARK_SYCL_TLA)
    // XMX path: H is converted to the activation dtype (lossless) and the
    // transform runs on DPAS. x (sycl bf16/half) is layout-identical to
    // cute::bfloat16_t / cute::half_t, so the pointers are reinterpreted.
    if (dtype == BTLA_DTYPE::F16) {
      xmx_hadamard_quant_impl<cute::half_t>(q, x, h_ptr, codes_ptr, scale_ptr, total_groups);
    } else if (dtype == BTLA_DTYPE::BF16) {
      xmx_hadamard_quant_impl<cute::bfloat16_t>(q, x, h_ptr, codes_ptr, scale_ptr, total_groups);
    } else {
      throw std::invalid_argument("ark::mxfp4_hadamard_quant: only FP16 and BF16 activations are supported");
    }
#else
    (void)total_groups;
    throw std::runtime_error("ark::mxfp4_hadamard_quant: use_xmx requires an ARK_SYCL_TLA build");
#endif
    return;
  }

  if (dtype == BTLA_DTYPE::F16) {
    ark::XpuMxfp4Hadamard::mxfp4_hadamard_quant<sycl::half>(q, (const sycl::half*)x, h_ptr, codes_ptr, scale_ptr,
                                                            num_rows, k, use_fwht, use_quant_only, hadamard_dim,
                                                            use_stream_only);
  } else if (dtype == BTLA_DTYPE::BF16) {
    ark::XpuMxfp4Hadamard::mxfp4_hadamard_quant<sycl::ext::oneapi::bfloat16>(
        q, (const sycl::ext::oneapi::bfloat16*)x, h_ptr, codes_ptr, scale_ptr, num_rows, k, use_fwht,
        use_quant_only, hadamard_dim, use_stream_only);
  } else {
    throw std::invalid_argument("ark::mxfp4_hadamard_quant: only FP16 and BF16 activations are supported");
  }
}

#elif !defined(ARK_XPU)

enum class CpuSdpaRoute {
  Scalar = 0,
  MixedRaw = 1,
  HomogeneousFp16 = 2,
  HomogeneousBf16 = 3,
};

struct CpuSdpaRequest {
  torch_ptr Q;
  torch_ptr K;
  torch_ptr V;
  torch_ptr O;
  torch_ptr mask;
  int q_stride_s;
  int q_stride_d;
  int q_stride_h;
  int q_stride_b;
  int k_stride_s;
  int k_stride_d;
  int k_stride_h;
  int k_stride_b;
  int v_stride_d;
  int v_stride_s;
  int v_stride_h;
  int v_stride_b;
  int o_stride_s;
  int o_stride_d;
  int o_stride_h;
  int o_stride_b;
  BTLA_DTYPE q_dtype;
  BTLA_DTYPE k_dtype;
  BTLA_DTYPE o_dtype;
  int batch;
  int num_heads_q;
  int num_heads_kv;
  int seq_len_q;
  int seq_len_kv;
  int head_dim;
  float softmax_scale;
  bool is_causal;

  bool mixed_dtype() const {
    return q_dtype == BTLA_DTYPE::F32 && o_dtype == BTLA_DTYPE::F32 &&
           (k_dtype == BTLA_DTYPE::F16 || k_dtype == BTLA_DTYPE::BF16);
  }

  bool homogeneous_fp16_dtype() const {
    return q_dtype == BTLA_DTYPE::F16 && k_dtype == BTLA_DTYPE::F16 && o_dtype == BTLA_DTYPE::F16;
  }

  bool homogeneous_bf16_dtype() const {
    return q_dtype == BTLA_DTYPE::BF16 && k_dtype == BTLA_DTYPE::BF16 && o_dtype == BTLA_DTYPE::BF16;
  }
};

static ark::cpu::attn_fwd_args_t make_bestla_attn_args(const CpuSdpaRequest& req) {
  ark::cpu::attn_fwd_args_t args;
  args.Q = reinterpret_cast<void*>(req.Q);
  args.K = reinterpret_cast<void*>(req.K);
  args.V = reinterpret_cast<void*>(req.V);
  args.dst = reinterpret_cast<void*>(req.O);
  args.QK_scale = req.softmax_scale;
  args.attn_flags = ark::cpu::ATTN_FLAG_NONE;
  if (req.is_causal) args.attn_flags |= ark::cpu::ATTN_FLAG_IS_CAUSAL;
  args.batch_size = req.batch;
  args.head_num = req.num_heads_q;
  args.heads_kv = req.num_heads_kv;
  args.head_size = req.head_dim;
  args.sl_q = req.seq_len_q;
  args.sl_kv = req.seq_len_kv;
  args.Q_layout = ark::cpu::ATTN_FWD_LAYOUT_PLAIN;
  args.K_layout = ark::cpu::ATTN_FWD_LAYOUT_PLAIN;
  args.V_layout = ark::cpu::ATTN_FWD_LAYOUT_PLAIN;
  args.dst_layout = ark::cpu::ATTN_FWD_LAYOUT_PLAIN;
  args.step_q_bs = req.q_stride_b;
  args.step_q_head_num = req.q_stride_h;
  args.step_q_sl = req.q_stride_s;
  args.step_k_bs = req.k_stride_b;
  args.step_k_head_num = req.k_stride_h;
  args.step_k_sl = req.k_stride_s;
  args.step_k_head_size = req.k_stride_d;
  args.step_v_bs = req.v_stride_b;
  args.step_v_head_num = req.v_stride_h;
  args.step_v_sl = req.v_stride_s;
  args.step_v_head_size = req.v_stride_d;
  args.step_dst_bs = req.o_stride_b;
  args.step_dst_head_num = req.o_stride_h;
  args.step_dst_sl = req.o_stride_s;
  args.tmp = nullptr;
  args.threading = ark::CpuWrapper::get_threading();
  return args;
}

static CpuSdpaRoute select_cpu_sdpa_route(const CpuSdpaRequest& req) {
  if (req.mixed_dtype()) {
    return CpuSdpaRoute::MixedRaw;
  }
  if (req.homogeneous_fp16_dtype()) {
    return CpuSdpaRoute::HomogeneousFp16;
  }
  if (req.homogeneous_bf16_dtype()) {
    return CpuSdpaRoute::HomogeneousBf16;
  }
  return CpuSdpaRoute::Scalar;
}

static bool can_dispatch_mixed_raw(const CpuSdpaRequest& req) {
  if (!req.mixed_dtype() || req.mask) {
    return false;
  }
  return ark::CpuWrapper::get_threading() != nullptr;
}

static bool can_dispatch_homogeneous_fp16(const CpuSdpaRequest& req) {
#if !CompileFP16()
  (void)req;
  return false;
#else
  auto* cpu = bestla::device::CpuDevice::getInstance();
  const bool gqa_ok = req.num_heads_kv > 0 && req.num_heads_q > 0 && (req.num_heads_q % req.num_heads_kv) == 0;
  const bool causal_shape_ok = !req.is_causal || req.seq_len_q <= req.seq_len_kv;
  const bool v_plain_ok = req.v_stride_d == 1;
  return cpu->AVX512_FP16() && gqa_ok && causal_shape_ok && v_plain_ok && !req.mask &&
         ark::CpuWrapper::get_threading() != nullptr;
#endif
}

static void dispatch_homogeneous_fp16(const CpuSdpaRequest& req) {
  std::vector<uint16_t> transposed_k = transpose_plain_half_k_for_homogeneous_fp16(
      req.K, req.k_stride_s, req.k_stride_d, req.k_stride_h, req.k_stride_b, req.batch, req.num_heads_kv,
      req.seq_len_kv, req.head_dim);
  auto hargs = make_bestla_attn_args(req);
  hargs.K = transposed_k.data();
  hargs.step_k_bs = req.num_heads_kv * req.head_dim * req.seq_len_kv;
  hargs.step_k_head_num = req.head_dim * req.seq_len_kv;
  hargs.step_k_sl = 1;
  hargs.step_k_head_size = req.seq_len_kv;
  if (hargs.threading == nullptr) {
    throw std::runtime_error("ark::sdpa: CPU threading handle is unavailable for the homogeneous fp16 route");
  }
  ark::cpu::bestla_sdpa_forward_homogeneous(hargs, BTLA_DTYPE::F16);
}

static bool can_dispatch_homogeneous_bf16(const CpuSdpaRequest& req) {
 #if !CompileBF16()
  (void)req;
  return false;
 #else
  auto* cpu = bestla::device::CpuDevice::getInstance();
  const bool no_gqa = req.num_heads_q > 0 && req.num_heads_q == req.num_heads_kv;
  const bool causal_shape_ok = !req.is_causal || req.seq_len_q <= req.seq_len_kv;
  const bool k_plain_ok = req.k_stride_d == 1;
  const bool v_plain_ok = req.v_stride_d == 1;
  return cpu->AMX_BF16() && no_gqa && causal_shape_ok && k_plain_ok && v_plain_ok && !req.mask &&
         ark::CpuWrapper::get_threading() != nullptr;
 #endif
}

static void dispatch_homogeneous_bf16(const CpuSdpaRequest& req) {
  auto hargs = make_bestla_attn_args(req);
  if (hargs.threading == nullptr) {
    throw std::runtime_error("ark::sdpa: CPU threading handle is unavailable for the homogeneous bf16 route");
  }
  ark::cpu::bestla_sdpa_forward_homogeneous(hargs, BTLA_DTYPE::BF16);
}

static CpuSdpaRoute resolve_cpu_sdpa_route(const CpuSdpaRequest& req) {
  switch (select_cpu_sdpa_route(req)) {
    case CpuSdpaRoute::MixedRaw:
      return can_dispatch_mixed_raw(req) ? CpuSdpaRoute::MixedRaw : CpuSdpaRoute::Scalar;
    case CpuSdpaRoute::HomogeneousFp16:
      return can_dispatch_homogeneous_fp16(req) ? CpuSdpaRoute::HomogeneousFp16 : CpuSdpaRoute::Scalar;
    case CpuSdpaRoute::HomogeneousBf16:
      return can_dispatch_homogeneous_bf16(req) ? CpuSdpaRoute::HomogeneousBf16 : CpuSdpaRoute::Scalar;
    case CpuSdpaRoute::Scalar:
      return CpuSdpaRoute::Scalar;
  }
  return CpuSdpaRoute::Scalar;
}

static void dispatch_mixed_raw(const CpuSdpaRequest& req) {
  auto bargs = make_bestla_attn_args(req);
  ark::cpu::bestla_sdpa_forward(bargs, req.k_dtype);
}

static void dispatch_scalar(const CpuSdpaRequest& req) {
  if (req.mixed_dtype()) {
    ark::cpu::MhaReferenceArgs args;
    args.query = reinterpret_cast<const void*>(req.Q);
    args.key = reinterpret_cast<const void*>(req.K);
    args.value = reinterpret_cast<const void*>(req.V);
    args.output = reinterpret_cast<void*>(req.O);
    args.attn_mask = req.mask ? reinterpret_cast<const float*>(req.mask) : nullptr;
    args.q_strides = {req.q_stride_s, req.q_stride_d, req.q_stride_h, req.q_stride_b};
    args.k_strides = {req.k_stride_s, req.k_stride_d, req.k_stride_h, req.k_stride_b};
    args.v_strides = {req.v_stride_d, req.v_stride_s, req.v_stride_h, req.v_stride_b};
    args.o_strides = {req.o_stride_s, req.o_stride_d, req.o_stride_h, req.o_stride_b};
    args.q_dtype = req.q_dtype;
    args.kv_dtype = req.k_dtype;
    args.o_dtype = req.o_dtype;
    args.batch = req.batch;
    args.num_heads_q = req.num_heads_q;
    args.num_heads_kv = req.num_heads_kv;
    args.seq_len_q = req.seq_len_q;
    args.seq_len_kv = req.seq_len_kv;
    args.head_dim = req.head_dim;
    args.softmax_scale = req.softmax_scale;
    args.is_causal = req.is_causal;
    ark::cpu::mha_reference_forward(args);
    return;
  }
  if (req.k_dtype != req.q_dtype || req.o_dtype != req.q_dtype) {
    throw std::invalid_argument("ark::sdpa: k_dtype and o_dtype must match q_dtype for homogeneous scalar dispatch");
  }
  ark::cpu::MhaDenseArgs args;
  args.query = reinterpret_cast<const void*>(req.Q);
  args.key = reinterpret_cast<const void*>(req.K);
  args.value = reinterpret_cast<const void*>(req.V);
  args.output = reinterpret_cast<void*>(req.O);
  args.attn_mask = req.mask ? reinterpret_cast<const float*>(req.mask) : nullptr;
  args.q_strides = {req.q_stride_s, req.q_stride_d, req.q_stride_h, req.q_stride_b};
  args.k_strides = {req.k_stride_s, req.k_stride_d, req.k_stride_h, req.k_stride_b};
  args.v_strides = {req.v_stride_d, req.v_stride_s, req.v_stride_h, req.v_stride_b};
  args.o_strides = {req.o_stride_s, req.o_stride_d, req.o_stride_h, req.o_stride_b};
  args.dtype = req.q_dtype;
  args.batch = req.batch;
  args.num_heads_q = req.num_heads_q;
  args.num_heads_kv = req.num_heads_kv;
  args.seq_len_q = req.seq_len_q;
  args.seq_len_kv = req.seq_len_kv;
  args.head_dim = req.head_dim;
  args.softmax_scale = req.softmax_scale;
  args.is_causal = req.is_causal;
  ark::cpu::sdpa_forward(args);
}

// Route selection is intentionally organized in two stages:
//   1. select_cpu_sdpa_route(req) picks the candidate backend from the standard
//      SDPA contract only (dtype tuple first, then the homogeneous families).
//   2. resolve_cpu_sdpa_route(req) folds in actual dispatchability for that
//      candidate (masking mode, decode/prefill shape, GQA constraints, ISA,
//      stride/layout requirements, and env-gated mixed route availability).
// Execution must always switch on the final resolved route, never a raw
// candidate, so debug resolution and actual dispatch stay identical.
static void sdpa(torch_ptr stream, torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                 int q_stride_s, int q_stride_d, int q_stride_h, int q_stride_b, int k_stride_s, int k_stride_d,
                 int k_stride_h, int k_stride_b, int v_stride_d, int v_stride_s, int v_stride_h, int v_stride_b,
                 int o_stride_s, int o_stride_d, int o_stride_h, int o_stride_b, int q_dtype, int k_dtype, int o_dtype,
                 int batch, int num_heads_q, int num_heads_kv, int seq_len_q, int seq_len_kv, int head_dim,
                 float softmax_scale, bool is_causal) {
  (void)stream;
  if (mask && is_causal) {
    throw std::invalid_argument("ark::sdpa: mask and is_causal cannot both be set");
  }
  const CpuSdpaRequest req{
      Q,
      K,
      V,
      O,
      mask,
      q_stride_s,
      q_stride_d,
      q_stride_h,
      q_stride_b,
      k_stride_s,
      k_stride_d,
      k_stride_h,
      k_stride_b,
      v_stride_d,
      v_stride_s,
      v_stride_h,
      v_stride_b,
      o_stride_s,
      o_stride_d,
      o_stride_h,
      o_stride_b,
      static_cast<BTLA_DTYPE>(q_dtype),
      static_cast<BTLA_DTYPE>(k_dtype),
      static_cast<BTLA_DTYPE>(o_dtype),
      batch,
      num_heads_q,
      num_heads_kv,
      seq_len_q,
      seq_len_kv,
      head_dim,
      softmax_scale,
      is_causal,
  };

  switch (resolve_cpu_sdpa_route(req)) {
   case CpuSdpaRoute::MixedRaw:
     dispatch_mixed_raw(req);
     return;
   case CpuSdpaRoute::HomogeneousFp16:
     dispatch_homogeneous_fp16(req);
     return;
   case CpuSdpaRoute::HomogeneousBf16:
     dispatch_homogeneous_bf16(req);
     return;
   case CpuSdpaRoute::Scalar:
     dispatch_scalar(req);
     return;
  }
}

static int ark_cpu_debug_resolve_sdpa_route(torch_ptr Q, torch_ptr K, torch_ptr V, torch_ptr O, torch_ptr mask,
                                            int q_stride_s, int q_stride_d, int q_stride_h, int q_stride_b,
                                            int k_stride_s, int k_stride_d, int k_stride_h, int k_stride_b,
                                            int v_stride_d, int v_stride_s, int v_stride_h, int v_stride_b,
                                            int o_stride_s, int o_stride_d, int o_stride_h, int o_stride_b, int q_dtype,
                                            int k_dtype, int o_dtype, int batch, int num_heads_q, int num_heads_kv,
                                            int seq_len_q, int seq_len_kv, int head_dim, float softmax_scale,
                                            bool is_causal) {
  const CpuSdpaRequest req{
      Q,
      K,
      V,
      O,
      mask,
      q_stride_s,
      q_stride_d,
      q_stride_h,
      q_stride_b,
      k_stride_s,
      k_stride_d,
      k_stride_h,
      k_stride_b,
      v_stride_d,
      v_stride_s,
      v_stride_h,
      v_stride_b,
      o_stride_s,
      o_stride_d,
      o_stride_h,
      o_stride_b,
      static_cast<BTLA_DTYPE>(q_dtype),
      static_cast<BTLA_DTYPE>(k_dtype),
      static_cast<BTLA_DTYPE>(o_dtype),
      batch,
      num_heads_q,
      num_heads_kv,
      seq_len_q,
      seq_len_kv,
      head_dim,
      softmax_scale,
      is_causal,
  };
  return static_cast<int>(resolve_cpu_sdpa_route(req));
}

static void ark_cpu_kv_update(torch_ptr KCache, torch_ptr VCache, torch_ptr K, torch_ptr V, int k_stride_s,
                              int k_stride_d, int k_stride_h, int k_stride_b, int v_stride_d, int v_stride_s,
                              int v_stride_h, int v_stride_b, int dtype, int batch, int num_heads_kv, int append_len,
                              int head_dim, int capacity, int start_pos) {
  ark::cpu::kv_cache_update((void*)KCache, (void*)VCache, (const void*)K, (const void*)V,
                            {k_stride_s, k_stride_d, k_stride_h, k_stride_b},
                            {v_stride_d, v_stride_s, v_stride_h, v_stride_b}, (BTLA_DTYPE)dtype, batch, num_heads_kv,
                            append_len, head_dim, capacity, start_pos);
}

// ---------------------------------------------------------------------------
// NS-parity persistent packed KV cache Python helpers (Tier 1 / internal).
//
// These four functions expose the packed-cache path for Python consumers:
//   ark_cpu_packed_kv_elems  — query the element counts for a given cache shape
//   ark_cpu_update_packed_k  — append raw K into the persistent packed K cache
//   ark_cpu_update_packed_v  — append raw V into the persistent packed V cache
//   ark_cpu_bestla_sdpa_packed — forward attention over a packed K/V cache
//
// kv_dtype must be F16 (15) or BF16 (14) — matching BTLA_DTYPE values.
// ---------------------------------------------------------------------------

static ark::cpu::ReorderKVShape ark_cpu_packed_kv_descriptor(int batch, int num_heads_kv, int capacity, int head_dim,
                                                              int kv_dtype_int) {
  return ark::cpu::packed_kv_cache_info(batch, num_heads_kv, capacity, head_dim, static_cast<BTLA_DTYPE>(kv_dtype_int));
}

static py::dict ark_cpu_packed_kv_info_desc(const ark::cpu::ReorderKVShape& shape) {
  py::dict out;
  out["dtype"] = static_cast<int>(shape.dtype);
  out["layout"] = static_cast<int>(shape.layout);
  out["k_layout"] = static_cast<int>(shape.k_layout);
  out["v_layout"] = static_cast<int>(shape.v_layout);
  out["ntile"] = shape.ntile;
  out["rowpack"] = shape.rowpack;
  out["batch_size"] = shape.batch_size;
  out["heads_kv"] = shape.heads_kv;
  out["head_dim"] = shape.head_dim;
  out["logical_capacity"] = shape.logical_capacity;
  out["num_heads"] = shape.num_heads;
  out["k_seq_pad"] = shape.k_seq_pad;
  out["k_head_size_pad"] = shape.k_head_size_pad;
  out["v_seq_pad"] = shape.v_seq_pad;
  out["v_head_size_pad"] = shape.v_head_size_pad;
  out["elem_bytes"] = static_cast<int64_t>(shape.elem_bytes);
  out["k_head_elems"] = static_cast<int64_t>(shape.k_head_elems);
  out["v_head_elems"] = static_cast<int64_t>(shape.v_head_elems);
  out["k_total_elems"] = static_cast<int64_t>(shape.k_total_elems);
  out["v_total_elems"] = static_cast<int64_t>(shape.v_total_elems);
  out["k_bytes"] = static_cast<int64_t>(shape.k_bytes);
  out["v_bytes"] = static_cast<int64_t>(shape.v_bytes);
  out["step_k_bs"] = shape.step_k_bs;
  out["step_k_head_num"] = shape.step_k_head_num;
  out["step_k_sl"] = shape.step_k_sl;
  out["step_k_head_size"] = shape.step_k_head_size;
  out["step_v_bs"] = shape.step_v_bs;
  out["step_v_head_num"] = shape.step_v_head_num;
  out["step_v_sl"] = shape.step_v_sl;
  out["step_v_head_size"] = shape.step_v_head_size;
  return out;
}

// Returns (k_elems, v_elems): element counts for 1D allocation of the packed cache.
static std::pair<int64_t, int64_t> ark_cpu_packed_kv_elems_desc(const ark::cpu::ReorderKVShape& shape) {
  // Each packed head occupies k_head_elems / v_head_elems elements; total over all
  // batch×head slots gives the required 1D buffer size (in kv_dtype elements).
  return {static_cast<int64_t>(shape.k_total_elems), static_cast<int64_t>(shape.v_total_elems)};
}

static std::pair<int64_t, int64_t> ark_cpu_packed_kv_elems(int batch, int num_heads_kv, int capacity, int head_dim,
                                                            int kv_dtype_int) {
  return ark_cpu_packed_kv_elems_desc(
      ark_cpu_packed_kv_descriptor(batch, num_heads_kv, capacity, head_dim, kv_dtype_int));
}

static py::dict ark_cpu_packed_kv_info(int batch, int num_heads_kv, int capacity, int head_dim, int kv_dtype_int) {
  return ark_cpu_packed_kv_info_desc(
      ark_cpu_packed_kv_descriptor(batch, num_heads_kv, capacity, head_dim, kv_dtype_int));
}

// Append raw K tokens at [start_pos, start_pos+append_len) into the packed K cache.
static void ark_cpu_update_packed_k_desc(torch_ptr cache_k, torch_ptr key, int k_stride_s, int k_stride_d, int k_stride_h,
                                         int k_stride_b, const ark::cpu::ReorderKVShape& shape, int append_len,
                                         int start_pos, bool no_zeroing) {
  ark::cpu::update_packed_k_cache((void*)cache_k, (const void*)key, shape,
                                  {k_stride_s, k_stride_d, k_stride_h, k_stride_b}, append_len, start_pos, no_zeroing);
}

static void ark_cpu_update_packed_k(torch_ptr cache_k, torch_ptr key, int k_stride_s, int k_stride_d, int k_stride_h,
                                    int k_stride_b, int kv_dtype_int, int batch, int num_heads_kv, int append_len,
                                    int head_dim, int capacity, int start_pos, bool no_zeroing) {
  ark_cpu_update_packed_k_desc(cache_k, key, k_stride_s, k_stride_d, k_stride_h, k_stride_b,
                               ark_cpu_packed_kv_descriptor(batch, num_heads_kv, capacity, head_dim, kv_dtype_int),
                               append_len, start_pos, no_zeroing);
}

// Append raw V tokens at [start_pos, start_pos+append_len) into the packed V cache.
static void ark_cpu_update_packed_v_desc(torch_ptr cache_v, torch_ptr value, int v_stride_d, int v_stride_s, int v_stride_h,
                                         int v_stride_b, const ark::cpu::ReorderKVShape& shape, int append_len,
                                         int start_pos, bool no_zeroing) {
  ark::cpu::update_packed_v_cache((void*)cache_v, (const void*)value, shape,
                                  {v_stride_d, v_stride_s, v_stride_h, v_stride_b}, append_len, start_pos, no_zeroing);
}

static void ark_cpu_update_packed_v(torch_ptr cache_v, torch_ptr value, int v_stride_d, int v_stride_s, int v_stride_h,
                                    int v_stride_b, int kv_dtype_int, int batch, int num_heads_kv, int append_len,
                                    int head_dim, int capacity, int start_pos, bool no_zeroing) {
  ark_cpu_update_packed_v_desc(cache_v, value, v_stride_d, v_stride_s, v_stride_h, v_stride_b,
                               ark_cpu_packed_kv_descriptor(batch, num_heads_kv, capacity, head_dim, kv_dtype_int),
                               append_len, start_pos, no_zeroing);
}

static void ark_cpu_copy_packed_k_desc(torch_ptr dst_cache_k, torch_ptr src_cache_k, const ark::cpu::ReorderKVShape& shape,
                                       int seq_off, int seq_size, bool no_zeroing) {
  ark::cpu::copy_packed_k_cache((void*)dst_cache_k, (const void*)src_cache_k, shape, seq_off, seq_size, no_zeroing);
}

static void ark_cpu_copy_packed_k(torch_ptr dst_cache_k, torch_ptr src_cache_k, int kv_dtype_int, int batch,
                                  int num_heads_kv, int capacity, int head_dim, int seq_off, int seq_size,
                                  bool no_zeroing) {
  ark_cpu_copy_packed_k_desc(dst_cache_k, src_cache_k,
                             ark_cpu_packed_kv_descriptor(batch, num_heads_kv, capacity, head_dim, kv_dtype_int), seq_off,
                             seq_size, no_zeroing);
}

static void ark_cpu_copy_packed_v_desc(torch_ptr dst_cache_v, torch_ptr src_cache_v, const ark::cpu::ReorderKVShape& shape,
                                       int seq_off, int seq_size, bool no_zeroing) {
  ark::cpu::copy_packed_v_cache((void*)dst_cache_v, (const void*)src_cache_v, shape, seq_off, seq_size, no_zeroing);
}

static void ark_cpu_copy_packed_v(torch_ptr dst_cache_v, torch_ptr src_cache_v, int kv_dtype_int, int batch,
                                  int num_heads_kv, int capacity, int head_dim, int seq_off, int seq_size,
                                  bool no_zeroing) {
  ark_cpu_copy_packed_v_desc(dst_cache_v, src_cache_v,
                             ark_cpu_packed_kv_descriptor(batch, num_heads_kv, capacity, head_dim, kv_dtype_int), seq_off,
                             seq_size, no_zeroing);
}

static void ark_cpu_shift_packed_k_desc(torch_ptr cache_k, torch_ptr cossin, const ark::cpu::ReorderKVShape& shape,
                                        int seq_keep) {
  ark::cpu::shift_packed_k_cache_rope((void*)cache_k, (const bestla::utils::fp16*)cossin, shape, seq_keep);
}

static void ark_cpu_shift_packed_k(torch_ptr cache_k, torch_ptr cossin, int kv_dtype_int, int batch, int num_heads_kv,
                                   int capacity, int head_dim, int seq_keep) {
  ark_cpu_shift_packed_k_desc(cache_k, cossin,
                              ark_cpu_packed_kv_descriptor(batch, num_heads_kv, capacity, head_dim, kv_dtype_int), seq_keep);
}

// Forward attention over a pre-packed K/V cache.
// q_dtype must be F32 (10); kv_dtype must be F16 (15) or BF16 (14).
// sl_kv is the current valid sequence length (must be <= capacity).
static void ark_cpu_bestla_sdpa_packed_desc(torch_ptr Q, torch_ptr K_packed, torch_ptr V_packed, torch_ptr O,
                                            int q_stride_s, int q_stride_d, int q_stride_h, int q_stride_b,
                                            int o_stride_s, int o_stride_d, int o_stride_h, int o_stride_b, int q_dtype,
                                            const ark::cpu::ReorderKVShape& shape, int num_heads_q, int seq_len_q,
                                            int seq_len_kv, float softmax_scale, bool is_causal) {
  if (static_cast<BTLA_DTYPE>(q_dtype) != BTLA_DTYPE::F32) {
    throw std::invalid_argument("ark_cpu_bestla_sdpa_packed: q_dtype must be F32 (10)");
  }
  ark::cpu::attn_fwd_args_t bargs;
  bargs.Q = (void*)Q;
  bargs.K = (void*)K_packed;
  bargs.V = (void*)V_packed;
  bargs.dst = (void*)O;
  bargs.QK_scale = softmax_scale;
  bargs.attn_flags = ark::cpu::ATTN_FLAG_NONE;
  if (is_causal) bargs.attn_flags |= ark::cpu::ATTN_FLAG_IS_CAUSAL;
  bargs.batch_size = shape.batch_size;
  bargs.head_num = num_heads_q;
  bargs.heads_kv = shape.heads_kv;
  bargs.head_size = shape.head_dim;
  bargs.sl_q = seq_len_q;
  bargs.sl_kv = seq_len_kv;
  bargs.Q_layout = ark::cpu::ATTN_FWD_LAYOUT_PLAIN;
  bargs.dst_layout = ark::cpu::ATTN_FWD_LAYOUT_PLAIN;
  // Packed forward consumes an already-reordered persistent cache, so K/V must
  // be tagged with the packed layout derived from `shape`.
  bargs.K_layout = shape.k_layout;
  bargs.V_layout = shape.v_layout;
  bargs.step_q_bs = q_stride_b;
  bargs.step_q_head_num = q_stride_h;
  bargs.step_q_sl = q_stride_s;
  bargs.step_dst_bs = o_stride_b;
  bargs.step_dst_head_num = o_stride_h;
  bargs.step_dst_sl = o_stride_s;
  // K/V strides are taken from shape inside bestla_sdpa_forward_packed.
  bargs.step_k_bs = 0;
  bargs.step_k_head_num = 0;
  bargs.step_k_sl = 0;
  bargs.step_k_head_size = 0;
  bargs.step_v_bs = 0;
  bargs.step_v_head_num = 0;
  bargs.step_v_sl = 0;
  bargs.step_v_head_size = 0;
  bargs.tmp = nullptr;
  bargs.threading = ark::CpuWrapper::get_threading();
  ark::cpu::bestla_sdpa_forward_packed(bargs, shape);
}

static void ark_cpu_bestla_sdpa_packed(torch_ptr Q, torch_ptr K_packed, torch_ptr V_packed, torch_ptr O,
                                       int q_stride_s, int q_stride_d, int q_stride_h, int q_stride_b,
                                       int o_stride_s, int o_stride_d, int o_stride_h, int o_stride_b, int q_dtype,
                                       int kv_dtype_int, int batch, int num_heads_q, int num_heads_kv, int seq_len_q,
                                       int seq_len_kv, int capacity, int head_dim, float softmax_scale, bool is_causal) {
  ark_cpu_bestla_sdpa_packed_desc(
      Q, K_packed, V_packed, O, q_stride_s, q_stride_d, q_stride_h, q_stride_b, o_stride_s, o_stride_d, o_stride_h,
      o_stride_b, q_dtype, ark_cpu_packed_kv_descriptor(batch, num_heads_kv, capacity, head_dim, kv_dtype_int),
      num_heads_q, seq_len_q, seq_len_kv, softmax_scale, is_causal);
}

#endif  // ARK_XPU && ARK_SYCL_TLA

}  // namespace ark

PYBIND11_MODULE(PY_NAME, m) {
  m.def("matmul", &ark::matmul);
  m.def("woqgemm_s8", &ark::woqgemm_s8);
  m.def("woqgemm", &ark::woqgemm, pybind11::arg("stream"), pybind11::arg("m"), pybind11::arg("n"),
        pybind11::arg("k"), pybind11::arg("a"), pybind11::arg("ac_dtype"), pybind11::arg("packed_b"),
        pybind11::arg("out"), pybind11::arg("bias"), pybind11::arg("blocksize"), pybind11::arg("compute_type"),
        pybind11::arg("weight_type"), pybind11::arg("scale_type"), pybind11::arg("asym"),
        pybind11::arg("blob_numel"), pybind11::arg("graph_workspace_factory") = pybind11::none());
  m.def("packed_weight_size", &ark::packed_weight_size);
  m.def("repack_quantized_weight", &ark::repack_quantized_weight);
  m.def("unpack_weight", &ark::unpack_weight);
  // NUMA-TP int4 kblock WOQ (CPU-only). tp_woq_supported() == 0 => callers
  // fall back to the single-node woqgemm path unchanged.
  m.def("tp_woq_supported", &ark::tp_woq_supported);
  m.def("tp_woq_num_nodes", &ark::tp_woq_num_nodes);
  m.def("tp_woq_prepare", &ark::tp_woq_prepare);
  m.def("tp_woq_run", &ark::tp_woq_run);
  m.def("tp_woq_free", &ark::tp_woq_free);
  m.def("tp_woq_solo", &ark::tp_woq_solo);
  m.def("tp_woq_dump_shard", &ark::tp_woq_dump_shard);
#if defined(ARK_XPU)
  pybind11::register_local_exception_translator([](std::exception_ptr error) {
    if (!error) return;
    try {
      std::rethrow_exception(error);
    } catch (const ark::XpuScratchOutOfMemory& exception) {
      auto* torch_module = PyDict_GetItemString(PyImport_GetModuleDict(), "torch");
      auto* oom = torch_module && PyModule_Check(torch_module)
                      ? PyDict_GetItemString(PyModule_GetDict(torch_module), "OutOfMemoryError")
                      : nullptr;
      PyErr_SetString(oom && PyExceptionClass_Check(oom) ? oom : PyExc_MemoryError, exception.what());
    }
  });
  m.def("_debug_xpu_device_context_key", &ark::debug_xpu_device_context_key);
  m.def("_debug_xpu_device_queue_key", &ark::debug_xpu_device_queue_key);
  m.def("_debug_xpu_pool_scratch_ptr", &ark::debug_xpu_pool_scratch_ptr);
#if ARK_DNNL
  m.def("_debug_xpu_dnnl_engine_ptr", &ark::debug_xpu_dnnl_engine_ptr);
  m.def("_debug_xpu_dnnl_scratch_ptr", &ark::debug_xpu_dnnl_scratch_ptr);
#endif
#endif
#if (defined(ARK_XPU) && defined(ARK_SYCL_TLA)) || !defined(ARK_XPU)
  m.def("sdpa", &ark::sdpa);
#endif
#if defined(ARK_XPU) && defined(ARK_SYCL_TLA)
  m.def("sdpa_varlen", &ark::sdpa_varlen, pybind11::arg("stream"), pybind11::arg("Q"), pybind11::arg("K"),
        pybind11::arg("V"), pybind11::arg("O"), pybind11::arg("mask"),
        pybind11::arg("q_dtype"), pybind11::arg("k_dtype"), pybind11::arg("o_dtype"),
        pybind11::arg("batch"), pybind11::arg("num_heads_q"), pybind11::arg("num_heads_kv"),
        pybind11::arg("total_seqlen_q"), pybind11::arg("total_seqlen_kv"),
        pybind11::arg("max_seqlen_q"), pybind11::arg("max_seqlen_kv"),
        pybind11::arg("head_dim"), pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
        pybind11::arg("cu_seqlens_q"), pybind11::arg("cu_seqlens_k"),
        pybind11::arg("tensor_layout"), pybind11::arg("lse") = 0);
  // Varlen SAGEV1: flat 3-D Q/K/V + cu_seqlens (use_int8_pv=0) or pvi8 (use_int8_pv=1).
  m.def("sagev1_varlen", &ark::sagev1_varlen, pybind11::arg("stream"), pybind11::arg("Q"), pybind11::arg("K"),
        pybind11::arg("V"), pybind11::arg("O"), pybind11::arg("mask"),
        pybind11::arg("scale_block_size"),
        pybind11::arg("q_dtype"), pybind11::arg("k_dtype"), pybind11::arg("v_dtype"), pybind11::arg("o_dtype"),
        pybind11::arg("batch"), pybind11::arg("num_heads_q"), pybind11::arg("num_heads_kv"),
        pybind11::arg("total_seqlen_q"), pybind11::arg("total_seqlen_kv"),
        pybind11::arg("max_seqlen_q"), pybind11::arg("max_seqlen_kv"),
        pybind11::arg("head_dim"), pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
        pybind11::arg("cu_seqlens_q"), pybind11::arg("cu_seqlens_k"),
        pybind11::arg("use_int8_pv"), pybind11::arg("use_mean_bias"), pybind11::arg("lse") = 0);
  m.def("sagev1", &ark::sagev1, pybind11::arg("stream"), pybind11::arg("Q"), pybind11::arg("K"),
        pybind11::arg("V"), pybind11::arg("O"), pybind11::arg("mask"),
        pybind11::arg("scale_block_size"),
        pybind11::arg("q_dtype"), pybind11::arg("k_dtype"), pybind11::arg("v_dtype"), pybind11::arg("o_dtype"),
        pybind11::arg("batch"), pybind11::arg("num_heads_q"), pybind11::arg("num_heads_kv"),
        pybind11::arg("seq_len_q"), pybind11::arg("seq_len_kv"),
        pybind11::arg("head_dim"), pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
        pybind11::arg("tensor_layout"), pybind11::arg("use_mean_bias"), pybind11::arg("lse") = 0,
        pybind11::arg("q_stride_s") = -1, pybind11::arg("q_stride_d") = -1, pybind11::arg("q_stride_h") = -1,
        pybind11::arg("q_stride_b") = -1, pybind11::arg("k_stride_s") = -1, pybind11::arg("k_stride_d") = -1,
        pybind11::arg("k_stride_h") = -1, pybind11::arg("k_stride_b") = -1, pybind11::arg("v_stride_d") = -1,
        pybind11::arg("v_stride_s") = -1, pybind11::arg("v_stride_h") = -1, pybind11::arg("v_stride_b") = -1);
  // High-level SAGEV1 PVi8 API: input Q/K/V are FP16 and quantized internally.
  m.def("sagev1_pvi8", &ark::sagev1_pvi8, pybind11::arg("stream"), pybind11::arg("Q"), pybind11::arg("K"),
        pybind11::arg("V"), pybind11::arg("O"), pybind11::arg("mask"),
        pybind11::arg("scale_block_size"),
        pybind11::arg("q_dtype"), pybind11::arg("k_dtype"), pybind11::arg("v_dtype"), pybind11::arg("o_dtype"),
        pybind11::arg("batch"), pybind11::arg("num_heads_q"), pybind11::arg("num_heads_kv"),
        pybind11::arg("seq_len_q"), pybind11::arg("seq_len_kv"),
        pybind11::arg("head_dim"), pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
        pybind11::arg("tensor_layout"), pybind11::arg("use_mean_bias"), pybind11::arg("lse") = 0,
        pybind11::arg("q_stride_s") = -1, pybind11::arg("q_stride_d") = -1, pybind11::arg("q_stride_h") = -1,
        pybind11::arg("q_stride_b") = -1, pybind11::arg("k_stride_s") = -1, pybind11::arg("k_stride_d") = -1,
        pybind11::arg("k_stride_h") = -1, pybind11::arg("k_stride_b") = -1, pybind11::arg("v_stride_d") = -1,
        pybind11::arg("v_stride_s") = -1, pybind11::arg("v_stride_h") = -1, pybind11::arg("v_stride_b") = -1);
  m.def("sage", &ark::sage, pybind11::arg("stream"), pybind11::arg("Q"), pybind11::arg("K"),
        pybind11::arg("V"), pybind11::arg("O"), pybind11::arg("mask"),
        pybind11::arg("scale_block_size"),
        pybind11::arg("qscale"), pybind11::arg("kscale"),
        pybind11::arg("q_dtype"), pybind11::arg("k_dtype"), pybind11::arg("o_dtype"),
        pybind11::arg("batch"), pybind11::arg("num_heads_q"), pybind11::arg("num_heads_kv"),
        pybind11::arg("seq_len_q"), pybind11::arg("seq_len_kv"),
        pybind11::arg("head_dim"), pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
        pybind11::arg("tensor_layout"), pybind11::arg("lse") = 0);
  m.def("sage_sparse", &ark::sage_sparse);
  m.def("block_sparse_sdpa", &ark::block_sparse_sdpa, pybind11::arg("stream"), pybind11::arg("Q"),
        pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("O"), pybind11::arg("mask"),
        pybind11::arg("lut"), pybind11::arg("valid_block_num"), pybind11::arg("num_q_blocks"),
        pybind11::arg("num_k_blocks"), pybind11::arg("q_tile_override"), pybind11::arg("q_stride_s"),
        pybind11::arg("q_stride_d"), pybind11::arg("q_stride_h"), pybind11::arg("q_stride_b"),
        pybind11::arg("k_stride_s"), pybind11::arg("k_stride_d"), pybind11::arg("k_stride_h"),
        pybind11::arg("k_stride_b"), pybind11::arg("v_stride_d"), pybind11::arg("v_stride_s"),
        pybind11::arg("v_stride_h"), pybind11::arg("v_stride_b"), pybind11::arg("o_stride_s"),
        pybind11::arg("o_stride_d"), pybind11::arg("o_stride_h"), pybind11::arg("o_stride_b"),
        pybind11::arg("q_dtype"), pybind11::arg("batch"), pybind11::arg("num_heads_q"),
        pybind11::arg("num_heads_kv"), pybind11::arg("seq_len_q"), pybind11::arg("seq_len_kv"),
        pybind11::arg("head_dim"), pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
        pybind11::arg("execution_schedule") = 0, pybind11::arg("execution_schedule_rounds") = 0,
        pybind11::arg("execution_schedule_max_rounds") = 0, pybind11::arg("k_block_valid") = 0);
  // Capability flags so Python can tell what this compiled extension supports
  // without relying on private helpers or docstring parsing.
  m.attr("ARK_BLOCK_SPARSE_K_BLOCK_VALID") = pybind11::bool_(true);
  m.attr("ARK_BLOCK_SPARSE_Q256_MULTIROW") = pybind11::bool_(true);
  m.def("build_sparse_execution_schedule", &ark::build_sparse_execution_schedule,
        "Build a round-based multirow execution schedule.\n\n"
        "execution_schedule must be [batch, heads, q_groups, rows_per_group, max_rounds]. "
        "A negative entry in execution_schedule_rounds means the routing row needed more than "
        "max_rounds rounds; callers must treat that as a build failure.", pybind11::arg("stream"),
        pybind11::arg("lut"), pybind11::arg("valid_block_num"), pybind11::arg("execution_schedule"),
        pybind11::arg("execution_schedule_rounds"), pybind11::arg("batch"), pybind11::arg("num_heads"),
        pybind11::arg("num_q_blocks"), pybind11::arg("num_k_blocks"), pybind11::arg("rows_per_group"),
        pybind11::arg("max_rounds"));
  // Low-level SAGE PVi8 API: input Q/K/V are pre-quantized int8 with qscale/kscale/vscale.
  m.def("sage_pvi8", &ark::sage_pvi8, pybind11::arg("stream"), pybind11::arg("Q"), pybind11::arg("K"),
        pybind11::arg("V"), pybind11::arg("O"), pybind11::arg("mask"),
        pybind11::arg("scale_block_size"),
        pybind11::arg("qscale"), pybind11::arg("kscale"), pybind11::arg("vscale"),
        pybind11::arg("q_dtype"), pybind11::arg("k_dtype"), pybind11::arg("o_dtype"),
        pybind11::arg("batch"), pybind11::arg("num_heads_q"), pybind11::arg("num_heads_kv"),
        pybind11::arg("seq_len_q"), pybind11::arg("seq_len_kv"),
        pybind11::arg("head_dim"), pybind11::arg("softmax_scale"), pybind11::arg("is_causal"),
        pybind11::arg("tensor_layout"), pybind11::arg("lse") = 0);
  m.def("sage_dynamic_quant", &ark::sage_dynamic_quant);
  m.def("sage_compute_seq_mean_bias_layout", &ark::sage_compute_seq_mean_bias_layout);
  m.def("sage_dynamic_quant_layout", &ark::sage_dynamic_quant_layout);
  m.def("sage_dynamic_quant_v_layout", &ark::sage_dynamic_quant_v_layout);
  m.def("mxfp4_hadamard_quant", &ark::mxfp4_hadamard_quant, pybind11::arg("stream"), pybind11::arg("x"),
        pybind11::arg("hadamard"), pybind11::arg("out_codes"), pybind11::arg("out_scale"),
        pybind11::arg("num_rows"), pybind11::arg("k"), pybind11::arg("in_dtype"), pybind11::arg("use_fwht") = true,
        pybind11::arg("use_xmx") = false, pybind11::arg("use_quant_only") = false,
        pybind11::arg("hadamard_dim") = 32, pybind11::arg("use_stream_only") = false);
  m.def("moe_gemm", &ark::moe_gemm_wrapper);
  m.def("moe_gemm_decode", &ark::moe_gemm_decode_wrapper);
  m.def("moe_decode_release_scratch", &ark::moe_decode_release_scratch);
  m.def("moe_gemm_prefill", &ark::moe_gemm_prefill_wrapper);
  m.def("moe_gemm_prefill_fp8_dpas", &ark::moe_gemm_prefill_fp8_dpas_wrapper);
  m.def("moe_gemm_prefill_int_dpas", &ark::moe_gemm_prefill_int_dpas_wrapper);
  m.def("moe_w4a8_prepack", &ark::moe_w4a8_prepack_wrapper);
  m.def("moe_gemm_w4a8", &ark::moe_gemm_w4a8_wrapper);
  m.def("moe_w4a8_quant_act", &ark::moe_w4a8_quant_act_wrapper);
  m.def("moe_w4a8_rescale_block_size", &ark::moe_w4a8_rescale_block_size);
  m.def("matmul_sycl_tla", &ark::matmul_sycl_tla);
#endif  // ARK_SYCL_TLA
#if !defined(ARK_XPU)
  pybind11::class_<ark::cpu::ReorderKVShape>(m, "ArkCpuPackedKVDescriptor")
      .def(pybind11::init<>())
      .def_readonly("dtype", &ark::cpu::ReorderKVShape::dtype)
      .def_readonly("layout", &ark::cpu::ReorderKVShape::layout)
      .def_readonly("k_layout", &ark::cpu::ReorderKVShape::k_layout)
      .def_readonly("v_layout", &ark::cpu::ReorderKVShape::v_layout)
      .def_readonly("ntile", &ark::cpu::ReorderKVShape::ntile)
      .def_readonly("rowpack", &ark::cpu::ReorderKVShape::rowpack)
      .def_readonly("batch_size", &ark::cpu::ReorderKVShape::batch_size)
      .def_readonly("heads_kv", &ark::cpu::ReorderKVShape::heads_kv)
      .def_readonly("head_dim", &ark::cpu::ReorderKVShape::head_dim)
      .def_readonly("logical_capacity", &ark::cpu::ReorderKVShape::logical_capacity)
      .def_readonly("num_heads", &ark::cpu::ReorderKVShape::num_heads)
      .def_readonly("k_seq_pad", &ark::cpu::ReorderKVShape::k_seq_pad)
      .def_readonly("k_head_size_pad", &ark::cpu::ReorderKVShape::k_head_size_pad)
      .def_readonly("v_seq_pad", &ark::cpu::ReorderKVShape::v_seq_pad)
      .def_readonly("v_head_size_pad", &ark::cpu::ReorderKVShape::v_head_size_pad)
      .def_readonly("elem_bytes", &ark::cpu::ReorderKVShape::elem_bytes)
      .def_readonly("k_head_elems", &ark::cpu::ReorderKVShape::k_head_elems)
      .def_readonly("v_head_elems", &ark::cpu::ReorderKVShape::v_head_elems)
      .def_readonly("k_total_elems", &ark::cpu::ReorderKVShape::k_total_elems)
      .def_readonly("v_total_elems", &ark::cpu::ReorderKVShape::v_total_elems)
      .def_readonly("k_bytes", &ark::cpu::ReorderKVShape::k_bytes)
      .def_readonly("v_bytes", &ark::cpu::ReorderKVShape::v_bytes)
      .def_readonly("step_k_bs", &ark::cpu::ReorderKVShape::step_k_bs)
      .def_readonly("step_k_head_num", &ark::cpu::ReorderKVShape::step_k_head_num)
      .def_readonly("step_k_sl", &ark::cpu::ReorderKVShape::step_k_sl)
      .def_readonly("step_k_head_size", &ark::cpu::ReorderKVShape::step_k_head_size)
      .def_readonly("step_v_bs", &ark::cpu::ReorderKVShape::step_v_bs)
      .def_readonly("step_v_head_num", &ark::cpu::ReorderKVShape::step_v_head_num)
      .def_readonly("step_v_sl", &ark::cpu::ReorderKVShape::step_v_sl)
      .def_readonly("step_v_head_size", &ark::cpu::ReorderKVShape::step_v_head_size);
  m.attr("ARK_CPU_SDPA_ROUTE_SCALAR") = pybind11::int_(static_cast<int>(ark::CpuSdpaRoute::Scalar));
  m.attr("ARK_CPU_SDPA_ROUTE_MIXED_RAW") = pybind11::int_(static_cast<int>(ark::CpuSdpaRoute::MixedRaw));
  m.attr("ARK_CPU_SDPA_ROUTE_HOMOGENEOUS_FP16") = pybind11::int_(static_cast<int>(ark::CpuSdpaRoute::HomogeneousFp16));
  m.attr("ARK_CPU_SDPA_ROUTE_HOMOGENEOUS_BF16") = pybind11::int_(static_cast<int>(ark::CpuSdpaRoute::HomogeneousBf16));
  m.attr("ARK_CPU_SDPA_BUILD_HAS_FP16_ROUTE") = pybind11::bool_(CompileFP16());
  m.attr("ARK_CPU_SDPA_BUILD_HAS_BF16_ROUTE") = pybind11::bool_(CompileBF16());
  m.def("ark_cpu_debug_resolve_sdpa_route", &ark::ark_cpu_debug_resolve_sdpa_route);
  m.def("ark_cpu_kv_update", &ark::ark_cpu_kv_update);
  m.def("ark_cpu_packed_kv_descriptor", &ark::ark_cpu_packed_kv_descriptor);
  m.def("ark_cpu_packed_kv_elems", &ark::ark_cpu_packed_kv_elems);
  m.def("ark_cpu_packed_kv_info", &ark::ark_cpu_packed_kv_info);
  m.def("ark_cpu_packed_kv_elems_desc", &ark::ark_cpu_packed_kv_elems_desc);
  m.def("ark_cpu_packed_kv_info_desc", &ark::ark_cpu_packed_kv_info_desc);
  m.def("ark_cpu_update_packed_k", &ark::ark_cpu_update_packed_k);
  m.def("ark_cpu_update_packed_v", &ark::ark_cpu_update_packed_v);
  m.def("ark_cpu_update_packed_k_desc", &ark::ark_cpu_update_packed_k_desc);
  m.def("ark_cpu_update_packed_v_desc", &ark::ark_cpu_update_packed_v_desc);
  m.def("ark_cpu_copy_packed_k", &ark::ark_cpu_copy_packed_k);
  m.def("ark_cpu_copy_packed_v", &ark::ark_cpu_copy_packed_v);
  m.def("ark_cpu_copy_packed_k_desc", &ark::ark_cpu_copy_packed_k_desc);
  m.def("ark_cpu_copy_packed_v_desc", &ark::ark_cpu_copy_packed_v_desc);
  m.def("ark_cpu_shift_packed_k", &ark::ark_cpu_shift_packed_k);
  m.def("ark_cpu_shift_packed_k_desc", &ark::ark_cpu_shift_packed_k_desc);
  m.def("ark_cpu_bestla_sdpa_packed_desc", &ark::ark_cpu_bestla_sdpa_packed_desc);
  m.def("ark_cpu_bestla_sdpa_packed", &ark::ark_cpu_bestla_sdpa_packed);
#endif
}
