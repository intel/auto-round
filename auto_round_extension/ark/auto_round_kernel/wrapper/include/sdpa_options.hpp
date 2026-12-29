// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <iostream>
#include <sycl/queue.hpp>

namespace ark {
namespace detail {

struct Options {
  sycl::queue* queue = nullptr;
  const void *q = nullptr, *k = nullptr, *v = nullptr;
  void* mask = nullptr;
  void* o = nullptr;
  int scale_block_size = 0;
  const void *qscale = nullptr, *kscale = nullptr, *vscale = nullptr;
  const void *block_K = nullptr, *block_V = nullptr;
  const int *page_table = nullptr, *num_pages_per_seq = nullptr;
  bool is_causal = false;
  bool varlen = false;
  bool use_paged_kv = false;
  bool use_tensor_strides = false;
  int batch = 0, num_heads_q = 0, num_heads_kv = 0, seq_len_qo = 0, seq_len_kv = 0, seq_len_kv_cache = 0, page_size = 0,
      head_size_qk = 0, head_size_vo = 0;
  int total_seqlen_q = 0, total_seqlen_kv = 0, total_seqlen_kv_cache = 0;
  int max_seqlen_q = 0, max_seqlen_kv = 0, max_seqlen_kv_cache = 0;
  const int* cu_seqlens_q = nullptr;
  const int* cu_seqlens_k = nullptr;
  const int* cu_seqlens_kv_cache = nullptr;
  int q_stride_s = 0, q_stride_d = 1, q_stride_h = 0, q_stride_b = 0;
  int k_stride_s = 0, k_stride_d = 1, k_stride_h = 0, k_stride_b = 0;
  int v_stride_d = 1, v_stride_s = 0, v_stride_h = 0, v_stride_b = 0;
  int o_stride_s = 0, o_stride_d = 1, o_stride_h = 0, o_stride_b = 0;
  float softmax_scale = 0.0f;
  float* lse = nullptr;  // LSE output buffer (null = skip)
  bool persistent = false;

  void print(std::ostream& os = std::cout) const {
    os << std::boolalpha << "Options {\n"
       << "  q: " << q << "\n"
       << "  k: " << k << "\n"
       << "  v: " << v << "\n"
       << "  o: " << o << "\n"
       << "  mask: " << mask << "\n"
       << "  block_K: " << block_K << "\n"
       << "  block_V: " << block_V << "\n"
       << "  page_table: " << page_table << "\n"
       << "  num_pages_per_seq: " << num_pages_per_seq << "\n"
       << "  is_causal: " << is_causal << "\n"
       << "  varlen: " << varlen << "\n"
       << "  use_paged_kv: " << use_paged_kv << "\n"
       << "  use_tensor_strides: " << use_tensor_strides << "\n"
       << "  batch: " << batch << "\n"
       << "  num_heads_q: " << num_heads_q << "\n"
       << "  num_heads_kv: " << num_heads_kv << "\n"
       << "  seq_len_qo: " << seq_len_qo << "\n"
       << "  seq_len_kv: " << seq_len_kv << "\n"
       << "  seq_len_kv_cache: " << seq_len_kv_cache << "\n"
       << "  page_size: " << page_size << "\n"
       << "  head_size_qk: " << head_size_qk << "\n"
       << "  head_size_vo: " << head_size_vo << "\n"
       << "  total_seqlen_q: " << total_seqlen_q << "\n"
       << "  total_seqlen_kv: " << total_seqlen_kv << "\n"
       << "  total_seqlen_kv_cache: " << total_seqlen_kv_cache << "\n"
       << "  max_seqlen_q: " << max_seqlen_q << "\n"
       << "  max_seqlen_kv: " << max_seqlen_kv << "\n"
       << "  max_seqlen_kv_cache: " << max_seqlen_kv_cache << "\n"
       << "  q_stride: (" << q_stride_s << ", " << q_stride_d << ", " << q_stride_h << ", " << q_stride_b << ")\n"
       << "  k_stride: (" << k_stride_s << ", " << k_stride_d << ", " << k_stride_h << ", " << k_stride_b << ")\n"
       << "  v_stride: (" << v_stride_d << ", " << v_stride_s << ", " << v_stride_h << ", " << v_stride_b << ")\n"
       << "  o_stride: (" << o_stride_s << ", " << o_stride_d << ", " << o_stride_h << ", " << o_stride_b << ")\n"
       << "  softmax_scale: " << softmax_scale << "\n"
       << "  persistent: " << persistent << "\n"
       << "}\n";
  }
};

}  // namespace detail
}  // namespace ark