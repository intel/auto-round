// SYCL-TLA Flash Attention Wrapper (Prefill + Decode)
// Provides both prefill and decode entry points while accounting for convert_type ODR concerns in sycl-tla
//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <cute/util/compat/memory.hpp>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sycl/aliases.hpp>
#include "bestla/bestla.h"
#include "flash_attn_dtype.hpp"
#ifdef ARK_XPU
#include <sycl/sycl.hpp>
#endif

#if defined(ARK_SYCL_TLA)

#ifndef ARK_SDPA_ENABLE_SPARSE
#define ARK_SDPA_ENABLE_SPARSE 1
#endif

#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/util/packed_stride.hpp"
#if defined(ARK_SDPA_ENABLE_DENSE)
#include "stla/xe_sdpa_fwd_mainloop.hpp"
#include "stla/xe_sagev1_fwd_mainloop.hpp"
#include "stla/xe_sage_fwd_kernel.hpp"
#endif
#if defined(ARK_SDPA_ENABLE_SPARSE)
#if __has_include("flash_attention_v2/kernel/mha_fwd_tile_scheduler.hpp")
#include "flash_attention_v2/collective/mha_fwd_mainloop.hpp"
#include "flash_attention_v2/kernel/mha_fwd_tile_scheduler.hpp"
#else
#include "flash_attention_v2/collective/xe_fmha_fwd_mainloop.hpp"
#include "flash_attention_v2/kernel/xe_tile_scheduler.hpp"
#endif
#include "stla/xe_sparse_fmha_fwd_epilogue.hpp"
#include "stla/xe_sparse_sagev1_fwd_mainloop.hpp"
#include "stla/xe_sparse_sdpa_fwd_mainloop.hpp"
#include "stla/xe_sparse_sage_fwd_kernel.hpp"
#endif
#if defined(ARK_SDPA_ENABLE_DENSE)
#include "flash_attention_v2/collective/fmha_fusion.hpp"
#include "flash_attention_v2/collective/xe_fmha_fwd_mainloop.hpp"
#include "flash_attention_v2/kernel/xe_fmha_fwd_kernel.hpp"
#include "flash_attention_v2/kernel/xe_tile_scheduler.hpp"
#endif
#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/util/sycl_event_manager.hpp"
#include <cute/tensor.hpp>
#include <random>

#include "helper.h"
#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/gemm_complex.h"
#include "cutlass/util/reference/device/tensor_compare.h"
#include "sycl_common.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#endif  // ARK_SYCL_TLA

namespace ark {

// FlashAttnDtype is defined in flash_attn_dtype.hpp so that dispatch-only
// translation units such as ark.cpp do not pull in this heavy header.

#if defined(ARK_SYCL_TLA)

namespace sparse_detail {

using namespace cute;

template <class T, class = void>
struct has_canonical_nhd_k : std::false_type {};

template <class T>
struct has_canonical_nhd_k<T, std::void_t<decltype(std::declval<T&>().canonical_nhd_k)>> : std::true_type {};

template <class T, class = void>
struct has_sparse_q_block_size : std::false_type {};

template <class T>
struct has_sparse_q_block_size<T, std::void_t<decltype(std::declval<T&>().sparse_q_block_size)>> : std::true_type {};

template <class T, class = void>
struct has_k_block_valid : std::false_type {};

template <class T>
struct has_k_block_valid<T, std::void_t<decltype(std::declval<T&>().k_block_valid)>> : std::true_type {};

// Sparse SDPA launch options.
//
// Dense SDPA mainly needs tensor pointers, logical shapes, and an optional mask.
// Sparse SDPA adds routing metadata that tells each workgroup which logical K/V
// blocks are worth visiting for each sparse Q block. The fields below are the
// sparse-only knobs that do not exist, or do not matter, in the dense path.
struct Options {
  sycl::queue* queue = nullptr;
   const void *q = nullptr, *k = nullptr, *v = nullptr;
   void* mask = nullptr;
   void* o = nullptr;
  // Selects the Q tile shape at kernel-dispatch time. In the sparse path this
  // also controls how many sparse Q rows one workgroup may cover.
  int q_tile_override = 0;
  // Quantization / scaling granularity for the dense Q/K tensors. Sparse routing
  // uses the same block unit by default unless sparse_q_block_size overrides it.
  int scale_block_size = 0;
  // Sparse routing granularity along Q. When this differs from scale_block_size
  // we decouple "how Q/K are quantized" from "how many Q tokens share one LUT row".
  // Example: q_tile=256 with sparse_q_block_size=256 means one sparse row covers
  // the full workgroup tile even though scales still live at 64-token granularity.
  int sparse_q_block_size = 0;
  const void *qscale = nullptr, *kscale = nullptr, *vscale = nullptr;
  // Sparse routing metadata is stored per (batch, q_head, q_block). Each LUT row is delta-encoded
  // over logical KV blocks and valid_block_num says how many entries in that row are live.
  const int *lut = nullptr, *valid_block_num = nullptr;
  // Optional per-logical-K-block valid lengths for a 64-token sparse K routing
  // grid. Entry b says how many of the 64 keys in route block b are real; every
  // key column at or beyond that limit is masked to -inf before softmax so that
  // zero padded tail tokens never enter the denominator.
  const int *k_block_valid = nullptr;
  // Number of logical sparse Q rows and logical sparse K columns represented by
  // the LUT. These are not tile counts in the dense GEMM sense; they describe the
  // routing grid that the sparse mainloop walks.
  int num_q_blocks = 0, num_k_blocks = 0;
  const void *block_K = nullptr, *block_V = nullptr;
  const int *page_table = nullptr, *num_pages_per_seq = nullptr;
  // Optional execution schedule for multi-row sparse SDPA. Rows are stored as
  // [batch, q_head, q_group, sparse_row, round]. A negative entry means that
  // sparse row is idle in that round. This changes only the order in which the
  // already-selected K blocks are visited, never the selected block set.
  const int* execution_schedule = nullptr;
  const int* execution_schedule_rounds = nullptr;
  int execution_schedule_max_rounds = 0;
  bool is_causal = false;
  bool varlen = false;
  bool use_paged_kv = false;
  bool use_tensor_strides = false;
  int batch = 0, num_heads_q = 0, num_heads_kv = 0, seq_len_qo = 0, seq_len_kv = 0, seq_len_kv_cache = 0, page_size = 0,
      head_size_qk = 0, head_size_vo = 0;
  int total_seqlen_q = 0, total_seqlen_kv = 0, total_seqlen_kv_cache = 0;
  int max_seqlen_q = 0, max_seqlen_kv = 0, max_seqlen_kv_cache = 0;
  int q_stride_s = 0, q_stride_d = 1, q_stride_h = 0, q_stride_b = 0;
  int k_stride_s = 0, k_stride_d = 1, k_stride_h = 0, k_stride_b = 0;
  int v_stride_d = 1, v_stride_s = 0, v_stride_h = 0, v_stride_b = 0;
  int o_stride_s = 0, o_stride_d = 1, o_stride_h = 0, o_stride_b = 0;
  float softmax_scale = 0.0f;
  bool persistent = false;

  void print(std::ostream& os = std::cout) const {
    os << std::boolalpha << "Options {\n"
       << "  q: " << q << "\n"
       << "  k: " << k << "\n"
       << "  v: " << v << "\n"
       << "  o: " << o << "\n"
       << "  mask: " << mask << "\n"
       << "  q_tile_override: " << q_tile_override << "\n"
       << "  sparse_q_block_size: " << sparse_q_block_size << "\n"
       << "  lut: " << lut << "\n"
       << "  valid_block_num: " << valid_block_num << "\n"
       << "  k_block_valid: " << k_block_valid << "\n"
       << "  num_q_blocks: " << num_q_blocks << "\n"
       << "  num_k_blocks: " << num_k_blocks << "\n"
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

template <class MainloopArguments>
MainloopArguments make_sage_mainloop_arguments(const Options& options) {
  if constexpr (has_canonical_nhd_k<MainloopArguments>::value) {
    // Sparse mainloop extends the dense-style argument bundle with routing state.
    // The extra fields below are exactly what makes the sparse path different:
    // scale_block_size / qscale / kscale: dequantization metadata for INT8 Q/K
    // lut / valid_block_num: delta-encoded sparse routing table
    // num_q_blocks / num_k_blocks: logical routing-grid shape
    // sparse_q_block_size: how many Q tokens share one LUT row
    MainloopArguments args{options.softmax_scale,
                           static_cast<const float*>(options.mask),
                           options.scale_block_size,
                           static_cast<const float*>(options.qscale),
                           static_cast<const float*>(options.kscale),
                           static_cast<const float*>(options.vscale),
                           options.lut,
                           options.valid_block_num,
                           options.num_q_blocks,
                           // num_k_blocks counts the logical KV blocks visible to sparse routing. For cached decode this
                           // spans the concatenated cache + current KV space even though the kernel may source data from
                           // different tensors under the hood.
                           options.num_k_blocks,
                           options.sparse_q_block_size,
                           false,
                           options.use_paged_kv ? options.page_table : nullptr,
                           options.use_paged_kv ? options.page_size : 0,
                           options.use_paged_kv ? options.num_pages_per_seq : nullptr};
    // Only the native-precision sparse SDPA mainloop carries the optional
    // per-K-block valid lengths; the INT8 sparse SAGE mainloop shares the
    // canonical_nhd_k layout and simply ignores them.
    if constexpr (has_k_block_valid<MainloopArguments>::value) {
      args.k_block_valid = options.k_block_valid;
    }
    return args;
  } else {
    return {options.softmax_scale,
            static_cast<const float*>(options.mask),
            options.scale_block_size,
            static_cast<const float*>(options.qscale),
            static_cast<const float*>(options.kscale),
            static_cast<const float*>(options.vscale),
            options.use_paged_kv ? options.page_table : nullptr,
            options.use_paged_kv ? options.page_size : 0,
            options.use_paged_kv ? options.num_pages_per_seq : nullptr};
  }
}

    template <typename StrideQ, typename StrideK, typename StrideV, typename StrideO>
    inline void set_tensor_strides_from_options(const Options& options, StrideQ& stride_Q, StrideK& stride_K,
                  StrideV& stride_V, StrideO& stride_O) {
      stride_Q = cute::make_stride(options.q_stride_s, cute::_1{}, options.q_stride_h, options.q_stride_b);
      stride_K = cute::make_stride(options.k_stride_s, cute::_1{}, options.k_stride_h, options.k_stride_b);
      stride_V = cute::make_stride(cute::_1{}, options.v_stride_s, options.v_stride_h, options.v_stride_b);
      stride_O = cute::make_stride(options.o_stride_s, cute::_1{}, options.o_stride_h, options.o_stride_b);
    }

// 3 input matrices: (K)eys, (Q)ueries and (V)alues.
using LayoutQ = cutlass::layout::RowMajor;
using LayoutK = cutlass::layout::ColumnMajor;
using LayoutV = cutlass::layout::RowMajor;
using LayoutO = cutlass::layout::RowMajor;

#if defined(ARK_SDPA_ENABLE_DENSE)
template <class FMHAKernel, bool isVarLen = false>
struct KernelRunner {
  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;

  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;

  using CollectiveMainloop = typename FMHAKernel::CollectiveMainloop;
  using ElementS = typename CollectiveMainloop::ElementS;

  using ProblemShapeType = cutlass::fmha::kernel::FMHAProblemShape<isVarLen>;

  //
  // Data members
  //

  /// Initialization
  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideK stride_K_cache;
  StrideV stride_V_cache;
  StrideO stride_O;
  uint64_t seed = 0;

  //
  // Methods
  //

  // Note that the GemmUniversalAdapter currently doesn't support flash attention, which is why this
  // secondary `run` function is required to launch the kernel.
  static void run(typename FMHAKernel::Params params, sycl::queue queue) {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    dim3 const block = FMHAKernel::get_block_shape();
    dim3 const grid = FMHAKernel::get_grid_shape(params);

    // configure smem size and carveout
    int smem_size = FMHAKernel::SharedStorageSize;

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    // Launch parameters depend on whether SYCL compiler supports work-group scratch memory extension
    compat::experimental::launch_properties launch_props{
        syclex::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{syclex::sub_group_size<cute::intel::sg_size>,
                                                         intelex::grf_size<256>};
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    auto event = compat::experimental::launch<cutlass::device_kernel<FMHAKernel>, FMHAKernel>(policy, queue, params);

    EventManager::getInstance().addEvent(event);
  }

  template <class ProblemShape>
  auto initialize_varlen(const ProblemShape& problem_size, const Options& options) {
    ProblemShape problem_size_for_init = problem_size;
    get<0>(problem_size_for_init) = 1;
    get<3>(problem_size_for_init) = options.total_seqlen_q;
    get<4>(problem_size_for_init) = options.total_seqlen_kv;
    get<5>(problem_size_for_init) = options.total_seqlen_kv_cache;

    ProblemShapeType problem_size_for_launch;
    problem_size_for_launch.batch = get<0>(problem_size);
    problem_size_for_launch.num_heads_q = get<1>(problem_size);
    problem_size_for_launch.num_heads_kv = get<2>(problem_size);
    problem_size_for_launch.seq_len_qo = cutlass::fmha::collective::VariableLength{options.max_seqlen_q};
    problem_size_for_launch.seq_len_kv = cutlass::fmha::collective::VariableLength{options.max_seqlen_kv};
    problem_size_for_launch.seq_len_kv_cache = cutlass::fmha::collective::VariableLength{options.max_seqlen_kv_cache};
    problem_size_for_launch.head_size_qk = get<6>(problem_size);
    problem_size_for_launch.head_size_vo = get<7>(problem_size);

    return cute::make_tuple(problem_size_for_init, problem_size_for_launch);
  }

  ProblemShapeType initialize(const Options& options) {
    auto problem_shape_in =
        cute::make_tuple(options.batch, options.num_heads_q, options.num_heads_kv, options.seq_len_qo,
                         options.seq_len_kv, options.seq_len_kv_cache, options.head_size_qk, options.head_size_vo);
    ProblemShapeType shape;

    decltype(problem_shape_in) problem_size;

    if constexpr (isVarLen) {
      auto [problem_shape_init, problem_shape_launch] = initialize_varlen(problem_shape_in, options);
      problem_size = problem_shape_init;
      shape = problem_shape_launch;
    } else {
      problem_size = problem_shape_in;
      shape.batch = options.batch;
      shape.num_heads_q = options.num_heads_q;
      shape.num_heads_kv = options.num_heads_kv;
      shape.seq_len_qo = options.seq_len_qo;
      shape.seq_len_kv = options.seq_len_kv;
      shape.seq_len_kv_cache = options.seq_len_kv_cache;
      shape.head_size_qk = options.head_size_qk;
      shape.head_size_vo = options.head_size_vo;
    }

    auto [batch, num_heads_q, num_heads_kv, seq_len_qo, seq_len_kv, seq_len_kv_cache, head_size_qk, head_size_vo] =
        problem_size;
    auto shape_Q = cute::make_shape(seq_len_qo, head_size_qk, num_heads_q, batch);
    auto shape_K = cute::make_shape(seq_len_kv, head_size_qk, num_heads_kv, batch);
    auto shape_V = cute::make_shape(head_size_vo, seq_len_kv, num_heads_kv, batch);
    auto shape_K_cache = cute::make_shape(seq_len_kv_cache, head_size_qk, num_heads_kv, batch);
    auto shape_V_cache = cute::make_shape(head_size_vo, seq_len_kv_cache, num_heads_kv, batch);
    auto shape_O = cute::make_shape(seq_len_qo, head_size_vo, num_heads_q, batch);

    if constexpr (!isVarLen) {
      if (options.use_tensor_strides) {
        set_tensor_strides_from_options(options, stride_Q, stride_K, stride_V, stride_O);
      } else {
        stride_Q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
        stride_K = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
        stride_V = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
        stride_O = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
      }
    } else {
      stride_Q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
      stride_K = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
      stride_V = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
      stride_O = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
    }
    stride_K_cache = cutlass::make_cute_packed_stride(StrideK{}, shape_K_cache);
    stride_V_cache = cutlass::make_cute_packed_stride(StrideV{}, shape_V_cache);

    if constexpr (isVarLen) {
      // shape.seq_len_qo.cumulative_length = device_cumulative_seqlen_q.get();
      // shape.seq_len_kv.cumulative_length = device_cumulative_seqlen_kv.get();
      // shape.seq_len_kv_cache.cumulative_length = device_cumulative_seqlen_kv_cache.get();
    }
    return shape;
  }

  cutlass::Status run(const Options& options, const cutlass::KernelHardwareInfo& hw_info) {
    ProblemShapeType shape = initialize(options);

    typename FMHAKernel::Arguments arguments{
        {
            shape,
            static_cast<const FMHAKernel::ElementQ*>(options.q),
            stride_Q,
            static_cast<const FMHAKernel::ElementK*>(options.k),
            stride_K,
            static_cast<const FMHAKernel::ElementV*>(options.v),
            stride_V,
            static_cast<FMHAKernel::ElementO*>(options.o),
            stride_O,
            static_cast<const FMHAKernel::ElementK*>(options.block_K),
            stride_K_cache,
            static_cast<const FMHAKernel::ElementV*>(options.block_V),
            stride_V_cache,
        },
        {options.softmax_scale, static_cast<FMHAKernel::ElementQ*>(options.mask),
         options.use_paged_kv ? options.page_table : nullptr, options.use_paged_kv ? options.page_size : 0,
         options.use_paged_kv ? options.num_pages_per_seq : nullptr},
        {},
        hw_info};
    // Define device-global scratch memory
    size_t workspace_size = FMHAKernel::get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);
    if (!FMHAKernel::can_implement(arguments)) {
      std::cout << "Invalid Problem Size: " << options.batch << 'x' << options.num_heads_q << 'x' << options.seq_len_qo
                << 'x' << options.seq_len_kv << 'x' << options.head_size_qk << 'x' << options.head_size_vo
                << (options.is_causal ? "xCausal" : "xNonCausal") << std::endl;
      return cutlass::Status::kErrorInvalidProblem;
    }

    // Initialize the workspace
    CUTLASS_CHECK(FMHAKernel::initialize_workspace(arguments, workspace.get()));

    // Convert host-side arguments to device-side arguments to be passed to the kernel
    auto params = FMHAKernel::to_underlying_arguments(arguments, workspace.get());

    run(params, options.queue ? *options.queue : compat::get_default_queue());

    return cutlass::Status::kSuccess;
  }
};

template <bool Causal, typename TileShapeQK, typename TileShapePV, typename TileShapeOutput, typename SubgroupLayoutQK,
          typename SubgroupLayoutPV_, /* void -> default */
          int PipelineStages, bool persistent, typename ElementQ = bfloat16_t, typename ElementK = bfloat16_t,
          typename ElementV = bfloat16_t, typename ElementO = ElementQ,
          typename MMAOperation_ = void, /* void -> default */
          typename StrideQ = Stride<int, _1, int, int>, typename StrideK = Stride<int, _1, int, int>,
          typename StrideV = Stride<_1, int, int, int>, typename StrideO = Stride<int, _1, int, int>,
          typename GmemTiledCopyQ = void, /* void -> default block 2D */
          typename GmemTiledCopyK = void, typename GmemTiledCopyV = void, typename GmemTiledCopyO = void>
struct FMHAConfig {
  static constexpr int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  using MMAOperation = cute::conditional_t<
      is_void_v<MMAOperation_>,
      typename cute::conditional_t<
          cute::is_same_v<ElementQ, cutlass::float_e5m2_t> || cute::is_same_v<ElementQ, cutlass::float_e4m3_t>,
          XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, half_t>, XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>>,
      MMAOperation_>;
  using SubgroupLayoutPV =
      cute::conditional_t<is_void_v<SubgroupLayoutPV_>,
                          decltype(cutlass::fmha::collective::get_sg_layout_pv(SubgroupLayoutQK{})), SubgroupLayoutPV_>;

  template <bool isVarLen, bool CachedKV, bool PagedKV, class Scheduler>
  static int run(const Options& options) {
    //
    // Run examples
    //

    // The KernelHardwareInfo struct holds the number of EUs on the GPU with a given device ID. This
    // information is used by the underlying kernel.
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

    using ProblemShapeType = cutlass::fmha::kernel::FMHAProblemShape<isVarLen>;

    using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;

    static_assert(get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
                  "Output tile and P*V tile have different sizes in Q dimension");
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(make_gmem_ptr(&val), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
    using TensorK_cache = TensorK;
    using TensorV_cache = TensorV;
    using GmemTiledCopyK_cache = GmemTiledCopyK;
    using GmemTiledCopyV_cache = GmemTiledCopyV;
    using MainloopDispatchPolicy = cutlass::sdpa::XeDefault<PipelineStages>;
    if constexpr (Causal) {
      // Mainloop
      using CollectiveMainloop =
          cutlass::fmha::collective::SDPAFwdMainloop<MainloopDispatchPolicy, Causal, false, CachedKV, PagedKV,
                                                     TiledMMAQK, TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                     TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                     GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;

      // Epilogue
      using CollectiveEpilogue = cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput,
                                                                                   TensorO, GmemTiledCopyO>;

      static_assert(!(persistent & Causal), "persistent SDPA kernel not support Causal yet");
      using FMHAKernel = conditional_t<
          is_same_v<Scheduler, cutlass::fmha::kernel::XeFHMAIndividualPersistentTileScheduler>,
          cutlass::fmha::kernel::XeFMHAFwdDynamicSplitKernel<ProblemShapeType, CollectiveMainloop, CollectiveEpilogue,
                                                             Scheduler>,
          cutlass::fmha::kernel::XeFMHAFwdKernel<ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, Scheduler>>;

      KernelRunner<FMHAKernel, isVarLen> runner;

      CUTLASS_CHECK(runner.run(options, hw_info));
    } else {
      if (options.mask) {
        // Mainloop
        using CollectiveMainloop =
            cutlass::fmha::collective::SDPAFwdMainloop<MainloopDispatchPolicy, Causal, true, CachedKV, PagedKV,
                                                       TiledMMAQK, TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                       TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                       GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;

        // Epilogue
        using CollectiveEpilogue = cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput,
                                                                                     TensorO, GmemTiledCopyO>;

        static_assert(!(persistent & Causal), "persistent SDPA kernel not support Causal yet");
        using FMHAKernel =
            conditional_t<is_same_v<Scheduler, cutlass::fmha::kernel::XeFHMAIndividualPersistentTileScheduler>,
                          cutlass::fmha::kernel::XeFMHAFwdDynamicSplitKernel<ProblemShapeType, CollectiveMainloop,
                                                                             CollectiveEpilogue, Scheduler>,
                          cutlass::fmha::kernel::XeFMHAFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                 CollectiveEpilogue, Scheduler>>;

        KernelRunner<FMHAKernel, isVarLen> runner;

        CUTLASS_CHECK(runner.run(options, hw_info));
      } else {
        // Mainloop
        using CollectiveMainloop =
            cutlass::fmha::collective::SDPAFwdMainloop<MainloopDispatchPolicy, Causal, false, CachedKV, PagedKV,
                                                       TiledMMAQK, TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                       TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                       GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;

        // Epilogue
        using CollectiveEpilogue = cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput,
                                                                                     TensorO, GmemTiledCopyO>;

        static_assert(!(persistent & Causal), "persistent SDPA kernel not support Causal yet");
        using FMHAKernel =
            conditional_t<is_same_v<Scheduler, cutlass::fmha::kernel::XeFHMAIndividualPersistentTileScheduler>,
                          cutlass::fmha::kernel::XeFMHAFwdDynamicSplitKernel<ProblemShapeType, CollectiveMainloop,
                                                                             CollectiveEpilogue, Scheduler>,
                          cutlass::fmha::kernel::XeFMHAFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                 CollectiveEpilogue, Scheduler>>;

        KernelRunner<FMHAKernel, isVarLen> runner;

        CUTLASS_CHECK(runner.run(options, hw_info));
      }
    }

    return 0;
  }

  static int run(const Options& options) {
    bool cached_kv = options.seq_len_kv_cache > 0;
    if constexpr (persistent) {
      if (options.use_paged_kv || options.seq_len_kv_cache > 0) {
        std::cerr
            << "Error: Persistent kernel does not support paged/cached KV cache (use_paged_kv or seq_len_kv_cache > 0)."
            << std::endl;
        return -1;
      }
      return run<false, false, false, cutlass::fmha::kernel::XeFHMAIndividualPersistentTileScheduler>(options);
    } else if (options.use_paged_kv && !options.varlen) {
      throw std::runtime_error("Paged KV without varlen is not supported yet");
      // return run<false, true, true, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else if (!options.use_paged_kv && options.varlen && !cached_kv) {
      throw std::runtime_error("Varlen without cached KV is not supported yet");
      // return run<true, false, false, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else if (!options.use_paged_kv && !options.varlen && !cached_kv) {
      return run<false, false, false, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else if (!options.use_paged_kv && options.varlen && cached_kv) {
      throw std::runtime_error("Varlen with cached KV but without paged KV is not supported yet");
      // return run<true, true, false, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else if (!options.use_paged_kv && !options.varlen && cached_kv) {
      throw std::runtime_error("Cached KV without varlen is not supported yet");
      // return run<false, true, false, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else {
      throw std::runtime_error("The combination of options is not supported yet");
      // return run<true, true, true, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    }
  }
};
#endif  // ARK_SDPA_ENABLE_DENSE

template <class FMHAKernel, bool isVarLen = false>
struct SageKernelRunner {
  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;

  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;

  using CollectiveMainloop = typename FMHAKernel::CollectiveMainloop;
  using ElementS = typename CollectiveMainloop::ElementS;

  using ProblemShapeType = typename FMHAKernel::ProblemShape;

  //
  // Data members
  //

  /// Initialization
  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideK stride_K_cache;
  StrideV stride_V_cache;
  StrideO stride_O;
  uint64_t seed = 0;

  //
  // Methods
  //

  // Note that the GemmUniversalAdapter currently doesn't support flash attention, which is why this
  // secondary `run` function is required to launch the kernel.
  static void run(typename FMHAKernel::Params params, sycl::queue queue) {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    dim3 const block = FMHAKernel::get_block_shape();
    dim3 const grid = FMHAKernel::get_grid_shape(params);

    // configure smem size and carveout
    int smem_size = FMHAKernel::SharedStorageSize;

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    // Launch parameters depend on whether SYCL compiler supports work-group scratch memory extension
    compat::experimental::launch_properties launch_props{
        syclex::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{syclex::sub_group_size<cute::intel::sg_size>,
                                                         intelex::grf_size<256>};
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    auto event = compat::experimental::launch<cutlass::device_kernel<FMHAKernel>, FMHAKernel>(policy, queue, params);

    EventManager::getInstance().addEvent(event);
  }

  template <class ProblemShape>
  auto initialize_varlen(const ProblemShape& problem_size, const Options& options) {
    ProblemShape problem_size_for_init = problem_size;
    get<0>(problem_size_for_init) = 1;
    get<3>(problem_size_for_init) = options.total_seqlen_q;
    get<4>(problem_size_for_init) = options.total_seqlen_kv;
    get<5>(problem_size_for_init) = options.total_seqlen_kv_cache;

    ProblemShapeType problem_size_for_launch;
    problem_size_for_launch.batch = get<0>(problem_size);
    problem_size_for_launch.num_heads_q = get<1>(problem_size);
    problem_size_for_launch.num_heads_kv = get<2>(problem_size);
    using SeqLenType = typename ProblemShapeType::SeqLenType;
    problem_size_for_launch.seq_len_qo = SeqLenType{options.max_seqlen_q};
    problem_size_for_launch.seq_len_kv = SeqLenType{options.max_seqlen_kv};
    problem_size_for_launch.seq_len_kv_cache = SeqLenType{options.max_seqlen_kv_cache};
    problem_size_for_launch.head_size_qk = get<6>(problem_size);
    problem_size_for_launch.head_size_vo = get<7>(problem_size);

    return cute::make_tuple(problem_size_for_init, problem_size_for_launch);
  }

  ProblemShapeType initialize(const Options& options) {
    auto problem_shape_in =
        cute::make_tuple(options.batch, options.num_heads_q, options.num_heads_kv, options.seq_len_qo,
                         options.seq_len_kv, options.seq_len_kv_cache, options.head_size_qk, options.head_size_vo);
    ProblemShapeType shape;

    decltype(problem_shape_in) problem_size;

    if constexpr (isVarLen) {
      auto [problem_shape_init, problem_shape_launch] = initialize_varlen(problem_shape_in, options);
      problem_size = problem_shape_init;
      shape = problem_shape_launch;
    } else {
      problem_size = problem_shape_in;
      shape.batch = options.batch;
      shape.num_heads_q = options.num_heads_q;
      shape.num_heads_kv = options.num_heads_kv;
      shape.seq_len_qo = options.seq_len_qo;
      shape.seq_len_kv = options.seq_len_kv;
      shape.seq_len_kv_cache = options.seq_len_kv_cache;
      shape.head_size_qk = options.head_size_qk;
      shape.head_size_vo = options.head_size_vo;
    }

    auto [batch, num_heads_q, num_heads_kv, seq_len_qo, seq_len_kv, seq_len_kv_cache, head_size_qk, head_size_vo] =
        problem_size;
    auto shape_Q = cute::make_shape(seq_len_qo, head_size_qk, num_heads_q, batch);
    auto shape_K = cute::make_shape(seq_len_kv, head_size_qk, num_heads_kv, batch);
    auto shape_V = cute::make_shape(head_size_vo, seq_len_kv, num_heads_kv, batch);
    auto shape_K_cache = cute::make_shape(seq_len_kv_cache, head_size_qk, num_heads_kv, batch);
    auto shape_V_cache = cute::make_shape(head_size_vo, seq_len_kv_cache, num_heads_kv, batch);
    auto shape_O = cute::make_shape(seq_len_qo, head_size_vo, num_heads_q, batch);

    if constexpr (!isVarLen) {
      if (options.use_tensor_strides) {
        set_tensor_strides_from_options(options, stride_Q, stride_K, stride_V, stride_O);
      } else {
        stride_Q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
        stride_K = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
        stride_V = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
        stride_O = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
      }
    } else {
      stride_Q = cutlass::make_cute_packed_stride(StrideQ{}, shape_Q);
      stride_K = cutlass::make_cute_packed_stride(StrideK{}, shape_K);
      stride_V = cutlass::make_cute_packed_stride(StrideV{}, shape_V);
      stride_O = cutlass::make_cute_packed_stride(StrideO{}, shape_O);
    }
    stride_K_cache = cutlass::make_cute_packed_stride(StrideK{}, shape_K_cache);
    stride_V_cache = cutlass::make_cute_packed_stride(StrideV{}, shape_V_cache);

    if constexpr (isVarLen) {
      // shape.seq_len_qo.cumulative_length = device_cumulative_seqlen_q.get();
      // shape.seq_len_kv.cumulative_length = device_cumulative_seqlen_kv.get();
      // shape.seq_len_kv_cache.cumulative_length = device_cumulative_seqlen_kv_cache.get();
    }
    return shape;
  }

  cutlass::Status run(const Options& options, const cutlass::KernelHardwareInfo& hw_info) {
    ProblemShapeType shape = initialize(options);

    typename FMHAKernel::Arguments arguments{
        {
            shape,
            static_cast<const FMHAKernel::ElementQ*>(options.q),
            stride_Q,
            static_cast<const FMHAKernel::ElementK*>(options.k),
            stride_K,
            static_cast<const FMHAKernel::ElementV*>(options.v),
            stride_V,
            static_cast<FMHAKernel::ElementO*>(options.o),
            stride_O,
            static_cast<const FMHAKernel::ElementK*>(options.block_K),
            stride_K_cache,
            static_cast<const FMHAKernel::ElementV*>(options.block_V),
            stride_V_cache,
            options.execution_schedule,
            options.execution_schedule_rounds,
            options.execution_schedule_max_rounds,
        },
        make_sage_mainloop_arguments<typename FMHAKernel::MainloopArguments>(options),
        {},
        hw_info};
    // Define device-global scratch memory
    size_t workspace_size = FMHAKernel::get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);
    if (!FMHAKernel::can_implement(arguments)) {
      std::cout << "Invalid Problem Size: " << options.batch << 'x' << options.num_heads_q << 'x' << options.seq_len_qo
                << 'x' << options.seq_len_kv << 'x' << options.head_size_qk << 'x' << options.head_size_vo
                << (options.is_causal ? "xCausal" : "xNonCausal") << std::endl;
      return cutlass::Status::kErrorInvalidProblem;
    }

    // Initialize the workspace
    CUTLASS_CHECK(FMHAKernel::initialize_workspace(arguments, workspace.get()));

    // Convert host-side arguments to device-side arguments to be passed to the kernel
    auto params = FMHAKernel::to_underlying_arguments(arguments, workspace.get());

    run(params, options.queue ? *options.queue : compat::get_default_queue());

    return cutlass::Status::kSuccess;
  }
};

#if defined(ARK_SDPA_ENABLE_DENSE)
template <bool Causal, bool UseInt8PV, bool WriteBackInt8PV, bool ExecuteInt8PV, typename TileShapeQK,
          typename TileShapePV, typename TileShapeOutput, typename SubgroupLayoutQK,
          typename SubgroupLayoutPV_, /* void -> default */
          int PipelineStages, bool persistent, typename ElementQ = bfloat16_t, typename ElementK = bfloat16_t,
          typename ElementV = bfloat16_t, typename ElementO = ElementQ,
          typename MMAOperation_ = void, /* void -> default */
          typename StrideQ = Stride<int, _1, int, int>, typename StrideK = Stride<int, _1, int, int>,
          typename StrideV = Stride<_1, int, int, int>, typename StrideO = Stride<int, _1, int, int>,
          typename GmemTiledCopyQ = void, /* void -> default block 2D */
          typename GmemTiledCopyK = void, typename GmemTiledCopyV = void, typename GmemTiledCopyO = void>
struct SageConfig {
  static constexpr int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  using MMAOperation =
      cute::conditional_t<is_void_v<MMAOperation_>, XE_DPAS_TT<cute::gcd(SGTileQ, 8), int32_t, int8_t>, MMAOperation_>;
  // The PV "float" tiled MMA operates on the output element type. For UseInt8PV the kernel also
  // constructs a separate int8 quantized PV MMA internally, while this float MMA only needs to
  // describe the tile shape used for the accumulator and dequantized path. For the non-int8-PV
  // path, V is consumed directly so we use ElementO (== ElementV) which supports half_t / bfloat16_t.
  using MMAOperationPV = cute::conditional_t<is_void_v<MMAOperation_>,
                                             XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementO>, MMAOperation_>;
  using SubgroupLayoutPV =
      cute::conditional_t<is_void_v<SubgroupLayoutPV_>,
                          decltype(cutlass::fmha::collective::get_sg_layout_pv(SubgroupLayoutQK{})), SubgroupLayoutPV_>;

  template <bool isVarLen, bool CachedKV, bool PagedKV, class Scheduler>
  static int run(const Options& options) {
    //
    // Run examples
    //

    // The KernelHardwareInfo struct holds the number of EUs on the GPU with a given device ID. This
    // information is used by the underlying kernel.
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);

    using ProblemShapeType = cutlass::fmha::kernel::SparseSageProblemShape<isVarLen>;

    using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV =
        typename TiledMMAHelper<MMA_Atom<MMAOperationPV>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;

    static_assert(get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
                  "Output tile and P*V tile have different sizes in Q dimension");
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(make_gmem_ptr(&val), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
    using TensorK_cache = TensorK;
    using TensorV_cache = TensorV;
    using GmemTiledCopyK_cache = GmemTiledCopyK;
    using GmemTiledCopyV_cache = GmemTiledCopyV;

    // Mainloop
    using MainloopDispatchPolicy = cutlass::sage::XeDefault<PipelineStages>;
    if constexpr (Causal) {
      using CollectiveMainloop =
          cutlass::fmha::collective::SAGEV1FwdMainloop<MainloopDispatchPolicy, Causal, false, CachedKV, PagedKV,
                                 UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, TiledMMAQK,
                                 TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                       TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                       GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;

      // Epilogue
      using CollectiveEpilogue =
          cutlass::fmha::collective::FMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO, GmemTiledCopyO>;

      static_assert(!(persistent & Causal), "persistent SDPA kernel not support Causal yet");
      using FMHAKernel =
          cutlass::fmha::kernel::XeSageFwdKernel<ProblemShapeType, CollectiveMainloop, CollectiveEpilogue, Scheduler>;

      SageKernelRunner<FMHAKernel, isVarLen> runner;

      CUTLASS_CHECK(runner.run(options, hw_info));
    } else {
      if (options.mask) {
        using CollectiveMainloop =
            cutlass::fmha::collective::SAGEV1FwdMainloop<MainloopDispatchPolicy, Causal, true, CachedKV, PagedKV,
                                 UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, TiledMMAQK,
                                 TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                         TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                         GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;

        // Epilogue
        using CollectiveEpilogue =
            cutlass::fmha::collective::FMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO, GmemTiledCopyO>;

        static_assert(!(persistent & Causal), "persistent SDPA kernel not support Causal yet");
        using FMHAKernel = cutlass::fmha::kernel::XeSageFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                  CollectiveEpilogue, Scheduler>;

        SageKernelRunner<FMHAKernel, isVarLen> runner;

        CUTLASS_CHECK(runner.run(options, hw_info));
      } else {
        using CollectiveMainloop =
            cutlass::fmha::collective::SAGEV1FwdMainloop<MainloopDispatchPolicy, Causal, false, CachedKV, PagedKV,
                                 UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, TiledMMAQK,
                                 TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                         TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                         GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;

        // Epilogue
        using CollectiveEpilogue =
            cutlass::fmha::collective::FMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO, GmemTiledCopyO>;

        static_assert(!(persistent & Causal), "persistent SDPA kernel not support Causal yet");
        using FMHAKernel = cutlass::fmha::kernel::XeSageFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                  CollectiveEpilogue, Scheduler>;

        SageKernelRunner<FMHAKernel, isVarLen> runner;

        CUTLASS_CHECK(runner.run(options, hw_info));
      }
    }
    return 0;
  }

  static int run(const Options& options) {
    bool cached_kv = options.seq_len_kv_cache > 0;
    if constexpr (persistent) {
      if (options.use_paged_kv || options.seq_len_kv_cache > 0) {
        std::cerr
            << "Error: Persistent kernel does not support paged/cached KV cache (use_paged_kv or seq_len_kv_cache > 0)."
            << std::endl;
        return -1;
      }
      return run<false, false, false, cutlass::fmha::kernel::XeFHMAIndividualPersistentTileScheduler>(options);
    } else if (options.use_paged_kv && !options.varlen) {
      throw std::runtime_error("Paged KV without varlen is not supported yet");
      // return run<false, true, true, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else if (!options.use_paged_kv && options.varlen && !cached_kv) {
      throw std::runtime_error("Varlen without cached KV is not supported yet");
      // return run<true, false, false, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else if (!options.use_paged_kv && !options.varlen && !cached_kv) {
      return run<false, false, false, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else if (!options.use_paged_kv && options.varlen && cached_kv) {
      throw std::runtime_error("Varlen with cached KV but without paged KV is not supported yet");
      // return run<true, true, false, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else if (!options.use_paged_kv && !options.varlen && cached_kv) {
      throw std::runtime_error("Cached KV without varlen is not supported yet");
      // return run<false, true, false, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    } else {
      throw std::runtime_error("The combination of options is not supported yet");
      // return run<true, true, true, cutlass::fmha::kernel::XeFHMAIndividualTileScheduler>(options);
    }
  }
};
#endif

#if defined(ARK_SDPA_ENABLE_SPARSE)
#if __has_include("flash_attention_v2/kernel/mha_fwd_tile_scheduler.hpp")
namespace sparse_collective = cutlass::mha::collective;
using SparseTileScheduler = cutlass::mha::kernel::XeFHMAIndividualTileScheduler<>;
#else
namespace sparse_collective = cutlass::fmha::collective;
using SparseTileScheduler = cutlass::fmha::kernel::XeFHMAIndividualTileScheduler;
#endif

template <bool Causal, bool UseInt8PV, bool WriteBackInt8PV, bool ExecuteInt8PV, typename TileShapeQK,
          typename TileShapePV, typename TileShapeOutput, typename SubgroupLayoutQK,
          typename SubgroupLayoutPV_, int PipelineStages, bool persistent,
          typename ElementQ = bfloat16_t,
          typename ElementK = bfloat16_t, typename ElementV = bfloat16_t, typename ElementO = ElementQ,
          typename MMAOperation_ = void, typename StrideQ = Stride<int, _1, int, int>,
          typename StrideK = Stride<int, _1, int, int>, typename StrideV = Stride<_1, int, int, int>,
          typename StrideO = Stride<int, _1, int, int>, typename GmemTiledCopyQ = void,
          typename GmemTiledCopyK = void, typename GmemTiledCopyV = void, typename GmemTiledCopyO = void>
struct SparseSageConfig {
  static constexpr int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  using MMAOperation =
      cute::conditional_t<is_void_v<MMAOperation_>, XE_DPAS_TT<cute::gcd(SGTileQ, 8), int32_t, int8_t>, MMAOperation_>;
  using MMAOperationPV = cute::conditional_t<is_void_v<MMAOperation_>,
                                             XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementO>, MMAOperation_>;
  using SubgroupLayoutPV =
      cute::conditional_t<is_void_v<SubgroupLayoutPV_>,
                decltype(sparse_collective::get_sg_layout_pv(SubgroupLayoutQK{})), SubgroupLayoutPV_>;

  template <bool HasMask, bool CachedKV, class Scheduler>
  static int run(const Options& options) {
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);
    using ProblemShapeType = cutlass::fmha::kernel::SparseSageProblemShape<false>;
    using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV =
        typename TiledMMAHelper<MMA_Atom<MMAOperationPV>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;
    static_assert(get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
                  "Output tile and P*V tile have different sizes in Q dimension");
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});
    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(make_gmem_ptr(&val), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };
    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
    using TensorK_cache = TensorK;
    using TensorV_cache = TensorV;
    using GmemTiledCopyK_cache = GmemTiledCopyK;
    using GmemTiledCopyV_cache = GmemTiledCopyV;
    using MainloopDispatchPolicy = cutlass::sage::XeDefault<PipelineStages>;
    if constexpr (Causal) {
      using CollectiveMainloop =
          cutlass::fmha::collective::SPARSESAGEV1FwdMainloop<MainloopDispatchPolicy, Causal, false, CachedKV, false,
                                                             UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, TiledMMAQK,
                                                             TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                             TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                             GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;
      using CollectiveEpilogue =
          cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO,
                                                           GmemTiledCopyO>;
      using FMHAKernel = cutlass::fmha::kernel::XeSparseSageFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                      CollectiveEpilogue, Scheduler>;
      SageKernelRunner<FMHAKernel, false> runner;
      CUTLASS_CHECK(runner.run(options, hw_info));
    } else if constexpr (HasMask) {
      using CollectiveMainloop =
          cutlass::fmha::collective::SPARSESAGEV1FwdMainloop<MainloopDispatchPolicy, Causal, true, CachedKV, false,
                                                             UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, TiledMMAQK,
                                                             TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                             TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                             GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;
      using CollectiveEpilogue =
          cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO,
                                                           GmemTiledCopyO>;
      using FMHAKernel = cutlass::fmha::kernel::XeSparseSageFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                      CollectiveEpilogue, Scheduler>;
      SageKernelRunner<FMHAKernel, false> runner;
      CUTLASS_CHECK(runner.run(options, hw_info));
    } else {
      using CollectiveMainloop =
          cutlass::fmha::collective::SPARSESAGEV1FwdMainloop<MainloopDispatchPolicy, Causal, false, CachedKV, false,
                                                             UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, TiledMMAQK,
                                                             TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                             TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                             GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache>;
      using CollectiveEpilogue =
          cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO,
                                                           GmemTiledCopyO>;
      using FMHAKernel = cutlass::fmha::kernel::XeSparseSageFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                      CollectiveEpilogue, Scheduler>;
      SageKernelRunner<FMHAKernel, false> runner;
      CUTLASS_CHECK(runner.run(options, hw_info));
    }
    return 0;
  }

  template <bool HasMask, bool CachedKV = false>
  static int run(const Options& options) {
    if (options.use_paged_kv || options.varlen) {
      throw std::runtime_error("Sparse Sage does not support paged KV or varlen in v1");
    }
    if (options.block_K != nullptr || options.block_V != nullptr) {
      if (options.seq_len_kv_cache <= 0 || options.seq_len_qo != 1) {
        throw std::runtime_error("Sparse Sage only supports block_K/block_V for seq_len_q == 1 cached decode in v1");
      }
    } else if (options.seq_len_kv_cache > 0) {
      throw std::runtime_error("Sparse Sage cached decode requires block_K/block_V cache tensors");
    }
    if (options.lut == nullptr || options.valid_block_num == nullptr) {
      throw std::runtime_error("Sparse Sage requires lut and valid_block_num");
    }
    if (options.seq_len_kv_cache > 0) {
      throw std::runtime_error("Sparse Sage cached decode is not supported by the split sparse kernel path in v1");
    }
    return run<HasMask, CachedKV, SparseTileScheduler>(options);
  }
};

// Independent native-precision sparse path built on the dense SDPA mainloop
// (SPARSESDPAFwdMainloop). Unlike SparseSageConfig it does not dequantize INT8
// Q/K: Q/K/V are bf16/fp16 and the softmax applies `params.scale` directly.
template <bool Causal, typename TileShapeQK, typename TileShapePV, typename TileShapeOutput,
          typename SubgroupLayoutQK, typename SubgroupLayoutPV_, int PipelineStages, bool persistent,
          typename ElementQ = bfloat16_t, typename ElementK = bfloat16_t, typename ElementV = bfloat16_t,
          typename ElementO = ElementQ, typename MMAOperation_ = void,
          typename StrideQ = Stride<int, _1, int, int>, typename StrideK = Stride<int, _1, int, int>,
          typename StrideV = Stride<_1, int, int, int>, typename StrideO = Stride<int, _1, int, int>,
          typename GmemTiledCopyQ = void, typename GmemTiledCopyK = void, typename GmemTiledCopyV = void,
          typename GmemTiledCopyO = void>
struct SparseSDPAConfig {
  static constexpr int SGTileQ = get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  // Native-precision Q*K MMA: bf16 -> float/bf16 DPAS, fp16 -> float/half DPAS.
  using MMAOperation = cute::conditional_t<
      is_void_v<MMAOperation_>,
      typename cute::conditional_t<
          cute::is_same_v<ElementQ, cutlass::float_e5m2_t> || cute::is_same_v<ElementQ, cutlass::float_e4m3_t>,
          XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, half_t>,
          XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>>,
      MMAOperation_>;
  using MMAOperationPV = cute::conditional_t<is_void_v<MMAOperation_>,
                                             XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementO>, MMAOperation_>;
  using SubgroupLayoutPV =
      cute::conditional_t<is_void_v<SubgroupLayoutPV_>,
                decltype(sparse_collective::get_sg_layout_pv(SubgroupLayoutQK{})), SubgroupLayoutPV_>;

  template <bool HasMask, bool CachedKV, class Scheduler, bool CacheQuery = false>
  static int run(const Options& options) {
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);
    using ProblemShapeType = cutlass::fmha::kernel::SparseSageProblemShape<false>;
    using TiledMMAQK = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<TileShapeQK>, SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV =
        typename TiledMMAHelper<MMA_Atom<MMAOperationPV>, Layout<TileShapePV>, SubgroupLayoutPV>::TiledMMA;
    static_assert(get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
                  "Output tile and P*V tile have different sizes in Q dimension");
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});
    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(make_gmem_ptr(&val), make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };
    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));
    using TensorK_cache = TensorK;
    using TensorV_cache = TensorV;
    using GmemTiledCopyK_cache = GmemTiledCopyK;
    using GmemTiledCopyV_cache = GmemTiledCopyV;
    using MainloopDispatchPolicy = cutlass::sdpa::XeDefault<PipelineStages>;
    if constexpr (Causal) {
      using CollectiveMainloop =
          cutlass::fmha::collective::SPARSESDPAFwdMainloop<MainloopDispatchPolicy, true, false, CachedKV, false,
                                                          TiledMMAQK, TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                          TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                          GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache,
                                                          CacheQuery>;
      using CollectiveEpilogue =
          cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO,
                                                           GmemTiledCopyO>;
      using FMHAKernel = cutlass::fmha::kernel::XeSparseSageFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                      CollectiveEpilogue, Scheduler>;
      SageKernelRunner<FMHAKernel, false> runner;
      CUTLASS_CHECK(runner.run(options, hw_info));
    } else if constexpr (HasMask) {
      using CollectiveMainloop =
          cutlass::fmha::collective::SPARSESDPAFwdMainloop<MainloopDispatchPolicy, false, true, CachedKV, false,
                                                          TiledMMAQK, TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                          TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                          GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache,
                                                          CacheQuery>;
      using CollectiveEpilogue =
          cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO,
                                                           GmemTiledCopyO>;
      using FMHAKernel = cutlass::fmha::kernel::XeSparseSageFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                      CollectiveEpilogue, Scheduler>;
      SageKernelRunner<FMHAKernel, false> runner;
      CUTLASS_CHECK(runner.run(options, hw_info));
    } else {
      using CollectiveMainloop =
          cutlass::fmha::collective::SPARSESDPAFwdMainloop<MainloopDispatchPolicy, false, false, CachedKV, false,
                                                          TiledMMAQK, TiledMMAPV, VTiles, TensorQ, TensorK, TensorV,
                                                          TensorK_cache, TensorV_cache, GmemTiledCopyQ, GmemTiledCopyK,
                                                          GmemTiledCopyV, GmemTiledCopyK_cache, GmemTiledCopyV_cache,
                                                          CacheQuery>;
      using CollectiveEpilogue =
          cutlass::fmha::collective::SparseFMHAFwdEpilogue<CollectiveMainloop, TileShapeOutput, TensorO,
                                                           GmemTiledCopyO>;
      using FMHAKernel = cutlass::fmha::kernel::XeSparseSageFwdKernel<ProblemShapeType, CollectiveMainloop,
                                                                      CollectiveEpilogue, Scheduler>;
      SageKernelRunner<FMHAKernel, false> runner;
      CUTLASS_CHECK(runner.run(options, hw_info));
    }
    return 0;
  }

  template <bool HasMask, bool CachedKV = false, bool CacheQuery = false>
  static int run(const Options& options) {
    if (options.use_paged_kv || options.varlen) {
      throw std::runtime_error("Sparse SDPA does not support paged KV or varlen in v1");
    }
    if (options.block_K != nullptr || options.block_V != nullptr) {
      if (options.seq_len_kv_cache <= 0 || options.seq_len_qo != 1) {
        throw std::runtime_error("Sparse SDPA only supports block_K/block_V for seq_len_q == 1 cached decode in v1");
      }
    } else if (options.seq_len_kv_cache > 0) {
      throw std::runtime_error("Sparse SDPA cached decode requires block_K/block_V cache tensors");
    }
    if (options.lut == nullptr || options.valid_block_num == nullptr) {
      throw std::runtime_error("Sparse SDPA requires lut and valid_block_num");
    }
    if (options.seq_len_kv_cache > 0) {
      throw std::runtime_error("Sparse SDPA cached decode is not supported by the split sparse kernel path in v1");
    }
    return run<HasMask, CachedKV, SparseTileScheduler, CacheQuery>(options);
  }
};
#endif  // ARK_SDPA_ENABLE_SPARSE

// ========================================================================
// Prefill Kernel Launch
// ========================================================================

#if defined(ARK_SDPA_ENABLE_DENSE)
template <typename ElementQ, typename ElementK, typename ElementV, bool persistent = false>
inline int launch_prefill_kernel_128(Options const& options) {
  constexpr int PipelineStages = 2;
  constexpr int PipelineStages1 = 2;
  using ShapeQK = Shape<_256, _32, _32>;
  using ShapePV = Shape<_256, _32, _32>;
  using ShapeOut = Shape<_256, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  using ShapeQK1 = Shape<_256, _32, _32>;
  using ShapePV1 = Shape<_256, _32, _32>;
  using ShapeOut1 = Shape<_256, _128>;
  using SubgroupLayoutQK1 = Layout<Shape<_16, _1, _1>>;
  return options.is_causal ? FMHAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/false, ElementQ, ElementK, ElementV>::run(options)
                           : FMHAConfig<false, ShapeQK1, ShapePV1, ShapeOut1, SubgroupLayoutQK1, void, PipelineStages1,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options);
}

template <typename ElementQ, typename ElementK, typename ElementV, typename ElementO = ElementV, bool UseInt8PV = false,
          bool WriteBackInt8PV = true, bool ExecuteInt8PV = true>
inline int launch_sage_prefill_kernel_128(Options const& options) {
  constexpr int PipelineStages = 2;
  constexpr int PipelineStages1 = 2;
  using ShapeQK = Shape<_256, _64, _32>;
  using ShapePV = Shape<_256, _32, _64>;
  using ShapeOut = Shape<_256, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  using ShapeQK1 = Shape<_256, _64, _32>;
  using ShapePV1 = Shape<_256, _32, _64>;
  using ShapeOut1 = Shape<_256, _128>;
  using SubgroupLayoutQK1 = Layout<Shape<_16, _1, _1>>;
  return options.is_causal ? SageConfig<true, UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, ShapeQK, ShapePV, ShapeOut,
                                        SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/false, ElementQ, ElementK, ElementV, ElementO>::run(options)
                           : SageConfig<false, UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, ShapeQK1, ShapePV1,
                                        ShapeOut1, SubgroupLayoutQK1, void, PipelineStages1,
                                        /*persistent=*/false, ElementQ, ElementK, ElementV, ElementO>::run(options);
}

template <typename ElementQ, typename ElementK, typename ElementV, typename ElementO = ElementV, bool UseInt8PV = false,
          bool WriteBackInt8PV = true, bool ExecuteInt8PV = true>
inline int launch_sage_prefill_kernel_64(Options const& options) {
  constexpr int PipelineStages = 2;
  constexpr int PipelineStages1 = 2;
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  using SubgroupLayoutPV = void;
  return options.is_causal
             ? SageConfig<true, UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, ShapeQK, ShapePV, ShapeOut,
                          SubgroupLayoutQK, SubgroupLayoutPV, PipelineStages,
                          /*persistent=*/false, ElementQ, ElementK, ElementV, ElementO>::run(options)
             : SageConfig<false, UseInt8PV, WriteBackInt8PV, ExecuteInt8PV, ShapeQK, ShapePV, ShapeOut,
                          SubgroupLayoutQK, SubgroupLayoutPV, PipelineStages1,
                          /*persistent=*/false, ElementQ, ElementK, ElementV, ElementO>::run(options);
}
#endif  // ARK_SDPA_ENABLE_DENSE

#if defined(ARK_SDPA_ENABLE_SPARSE)
template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sage_prefill_kernel_128(Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_256, _64, _32>;
  using ShapePV = Shape<_256, _32, _64>;
  using ShapeOut = Shape<_256, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  using ShapeQK1 = Shape<_256, _64, _32>;
  using ShapePV1 = Shape<_256, _32, _64>;
  using ShapeOut1 = Shape<_256, _128>;
  using SubgroupLayoutQK1 = Layout<Shape<_16, _1, _1>>;
  if constexpr (Causal) {
    return SparseSageConfig<true, false, true, true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                            PipelineStages, false, ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(
        options);
  } else {
    return SparseSageConfig<false, false, true, true, ShapeQK1, ShapePV1, ShapeOut1, SubgroupLayoutQK1, void,
                            PipelineStages, false, ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(
        options);
  }
}

template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sage_prefill_kernel_128_qtile128(Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _128>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  using ShapeQK1 = Shape<_128, _64, _32>;
  using ShapePV1 = Shape<_128, _32, _64>;
  using ShapeOut1 = Shape<_128, _128>;
  using SubgroupLayoutQK1 = Layout<Shape<_8, _1, _1>>;
  if constexpr (Causal) {
    return SparseSageConfig<true, false, true, true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                            PipelineStages, false, ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(
        options);
  } else {
    return SparseSageConfig<false, false, true, true, ShapeQK1, ShapePV1, ShapeOut1, SubgroupLayoutQK1, void,
                            PipelineStages, false, ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(
        options);
  }
}

template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sage_prefill_kernel_128_qtile64(Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_64, _64, _32>;
  using ShapePV = Shape<_64, _32, _64>;
  using ShapeOut = Shape<_64, _128>;
  using SubgroupLayoutQK = Layout<Shape<_4, _1, _1>>;
  using ShapeQK1 = Shape<_64, _64, _32>;
  using ShapePV1 = Shape<_64, _32, _64>;
  using ShapeOut1 = Shape<_64, _128>;
  using SubgroupLayoutQK1 = Layout<Shape<_4, _1, _1>>;
  if constexpr (Causal) {
    return SparseSageConfig<true, false, true, true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void,
                            PipelineStages, false, ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(
        options);
  } else {
    return SparseSageConfig<false, false, true, true, ShapeQK1, ShapePV1, ShapeOut1, SubgroupLayoutQK1, void,
                            PipelineStages, false, ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(
        options);
  }
}

template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sage_prefill_kernel_64(Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  using SubgroupLayoutPV = void;
  if constexpr (Causal) {
    return SparseSageConfig<true, false, true, true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                            SubgroupLayoutPV, PipelineStages, false, ElementQ, ElementK, ElementV,
                            ElementO>::template run<HasMask>(options);
  } else {
    return SparseSageConfig<false, false, true, true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK,
                            SubgroupLayoutPV, PipelineStages, false, ElementQ, ElementK, ElementV,
                            ElementO>::template run<HasMask>(options);
  }
}

template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sdpa_prefill_kernel_128(Options const& options) {
  constexpr int PipelineStages = 1;
  using ShapeQK = Shape<_256, _32, _32>;
  using ShapePV = Shape<_256, _32, _32>;
  using ShapeOut = Shape<_256, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  using ShapeQK1 = Shape<_256, _32, _32>;
  using ShapePV1 = Shape<_256, _32, _32>;
  using ShapeOut1 = Shape<_256, _128>;
  using SubgroupLayoutQK1 = Layout<Shape<_16, _1, _1>>;
  if constexpr (Causal) {
    return SparseSDPAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, false, ElementQ,
                            ElementK, ElementV, ElementO>::template run<HasMask>(options);
  } else {
    return SparseSDPAConfig<false, ShapeQK1, ShapePV1, ShapeOut1, SubgroupLayoutQK1, void, PipelineStages, false,
                            ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(options);
  }
}

template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sdpa_prefill_kernel_128_qtile64(Options const& options) {
  constexpr int PipelineStages = 1;
  using ShapeQK = Shape<_64, _64, _32>;
  using ShapePV = Shape<_64, _32, _64>;
  using ShapeOut = Shape<_64, _128>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  using ShapeQK1 = Shape<_64, _64, _32>;
  using ShapePV1 = Shape<_64, _32, _64>;
  using ShapeOut1 = Shape<_64, _128>;
  using SubgroupLayoutQK1 = Layout<Shape<_8, _1, _1>>;
  if constexpr (Causal) {
    return SparseSDPAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, false, ElementQ,
                            ElementK, ElementV, ElementO>::template run<HasMask>(options);
  } else {
    return SparseSDPAConfig<false, ShapeQK1, ShapePV1, ShapeOut1, SubgroupLayoutQK1, void, PipelineStages, false,
                            ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(options);
  }
}

template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sdpa_prefill_kernel_128_qtile128(Options const& options) {
  constexpr int PipelineStages = 1;
  if constexpr (!Causal && !HasMask && cute::is_same_v<ElementQ, bfloat16_t>) {
    if (options.sparse_q_block_size == 128) {
      using ShapeQK = Shape<_128, _64, _32>;
      using ShapePV = Shape<_128, _32, _64>;
      using ShapeOut = Shape<_128, _128>;
      using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
      return SparseSDPAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, false,
                              ElementQ, ElementK, ElementV, ElementO>::template run<false, false, true>(options);
    }
  }
  using ShapeQK = Shape<_128, _32, _32>;
  using ShapePV = Shape<_128, _32, _32>;
  using ShapeOut = Shape<_128, _128>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  if constexpr (Causal) {
    return SparseSDPAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, false, ElementQ,
                            ElementK, ElementV, ElementO>::template run<HasMask>(options);
  } else {
    return SparseSDPAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, false,
                            ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(options);
  }
}

template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sdpa_prefill_kernel_128_qtile512(Options const& options) {
  constexpr int PipelineStages = 1;
  using ShapeQK = Shape<_512, _32, _32>;
  using ShapePV = Shape<_512, _32, _32>;
  using ShapeOut = Shape<_512, _128>;
  using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
  if constexpr (Causal) {
    return SparseSDPAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, false, ElementQ,
                            ElementK, ElementV, ElementO>::template run<HasMask>(options);
  } else {
    return SparseSDPAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages, false,
                            ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(options);
  }
}

template <bool Causal, bool HasMask, typename ElementQ, typename ElementK, typename ElementV,
          typename ElementO = ElementV>
inline int launch_sparse_sdpa_prefill_kernel_64(Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _64>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  using SubgroupLayoutPV = void;
  if constexpr (Causal) {
    return SparseSDPAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, SubgroupLayoutPV, PipelineStages,
                            false, ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(options);
  } else {
    return SparseSDPAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, SubgroupLayoutPV, PipelineStages,
                            false, ElementQ, ElementK, ElementV, ElementO>::template run<HasMask>(options);
  }
}
#endif  // ARK_SDPA_ENABLE_SPARSE

#if defined(ARK_SDPA_ENABLE_DENSE)
template <typename ElementQ, typename ElementK, typename ElementV, bool persistent = false>
inline int launch_prefill_kernel_64(Options const& options) {
  constexpr int PipelineStages = 1;
  using ShapeQK = Shape<_256, _64, _32>;
  using ShapePV = Shape<_256, _32, _64>;
  using ShapeOut = Shape<_256, _64>;
  using SubgroupLayoutQK = Layout<Shape<_16, _1, _1>>;
  using ShapeQK1 = Shape<_128, _64, _32>;
  using ShapePV1 = Shape<_128, _32, _64>;
  using ShapeOut1 = Shape<_128, _64>;
  using SubgroupLayoutQK1 = Layout<Shape<_8, _1, _1>>;
  return options.is_causal ? FMHAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/false, ElementQ, ElementK, ElementV>::run(options)
                           : FMHAConfig<false, ShapeQK1, ShapePV1, ShapeOut1, SubgroupLayoutQK1, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options);
}

template <typename ElementQ, typename ElementK, typename ElementV, bool persistent = false>
inline int launch_prefill_kernel_192(Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_256, _64, _32>;
  using ShapePV = Shape<_256, _32, _64>;
  using ShapeOut = Shape<_256, _192>;
  using SubgroupLayoutQK = Layout<Shape<_32, _1, _1>>;
  return options.is_causal ? FMHAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/false, ElementQ, ElementK, ElementV>::run(options)
                           : FMHAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options);
}

template <typename ElementQ, typename ElementK, typename ElementV, bool persistent = false>
inline int launch_prefill_kernel_96(Options const& options) {
  constexpr int PipelineStages = 2;
  using ShapeQK = Shape<_128, _64, _32>;
  using ShapePV = Shape<_128, _32, _64>;
  using ShapeOut = Shape<_128, _96>;
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
  return options.is_causal ? FMHAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/false, ElementQ, ElementK, ElementV>::run(options)
                           : FMHAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options);
}

template <typename ElementQ, typename ElementK, typename ElementV, bool persistent = false>
inline int launch_decode_kernel_128(Options const& options) {
  constexpr int PipelineStages = 1;
  using NUM_SG = std::conditional_t<persistent, _16, _8>;
  using KV_TILE_SIZE = std::conditional_t<persistent, _256, _512>;
  using ShapeQK = Shape<_1, KV_TILE_SIZE, _64>;
  using ShapePV = Shape<_1, _32, KV_TILE_SIZE>;
  using ShapeOut = Shape<_1, _128>;
  using SubgroupLayoutQK = Layout<Shape<_1, NUM_SG, _1>>;
  return options.is_causal ? FMHAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options)
                           : FMHAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options);
}

template <typename ElementQ, typename ElementK, typename ElementV, bool persistent = false>
inline int launch_decode_kernel_64(Options const& options) {
  constexpr int PipelineStages = 1;
  using NUM_SG = std::conditional_t<persistent, _16, _8>;
  using KV_TILE_SIZE = std::conditional_t<persistent, _256, _512>;
  using ShapeQK = Shape<_1, KV_TILE_SIZE, _64>;
  using ShapePV = Shape<_1, _32, KV_TILE_SIZE>;
  using ShapeOut = Shape<_1, _64>;
  using SubgroupLayoutQK = Layout<Shape<_1, NUM_SG, _1>>;
  return options.is_causal ? FMHAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options)
                           : FMHAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options);
}

template <typename ElementQ, typename ElementK, typename ElementV, bool persistent = false>
inline int launch_decode_kernel_96(Options const& options) {
  constexpr int PipelineStages = 1;
  using NUM_SG = std::conditional_t<persistent, _16, _8>;
  using KV_TILE_SIZE = std::conditional_t<persistent, _256, _512>;
  using ShapeQK = Shape<_1, KV_TILE_SIZE, _64>;
  using ShapePV = Shape<_1, _32, KV_TILE_SIZE>;
  using ShapeOut = Shape<_1, _96>;
  using SubgroupLayoutQK = Layout<Shape<_1, NUM_SG, _1>>;
  return options.is_causal ? FMHAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options)
                           : FMHAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options);
}

template <typename ElementQ, typename ElementK, typename ElementV, bool persistent = false>
inline int launch_decode_kernel_192(Options const& options) {
  constexpr int PipelineStages = 1;
  using NUM_SG = std::conditional_t<persistent, _16, _8>;
  using KV_TILE_SIZE = std::conditional_t<persistent, _256, _512>;
  using ShapeQK = Shape<_1, KV_TILE_SIZE, _64>;
  using ShapePV = Shape<_1, _32, KV_TILE_SIZE>;
  using ShapeOut = Shape<_1, _192>;
  using SubgroupLayoutQK = Layout<Shape<_1, NUM_SG, _1>>;
  return options.is_causal ? FMHAConfig<true, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options)
                           : FMHAConfig<false, ShapeQK, ShapePV, ShapeOut, SubgroupLayoutQK, void, PipelineStages,
                                        /*persistent=*/persistent, ElementQ, ElementK, ElementV>::run(options);
}
#endif  // ARK_SDPA_ENABLE_DENSE

}  // namespace sparse_detail
#endif  // ARK_SYCL_TLA

}  // namespace ark
