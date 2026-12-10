/***************************************************************************************************
 * Copyright (C) 2025 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include <sycl/sycl.hpp>
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/detail/layout.hpp"

#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"

// Fully qualified: this header lives in ARK's own include tree
// (wrapper/include/flash_attention_v2/collective/) and shadows the copy shipped
// by the fetched sycl-tla checkout, so the sibling-relative form would not
// resolve. See the LSE store in operator() for why this file is vendored.
#if __has_include("flash_attention_v2/utils/mha_copy_slm.hpp")
#include "flash_attention_v2/utils/mha_copy_slm.hpp"
#else
#include "flash_attention_v2/collective/copy_block_slm.hpp"
#endif

namespace cutlass::fmha::collective {

using namespace cute;

// ---------------------------------------------------------------------------
// ARK-local override of sycl-tla's FMHA fwd epilogue.
//
// Why this file is vendored:
//   The previous SYCL-TLA fork's LSE store mapped query rows incorrectly: it
//   derives the global row as blk_q * tile_q_size + sg_id * q_per_sg + i and
//   then reads the max/sum fragments with a per-lane index, so a whole group of
//   16 consecutive query rows ends up holding one value (the last row's) and
//   every other row's LSE is lost.  See issue #2556.
//
//   The LSE loop below follows the fixed upstream implementation (sycl-tla
//   commit 3098b72, "correct LSE epilogue indexing"): it uses the per-thread
//   partition of the global-coordinate tensor (tOgO), so each (q, v) element is
//   written by its single owner and only the v == 0 lane writes the row's LSE.
//
//   Local delta on top of that upstream fix: the LSE base offset uses
//   seq_len_qo_param (the configured maximum query length) for its batch and
//   head strides instead of this batch item's own query length. In the varlen
//   kernel these differ, and the caller allocates LSE as
//   [batch, Hq, max_seqlen_q] with a flat [total_q, Hq, D] Q buffer, so
//   stepping by the per-sequence length would write later sequences at the
//   wrong offsets.
//
// ARK's include_directories(wrapper/include) precedes the fetched sycl-tla
// tree, so this header shadows the upstream copy for SDPA and SAGE kernels.
// Keep the rest of this file in sync with the pinned upstream revision; remove
// it once the pin is bumped to a revision that carries both fixes.
// ---------------------------------------------------------------------------

template <class CollectiveMainloop, // Attention mainloop
          class TileShapeO_,        // Shape of output tile, may be larger than P*V GEMM
          class TensorO_,           // 2D slice of global output tensor
          class TiledCopyO_ = void> // Optional TiledCopy for loading O
class FMHAFwdEpilogue {

public:
  //
  // Type Aliases
  //
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D = decltype(TensorO_{}(append<rank_v<TensorO_>>(make_coord(_,_),0)));
  using ElementO = typename TensorO_::value_type;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;

  // Split k-reduced tiles between participating subgroups.
  // Assumption: the A tile is contiguous.
  using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));

  static auto reduce_sg_v_helper() {
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int<(v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg) : v_total_sg>{};
  }

  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout = decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));

  using SGTileShapeO = decltype(shape_div(take<0,2>(SGTileShapeA{}), shape(ReduceSGLayout{})));

  using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
    make_layout(select<1,0>(SGTileShapeO{}),
                Stride<E<1>, E<0>>{})
  ));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled(TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{});
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO = conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // LSE output configuration (optional, null = skip).
  struct Arguments {
    float* lse_ptr = nullptr;
    int seq_len_qo = 0;
    int num_heads_q = 0;
  };
  struct Params {
    float* lse_ptr = nullptr;
    int seq_len_qo = 0;
    int num_heads_q = 0;
  };

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe block load infrastructure.
  using AlignedSGTileA_Q = C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) * intel::sg_size>;

  struct SharedStorageNone {};
  struct SharedStorageReduceK {
    cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
    cute::array<ElementA,   AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data, a_max_data;
  };

  using SharedStorage = conditional_t<(ReduceK{} > _1{}), SharedStorageReduceK, SharedStorageNone>;

private:
  SharedStorage &shared;
  float* lse_ptr = nullptr;
  int num_heads_q_param = 0;
  int seq_len_qo_param = 0;

public:
  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    return {args.lse_ptr, args.seq_len_qo, args.num_heads_q};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  FMHAFwdEpilogue(Params const& params_, SharedStorage& shared_)
    : shared(shared_),
      lse_ptr(params_.lse_ptr),
      num_heads_q_param(params_.num_heads_q),
      seq_len_qo_param(params_.seq_len_qo) {}

  template <typename QVCoord>
  CUTLASS_DEVICE
  void
  operator()(TensorO2D const& O,        // Global O tensor: (q,v)
             FragA          & tArA,     // O accumulator:   (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragARow       & tA_sum,   // Softmax row-wise sum accumulator
             QVCoord          blk_qv,   // WG tile indices: (q,v)
             int              thr_id,   // Work-item ID
             int              head_q,   // Query-head index (for LSE output)
             int              idx_b) {  // Batch index (for LSE output)

    using namespace cute;
    using ElementA = typename FragA::element_type;

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Complete softmax, dividing out sums. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++)
      rA_sum(i) = ElementA(1) / rA_sum(i);

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());          // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);     // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Reorder tile and write out */
    reorder(rA, tOrO);
    copy(copy_o, tOrO, tOgO);

    /* ---- Write LSE output if requested ---- */
    if (lse_ptr) {
      /* The softmax uses exp2 throughout. LSE = max + log2(sum).
         After rA_sum inversion: log2(1/rA_sum) = log(1/rA_sum) * log2(e) */
      constexpr float kLog2e = 1.4426950408889634f;
      int total_q_global = size<0>(O.shape());
      /* In the varlen kernel, O spans a single sequence so total_q_global is
         only that sequence's length, but the caller allocates LSE as
         [batch, Hq, max_seqlen_q] and scatters rows into [b, h, q] slots by
         that padded stride. Use the configured maximum query length for the
         batch/head strides; keep total_q_global for the row-bound check. */
      int64_t lse_stride_qo = seq_len_qo_param > 0 ? seq_len_qo_param : total_q_global;
      int64_t lse_base = (int64_t)idx_b * (int64_t)num_heads_q_param * lse_stride_qo +
                         (int64_t)head_q * lse_stride_qo;
      /* The reduced O fragment (rA) is aligned with the per-thread partition of
         the global-coordinate tensor (tOgO): tOgO(i) == (q, v) global coordinate
         of rA(i) (the same tensor used by the O store).  Per-row max/sum are
         fetched with broadcast<0>, exactly as the O store does.  Each (q,v)
         element is owned by a single work-item, so writing only the v==0 element
         of each row writes every Q row exactly once. */
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); ++i) {
        if (get<1>(tOgO(i)) == 0) {
          int q_global = get<0>(tOgO(i));
          if (q_global < total_q_global) {
            ElementA lse_val = broadcast<0>(tA_max, rA, i) +
                               sycl::log(ElementA(1) / broadcast<0>(rA_sum, rA, i)) * kLog2e;
            lse_ptr[lse_base + q_global] = static_cast<float>(lse_val);
          }
        }
      }
    }
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow>
  CUTLASS_DEVICE
  decltype(auto)
  reduce_A(FragA        & tArA,     // O accumulator:   (q,v)
           FragARow     & tA_max,   // Softmax row-wise max accumulator
           FragARow     & tA_sum,   // Softmax row-wise sum accumulator
           int            thr_id) { // Work-item ID

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_sum, true);
    } else {
      /* Identify A tile ID and k block for this subgroup. */
      auto thr_vak = group<1,3>(TiledMMAPV{}.get_thr_layout_vmnk()).get_flat_coord(assert_uniform(thr_id));
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      /* Set up SLM tensors and partition A tiles among participating subgroups */
      auto shape_A     = append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{}/ReduceK{});
      auto shape_A_row = make_shape(get<0>(SGTileShapeO{}), shape(ReduceSGLayout{}), ReduceK{}, SGPerWG{}/ReduceK{});

      /* Physical layouts, with subtile modes broken out */
      auto sA_layout = group<2,4>(flat_divide(make_ordered_layout(shape_A, Step<_1,_0,_2,_3>{}), SGTileShapeO{}));
      auto sA_row_stride = make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}),
                                       AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with subtile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(append(SGTileShapeO{}, shape(ReduceSGLayout{})),
                                   append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto sA     = make_tensor(make_smem_ptr<ElementA>(&shared.a_data),     sA_layout);      // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(make_smem_ptr<ElementA>(&shared.a_max_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(make_smem_ptr<ElementA>(&shared.a_sum_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_,_,k_blk,a_tile));
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_,_,k_blk,a_tile));
      copy_block_r2s(tArA, sA(_,_,_,k_blk,a_tile), sA_coords);

      bool active = (k_blk      < size(ReduceSGLayout{}))
                 || (ReduceK{} == size(ReduceSGLayout{}));    // help compiler out

      /* Wait for maxima to be available, signal other data available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        /* Read A_max back from SLM and reduce. */
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_,k_blk,kr,a_tile), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int index = 0; index < rA_max.size(); ++index) {
            rA_max(index) = cute::max(rA_max(index), rA_kmax[kr](index));
          }
        }

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int index = 0; index < rA_max.size(); ++index) {
            rA_kmax[kr](index) = sycl::native::exp2(rA_kmax[kr](index) - rA_max(index));
          }
        }
      }

      /* Wait for A/A_sum data to be available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce. */
        clear(rA_sum);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_,k_blk,kr,a_tile), rA_sum_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum_read.size(); i++) {
            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
          }
        }

        clear(rA);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragA rA_read;
          copy_block_s2r(sA(_,_,k_blk,kr,a_tile), sA_coords(_,_,0), rA_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_read.size(); i++) {
            rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
          }
        }
      }
      return std::make_tuple(rA, rA_sum, active);
    }
  }
};


} // namespace cutlass::fmha::collective
