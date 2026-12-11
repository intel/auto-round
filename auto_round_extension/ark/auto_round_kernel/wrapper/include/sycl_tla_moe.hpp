// SYCL-TLA MOE GEMM Wrapper
// Based on sycl-tla/examples/12_bmg_moe_gemm_cute_interface
//
// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: MIT

#pragma once

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#ifdef ARK_XPU
#include <sycl/sycl.hpp>
#endif

#if defined(ARK_SYCL_TLA)

#include <type_traits>

#include "cutlass/util/device_memory.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/util/sycl_event_manager.hpp"

// CUTLASS-SYCL/CuTe compat layer
#include "cute/util/compat.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "cute/tensor.hpp"

#include "cutlass/kernel_hardware_info.h"
#include "cutlass/platform/platform.h"

// MOE kernel headers from sycl-tla example 12
#include "moe_grouped_gemm.hpp"
#include "moe_tile_scheduler.hpp"

#pragma clang diagnostic ignored "-Wpass-failed"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

#endif  // ARK_SYCL_TLA

#include "sycl_tla_common.hpp"
#include "sycl_tla_moe_gemm_helpers.hpp"

namespace ark {

#if defined(ARK_SYCL_TLA)

namespace moe_detail {

using namespace cute;
using namespace MoE;

using moe_gemm_detail::TilePolicy;

// Helper to choose TiledMMA for a given work-group tile / sub-group layout.
//
// The MMA atom (``XE_DPAS_TT<8, float, ...>``) is fixed; only the work-group
// tile (``WGTile``) and the sub-group tiling (``SGLayout``) vary between tile
// policies. Because every bf16/fp16 policy below keeps the same number of
// sub-group rows in M (8) the per-sub-group tile stays 32x64x32, so the same
// 2D block copy atoms remain valid across all of them.
template <class WGTile, class SGLayout, class TA, class TB>
auto choose_tiled_mma() {
  using TA_non_CV = cutlass::platform::remove_cv_t<TA>;
  using TB_non_CV = cutlass::platform::remove_cv_t<TB>;
  auto op = XE_DPAS_TT<8, float, TA_non_CV, TB_non_CV>{};

  using MMA = typename TiledMMAHelper<MMA_Atom<decltype(op)>, Layout<WGTile>, SGLayout>::TiledMMA;

  return MMA{};
}

// Unique kernel name tag. The tile policy (WGTile / SGLayout) is part of the
// tag so each policy specialization produces a distinct SYCL kernel name.
template <typename EA, typename EB, typename ED, char layoutA, char layoutB, class WGTile, class SGLayout>
class MoEGemmKernel;

// MOE GEMM launcher template
template <char layoutA, char layoutB, class WGTile, class SGLayout, typename ElementA, typename ElementB,
          typename ElementS, typename ElementD>
void moe_gemm_launcher(sycl::queue* q, const ElementA* activations, const ElementB* weights, const ElementS* scales,
                       ElementD* outputs, const int gemm_n, const int gemm_k, int* num_rows_per_expert_device,
                       const int num_experts) {
  auto device = q->get_device();
  namespace device_info = sycl::ext::intel::info::device;
  int sm_count = static_cast<int>(device.get_info<device_info::gpu_slices>() *
                                  device.get_info<device_info::gpu_subslices_per_slice>());
  cutlass::KernelHardwareInfo hw_info{0, sm_count};

  auto dummy_problem_shape = cute::Shape<int, int, int>{1, gemm_k, gemm_n};
  auto dummy_group_problem_shape =
      cutlass::gemm::GroupProblemShape<Shape<int, int, int>>{1, &dummy_problem_shape, nullptr};

  using TileShape = WGTile;
  using ClusterShape = Shape<_1, _1, _1>;

  auto scheduler_params = PersistentTileSchedulerXeMoE<ProblemShape>::to_underlying_arguments(
      dummy_group_problem_shape, TileShape{}, ClusterShape{}, hw_info,
      PersistentTileSchedulerXeMoE<ProblemShape>::Arguments{1, RasterOrderOptions::AlongN});

  auto group_distribution = PersistentTileSchedulerXeMoE<ProblemShape>::get_grid_shape(
      scheduler_params, dummy_group_problem_shape, TileShape{}, ClusterShape{}, hw_info,
      PersistentTileSchedulerXeMoE<ProblemShape>::Arguments{1, RasterOrderOptions::AlongN});

  auto mma = choose_tiled_mma<WGTile, SGLayout, ElementA, ElementB>();
  auto MaxThreadsPerWorkgroup = size(mma);
  dim3 local_range{static_cast<unsigned int>(MaxThreadsPerWorkgroup), 1, 1};

  sycl::range<3> local = {local_range.z, local_range.y, local_range.x};
  sycl::range<3> groups = {group_distribution.z, group_distribution.y, group_distribution.x};
  sycl::range<3> global = {local[0] * groups[0], local[1] * groups[1], local[2] * groups[2]};

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  syclex::properties kernel_props{syclex::sub_group_size<16>, intelex::grf_size<256>};

  auto event = q->parallel_for<MoEGemmKernel<ElementA, ElementB, ElementD, layoutA, layoutB, WGTile, SGLayout>>(
      sycl::nd_range<3>(global, local), kernel_props, [=](auto) {
        using RowMajor = cutlass::layout::RowMajor;
        using ColumnMajor = cutlass::layout::ColumnMajor;
        MoE::MoEGEMM<XE_LOAD_2D<16, 32, 32, 16>, XE_LOAD_2D_VNNI<16, 32, 16, 16>, XE_STORE_2D<16, 8, 32>, RowMajor,
                     ColumnMajor, RowMajor>(activations, weights, scales, outputs, mma, num_rows_per_expert_device,
                                            num_experts, gemm_n, gemm_k, scheduler_params);
      });
}

// Work-group tile / sub-group layout for each ``TilePolicy``.
//
// The policy is chosen on the host by
// ``moe_gemm_detail::select_tile_policy()`` (see
// ``sycl_tla_moe_gemm_helpers.hpp``) and passed here as a non-type template
// argument, so each translation unit instantiates exactly one policy. All
// three share the same per-sub-group tile (32x64x32), so the copy atoms in
// ``moe_gemm_launcher`` remain valid for every one of them.
template <TilePolicy Policy>
struct MoeGemmTileTraits;

template <>
struct MoeGemmTileTraits<TilePolicy::kN64> {
  using WGTile = Shape<_256, _64, _32>;
  using SGLayout = Layout<Shape<_8, _1, _1>, Stride<_1, _1, _0>>;
};

template <>
struct MoeGemmTileTraits<TilePolicy::kN128> {
  using WGTile = Shape<_256, _128, _32>;
  using SGLayout = Layout<Shape<_8, _2, _1>, Stride<_2, _1, _0>>;
};

template <>
struct MoeGemmTileTraits<TilePolicy::kN256> {
  using WGTile = Shape<_256, _256, _32>;
  using SGLayout = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>;
};

// Launch the grouped MoE GEMM with a single, statically selected tile policy.
template <typename Element, TilePolicy Policy>
void moe_gemm_dispatch(sycl::queue* q, const Element* activations, const Element* weights, const Element* scales,
                       Element* outputs, const int gemm_n, const int gemm_k, int* num_rows_per_expert_device,
                       const int num_experts) {
  using WGTile = typename MoeGemmTileTraits<Policy>::WGTile;
  using SGLayout = typename MoeGemmTileTraits<Policy>::SGLayout;

  moe_gemm_launcher<'R', 'R', WGTile, SGLayout, Element, Element, Element, Element>(
      q, activations, weights, scales, outputs, gemm_n, gemm_k, num_rows_per_expert_device, num_experts);
}

}  // namespace moe_detail

#endif  // ARK_SYCL_TLA

}  // namespace ark
