//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#pragma once
#include "utils.hpp"
#include "bestla/bestla.h"
#include "bestla/bestla_prologue_a.h"
#include "bestla/bestla_epilogue.h"
#include "bestla/bestla_gemm.h"
#include "bestla/bestla_gemm_kblock.h"
#include "bestla/bestla_device.h"
#include "bestla/bestla_numa.h"
#include "bestla/bestla_wrapper.h"

#ifndef _WIN32
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace bestla {
template <class GemmCore_T, template <class> class Wei_T>
using tLauncher_Fp_F32F32 = wrapper::gemm::LauncherBase<GemmCore_T, prologue_a::gemm::ShuffleActivationKBlockBaseF32,
                                                        Wei_T, epilogue::gemm::AccumulatorWriteBackFp32>;

template <class GemmCore_T, template <class> class Wei_T>
using tLauncher_Int8_F32F32 =
    wrapper::gemm::LauncherIntKBlock<GemmCore_T, prologue_a::gemm::ShuffleActivationKBlockQuantizeF32, Wei_T,
                                     epilogue::gemm::AccumulatorWriteBackFp32>;

using PcWriteBackF32 = epilogue::gemm::PcKBlockCompInt8Epilogue<epilogue::gemm::AccumulatorWriteBackFp32>;

template <class GemmCore_T, template <class> class Wei_T>
using tLauncher_Int8Pc_F32F32 =
    wrapper::gemm::LauncherBase<GemmCore_T, prologue_a::gemm::ShuffleActivationKBlockQuantizeF32, Wei_T,
                                PcWriteBackF32>;

using tAVX2 = gemm::SCoreRowNAvx2<24, 4>;
using tAVX2_VNNI = gemm::ICoreRowNAvx2vnni<24, 4>;
using tAVX_VNNI = gemm::ICoreRowNAvxvnni<24, 4>;
using tAVX512F = gemm::SCoreRowNAvx512f<48, 8>;
using tAVX512BW = gemm::ICoreRowNAvx512bw<48, 8>;
using tAVX512_VNNI = gemm::ICoreRowNAvx512vnni<48, 8>;
using tAMX_BF16 = gemm::HCoreRowNAmxbf16<64, 16>;
using tAMX_FP16 = gemm::HCoreRowNAmxfp16<64, 16>;
using tAVX512_BF16 = gemm::HCoreRowNAvx512bf16<48, 8>;
using tAVX512_FP16 = gemm::HCoreRowNAvx512fp16<96, 8>;
using tAMX_INT8_US = gemm::ICoreRowNAmxint8<64, 16>;
using tAMX_INT8_SS = gemm::ICoreRowNAmxint8SS<64, 16>;

using tAVX2_VNNI_KBlock = gemm::KblockGemmAvx2vnni<24, 2>;
using tAVX_VNNI_KBlock = gemm::KblockGemmAvxvnni<24, 2>;
using tAVX512BW_KBlock = gemm::KblockGemmAvx512bw<48, 4>;
using tAVX512_VNNI_KBlock = gemm::KblockGemmAvx512vnni<48, 4>;
using tAMX_INT8_US_KBlock = gemm::KblockGemmAmxint8<64, 16>;
using tAMX_INT8_SS_KBlock = gemm::KblockGemmAmxint8SS<64, 16>;

template <class GC_T>
using tWeiNInt = prologue_b::gemm::WeightKBlockNInteger<GC_T>;
template <class GC_T>
using tWeiNFloat = prologue_b::gemm::WeightKBlockNFloat<GC_T>;

template <class GC_T>
using tActKBaseF32 = prologue_a::gemm::ShuffleActivationKBlockBaseF32<GC_T>;

constexpr uint64_t Fp32Cores[] = {tAVX2::ID, tAVX512F::ID};
constexpr uint64_t Bf16Cores[] = {tAMX_BF16::ID, tAVX512_BF16::ID};
constexpr uint64_t Fp16Cores[] = {tAVX512_FP16::ID, tAMX_FP16::ID};
constexpr uint64_t Int8Cores[] = {tAVX2::ID,        tAVX_VNNI::ID,    tAVX2_VNNI_KBlock::ID, tAVX512BW_KBlock::ID,
                                  tAVX512_VNNI::ID, tAMX_INT8_US::ID, tAMX_INT8_SS::ID};
constexpr uint64_t FloatCores[] = {tAVX2::ID, tAVX512F::ID, tAMX_BF16::ID, tAVX512_FP16::ID, tAMX_FP16::ID};
constexpr uint64_t AllKBlockCores[] = {tAVX2::ID,
                                       tAVX512F::ID,
                                       tAMX_BF16::ID,
                                       tAMX_FP16::ID,
                                       tAVX512_FP16::ID,
                                       tAVX2_VNNI_KBlock::ID,
                                       tAVX_VNNI_KBlock::ID,
                                       tAVX512BW_KBlock::ID,
                                       tAVX512_VNNI_KBlock::ID,
                                       tAMX_INT8_US_KBlock::ID,
                                       tAMX_INT8_SS_KBlock::ID};

static inline bool can_comps8(ark::QuantParam* p) {
  if (p->asym && p->weight_type == BTLA_DTYPE::S8) return false;
  if (p->blocksize == -1 || p->blocksize == p->k) return true;
  if (p->blocksize % 4 == 0) return true;
  return false;
}

static inline uint64_t BTLAGemmCoreId(ark::QuantParam* p) {
  GetCPUDevice();
  using namespace bestla;
  if (!_cd->INTEL()) {
    return tAVX2::ID;
  }
  switch (p->compute_type) {
    case BTLA_DTYPE::EleBitsUndef:  // from low precision to high precision
      [[fallthrough]];
    case BTLA_DTYPE::S8:
      if (can_comps8(p)) {
        if (_cd->AMX_INT8()) {
          if (p->blocksize == -1) {
            return tAMX_INT8_SS::ID;
          } else if (p->blocksize % tAMX_INT8_SS_KBlock::KTILE == 0) {
            return tAMX_INT8_SS_KBlock::ID;
          }
        }
        if (_cd->AVX512_VNNI()) {
          if (p->blocksize == -1) {
            return tAVX512_VNNI::ID;
          } else if (p->blocksize % tAVX512_VNNI_KBlock::KTILE == 0) {
            return tAVX512_VNNI_KBlock::ID;
          }
        }
        if (_cd->AVX_VNNI()) {
          if (p->blocksize == -1) {
            return tAVX_VNNI::ID;
          } else if (p->blocksize % tAVX_VNNI_KBlock::KTILE == 0) {
            return tAVX_VNNI_KBlock::ID;
          }
        }
      }
      [[fallthrough]];
    case BTLA_DTYPE::F16:
      if (_cd->AMX_FP16() && (p->blocksize % tAMX_FP16::KTILE == 0)) {
        return tAMX_FP16::ID;
      }
      [[fallthrough]];
    case BTLA_DTYPE::BF16:
      if (_cd->AMX_BF16() && (p->blocksize % tAMX_BF16::KTILE == 0)) {
        return tAMX_BF16::ID;
      }
      [[fallthrough]];
    case BTLA_DTYPE::F32:
      if (_cd->AVX512F()) {
        return tAVX512F::ID;
      }
      if (_cd->AVX2()) {
        return tAVX2::ID;
      }
      [[fallthrough]];
    default:
      return 0;
  }
}

static inline uint64_t BTLAGemmCoreId(BTLA_DTYPE dt) {
  GetCPUDevice();
  using namespace bestla;
  if (!_cd->INTEL()) {
    return tAVX2::ID;
  }
  switch (dt) {
    case BTLA_DTYPE::EleBitsUndef:  // from low precision to high precision
      [[fallthrough]];
    case BTLA_DTYPE::S8:
      if (_cd->AMX_INT8()) {
        return tAMX_INT8_SS::ID;
      }
      if (_cd->AVX512_VNNI()) {
        return tAVX512_VNNI::ID;
      }
      if (_cd->AVX_VNNI()) {
        return tAVX_VNNI::ID;
      }
      [[fallthrough]];
    case BTLA_DTYPE::F16:
      if (_cd->AMX_FP16()) {
        return tAMX_FP16::ID;
      }
      [[fallthrough]];
    case BTLA_DTYPE::BF16:
      if (_cd->AMX_BF16()) {
        return tAMX_BF16::ID;
      }
      [[fallthrough]];
    case BTLA_DTYPE::F32:
      if (_cd->AVX512F()) {
        return tAVX512F::ID;
      }
      if (_cd->AVX2()) {
        return tAVX2::ID;
      }
      [[fallthrough]];
    default:
      return 0;
  }
}

template <class GC_T>
static inline size_t BTLAGemmPackBSizeT(const ark::QuantParam* p) {
  using ProB = bestla::prologue_b::gemm::WeightKBlockNInt<GC_T>;
  auto stor = ProB::create_storage(p->n, p->k, p->blocksize, p->weight_type, p->scale_type, p->asym);
  return stor.total_size();
}

static inline size_t BTLAGemmPackBSize(uint64_t coreID, const ark::QuantParam* p) {
  using namespace bestla;
  switch (coreID) {
    case tAMX_INT8_SS::ID:
      return BTLAGemmPackBSizeT<tAMX_INT8_SS>(p);
    case tAMX_INT8_SS_KBlock::ID:
      return BTLAGemmPackBSizeT<tAMX_INT8_SS_KBlock>(p);
    case tAVX512_VNNI::ID:
      return BTLAGemmPackBSizeT<tAVX512_VNNI>(p);
    case tAVX512_VNNI_KBlock::ID:
      return BTLAGemmPackBSizeT<tAVX512_VNNI_KBlock>(p);
    case tAVX_VNNI::ID:
      return BTLAGemmPackBSizeT<tAVX_VNNI>(p);
    case tAVX_VNNI_KBlock::ID:
      return BTLAGemmPackBSizeT<tAVX_VNNI_KBlock>(p);
    case tAMX_FP16::ID:
      return BTLAGemmPackBSizeT<tAMX_FP16>(p);
    case tAMX_BF16::ID:
      return BTLAGemmPackBSizeT<tAMX_BF16>(p);
    case tAVX512F::ID:
      return BTLAGemmPackBSizeT<tAVX512F>(p);
    case tAVX2::ID:
      return BTLAGemmPackBSizeT<tAVX2>(p);
    default:
      return 0;
  }
  return 0;
}

static inline BTLA_DTYPE BTLAGemmBaseDType(size_t N, size_t K, uint64_t coreID) {
  using namespace bestla;
  switch (coreID) {
    case tAMX_FP16::ID:
      return BTLA_DTYPE::F16;
    case tAMX_BF16::ID:
      return BTLA_DTYPE::BF16;
    case tAVX512F::ID:
    case tAVX2::ID:
      return BTLA_DTYPE::F32;
    default:
      break;
  }
  return BTLA_DTYPE::EleBitsUndef;
}

template <class GC_T>
static inline void BTLAGemmPackQBT(const int8_t* QB, const float* scales, const int8_t* zero_points, void* PackedBuf,
                                   const ark::QuantParam* p, void* ThreadPool) {
  using ProB = bestla::prologue_b::gemm::WeightKBlockNInt<GC_T>;
  auto stor = ProB::create_storage(p->n, p->k, p->blocksize, p->weight_type, p->scale_type, p->asym);
  auto wptr = (int8_t*)PackedBuf;
  auto data_ptr = stor.serialize(wptr);
  stor.set_buffers(data_ptr);
  auto thd = (bestla::parallel::IThreading*)ThreadPool;
  ProB::pack_qweight(p->n, p->k, QB, p->n, scales, zero_points, stor, thd);
}

template <class GC_T>
static inline void BTLAGemmUnpackQBT(storage::gemm::StorageWeightNInt* B, float* DQB, void* ThreadPool) {
  using ProB = bestla::prologue_b::gemm::WeightKBlockNInt<GC_T>;
  auto thd = (bestla::parallel::IThreading*)ThreadPool;

  ProB::unpack_weight(B->info_.n_, B->info_.k_, *B, DQB, B->info_.n_, thd);
}

static inline void BTLAGemmPackQB(void* PackedBuf, const int8_t* QB, const float* scales, const int8_t* zero_points,
                                  uint64_t coreID, const ark::QuantParam* p, void* ThreadPool) {
  using namespace bestla;
  switch (coreID) {
    case tAMX_INT8_SS::ID:
      return BTLAGemmPackQBT<tAMX_INT8_SS>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAMX_INT8_SS_KBlock::ID:
      return BTLAGemmPackQBT<tAMX_INT8_SS_KBlock>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAVX512_VNNI::ID:
      return BTLAGemmPackQBT<tAVX512_VNNI>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAVX512_VNNI_KBlock::ID:
      return BTLAGemmPackQBT<tAVX512_VNNI_KBlock>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAVX_VNNI::ID:
      return BTLAGemmPackQBT<tAVX_VNNI>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAVX_VNNI_KBlock::ID:
      return BTLAGemmPackQBT<tAVX_VNNI_KBlock>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAMX_BF16::ID:
      return BTLAGemmPackQBT<tAMX_BF16>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAMX_FP16::ID:
      return BTLAGemmPackQBT<tAMX_FP16>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAVX512F::ID:
      return BTLAGemmPackQBT<tAVX512F>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    case tAVX2::ID:
      return BTLAGemmPackQBT<tAVX2>(QB, scales, zero_points, PackedBuf, p, ThreadPool);
    default:
      break;
  }
}

/// Validate a deserialized StorageWeightNInt to guard against corrupted metadata.
/// Throws std::runtime_error if any field is inconsistent or out of bounds.
static inline void _validate_storage_weight(const storage::gemm::StorageWeightNInt& stor,
                                            size_t blob_count) {
  using namespace bestla;
  // --- dimension sanity --------------------------------------------------
  if (stor.info_.n_ <= 0) {
    throw std::runtime_error("Corrupt packed weight: n must be positive");
  }
  if (stor.info_.k_ <= 0) {
    throw std::runtime_error("Corrupt packed weight: k must be positive");
  }
  constexpr int MAX_DIM = 1 << 24;  // 16M — far beyond any realistic matrix
  if (stor.info_.n_ > MAX_DIM || stor.info_.k_ > MAX_DIM) {
    throw std::runtime_error("Corrupt packed weight: dimensions exceed sane maximum");
  }
  if (stor.info_.npad_ < stor.info_.n_) {
    throw std::runtime_error("Corrupt packed weight: npad < n");
  }
  if (stor.info_.kpad_ < stor.info_.k_) {
    throw std::runtime_error("Corrupt packed weight: kpad < k");
  }
  if (stor.info_.npad_ > MAX_DIM || stor.info_.kpad_ > MAX_DIM) {
    throw std::runtime_error("Corrupt packed weight: padded dimensions exceed sane maximum");
  }

  // --- block size ---------------------------------------------------------
  if (stor.block_ <= 0) {
    throw std::runtime_error("Corrupt packed weight: block size must be positive");
  }
  if (stor.block_ > stor.info_.k_) {
    throw std::runtime_error("Corrupt packed weight: block size > k");
  }
  int expected_nblk = (stor.info_.kpad_ + stor.block_ - 1) / stor.block_;
  if (stor.n_block_ != expected_nblk) {
    throw std::runtime_error("Corrupt packed weight: n_block inconsistent with kpad/block");
  }

  // --- layout -------------------------------------------------------------
  if (stor.info_.layout_ != storage::gemm::Layout::NPack) {
    throw std::runtime_error("Corrupt packed weight: expected NPack layout");
  }

  // --- buffer sizes against available data --------------------------------
  if (blob_count > 0) {
    // The serialised header sits at the start of the blob; data_ptr points
    // right after the header (offset = misc_size_ bytes from start).
    // After set_buffers the data occupies stor.buf_size_ bytes.
    auto off = stor.misc_size_;
    if (off + stor.buf_size_ > blob_count) {
      throw std::runtime_error("Corrupt packed weight: declared data size exceeds blob size (" +
                               std::to_string(off) + " + " + std::to_string(stor.buf_size_) + " > " +
                               std::to_string(blob_count) + ")");
    }
  }
}

// Forward declaration for the 4-arg overload used by the 3-arg compatibility wrapper.
static inline void BTLAGemmUnpack(void* B, float* DQB, void* ThreadPool, size_t blob_count);

static inline void BTLAGemmUnpack(void* B, float* DQB, void* ThreadPool) {
  BTLAGemmUnpack(B, DQB, ThreadPool, 0);
}

static inline void BTLAGemmUnpack(void* B, float* DQB, void* ThreadPool, size_t blob_count) {
  GetCPUDevice();
  using namespace bestla;
  auto prologue = storage::CollectionParser::parse_prologue_id(B);
  if (storage::CollectionParser::valid_prologue(prologue)) {
    if (prologue == BTLA_PROLOGUEB_IDS::WeightKBlockNInteger) {
      auto stor_ptr = (int8_t*)(B);
      storage::gemm::StorageWeightNInt stor;
      auto data_ptr = stor.deserialize(stor_ptr);
      // Validate deserialised metadata BEFORE calling set_buffers().
      _validate_storage_weight(stor, blob_count);
      stor.set_buffers(data_ptr);
      auto& id = stor.info_.core_id_;
      if (id == tAVX512_VNNI::ID) {
        BTLAGemmUnpackQBT<tAVX512_VNNI>(&stor, DQB, ThreadPool);
      } else if (id == tAVX512_VNNI_KBlock::ID) {
        BTLAGemmUnpackQBT<tAVX512_VNNI_KBlock>(&stor, DQB, ThreadPool);
      } else if (id == tAMX_INT8_SS::ID) {
        BTLAGemmUnpackQBT<tAMX_INT8_SS>(&stor, DQB, ThreadPool);
      } else if (id == tAMX_INT8_SS_KBlock::ID) {
        BTLAGemmUnpackQBT<tAMX_INT8_SS_KBlock>(&stor, DQB, ThreadPool);
      } else if (id == tAVX_VNNI::ID) {
        BTLAGemmUnpackQBT<tAVX_VNNI>(&stor, DQB, ThreadPool);
      } else if (id == tAVX_VNNI_KBlock::ID) {
        BTLAGemmUnpackQBT<tAVX_VNNI_KBlock>(&stor, DQB, ThreadPool);
      } else if (id == tAMX_BF16::ID) {
        BTLAGemmUnpackQBT<tAMX_BF16>(&stor, DQB, ThreadPool);
      } else if (id == tAMX_FP16::ID) {
        BTLAGemmUnpackQBT<tAMX_FP16>(&stor, DQB, ThreadPool);
      } else if (id == tAVX512F::ID) {
        BTLAGemmUnpackQBT<tAVX512F>(&stor, DQB, ThreadPool);
      } else if (id == tAVX2::ID) {
        BTLAGemmUnpackQBT<tAVX2>(&stor, DQB, ThreadPool);
      }
    }
  }
}

template <class GC_T, bool PC = false>
static inline void BTLAWOQGemmFp32S8ForwardT(storage::gemm::StorageWeightNInt* B, const float* A, float* C,
                                             const float* bias, int M, int N, int K, int lda, int ldc, void* ws_ptr,
                                             parallel::IThreading* ThreadPool) {
  if constexpr (PC) {
    using Parallel = parallel::gemm::SchedulerBase<GC_T>;
    using Launcher =
        wrapper::gemm::LauncherBaseV2<GC_T, prologue_a::gemm::ActivationF32KBlockQuantize,
                                      prologue_b::gemm::WeightKBlockNInt,
                                      epilogue::gemm::PcKBlockCompInt8Epilogue<epilogue::gemm::AlphaBetaProcessFp32>>;
    utils::GemmProblem gp(1, M, N, K, B->block_);
    float alpha = 1.f, beta = bias == nullptr ? 0.f : 1.f;
    auto storA = Launcher::PrologueA::createStorage(M, K, B->block_, B->corr_.zptr());
    auto wptr = (int8_t*)ws_ptr;
    storA.assign(wptr);
    typename Launcher::Param args{gp,
                                  {A, lda, &storA},
                                  {B},
                                  {{B->corr_.sptr(), B->corr_.sdtype_, storA.template SPtr<float>(),
                                    storA.template ZPtr<uint8_t>(), (int*)B->corr_.rptr(), nullptr, nullptr, K},
                                   {C, (float*)bias, ldc, 0, alpha, beta}}};
    // Decode A-quantize is tiny (m*k <= 16 KB at m<=MaxGemvM): dispatching it across
    // the whole pool costs ~8us/call vs ~1.7us on the caller thread — a barrier cost,
    // not the int math (probe bench_probe_woq_overhead: QUANT_POOL 8.0us vs QUANT_SGL
    // 1.7us). So quantize single-threaded for decode, then GemmRun (no per-thread A
    // prologue); prefill (large M) keeps GemmRunWithA where pooling pays off.
    if (M <= Launcher::GEMVWrapper::MaxGemvM) {
      static parallel::SingleThread single;
      Launcher::PrologueA::quantize(args.paramA, M, K, &single);
      parallel::GemmRun<Parallel, Launcher>(args, ThreadPool);
    } else {
      parallel::GemmRunWithA<Parallel, Launcher>(args, ThreadPool);
    }
  } else {
    using Parallel = parallel::gemm::SchedulerIntKBlock<GC_T>;
    using Launcher =
        wrapper::gemm::LauncherIntKBlockV2<GC_T, prologue_a::gemm::ActivationF32KBlockQuantize,
                                           prologue_b::gemm::WeightKBlockNInt, epilogue::gemm::AlphaBetaProcessFp32>;
    utils::GemmProblem gp(1, M, N, K, B->block_);
    float alpha = 1.f, beta = bias == nullptr ? 0.f : 1.f;
    auto storA = Launcher::PrologueA::createStorage(M, K, B->block_, B->corr_.zptr());
    auto wptr = (int8_t*)ws_ptr;
    storA.assign(wptr);
    typename Launcher::Param args{gp, {A, lda, &storA}, {B}, {C, (float*)bias, ldc, 0, alpha, beta}};
    if (M <= Launcher::GEMVWrapper::MaxGemvM) {
      static parallel::SingleThread single;
      Launcher::PrologueA::quantize(args.paramA, M, K, &single);
      parallel::GemmRun<Parallel, Launcher>(args, ThreadPool);
    } else {
      parallel::GemmRunWithA<Parallel, Launcher>(args, ThreadPool);
    }
  }
}

template <class GC_T>
static inline void BTLAWOQGemmFp32ForwardT(storage::gemm::StorageWeightNInt* B, const float* A, float* C,
                                           const float* bias, int M, int N, int K, int lda, int ldc, void* ws_ptr,
                                           parallel::IThreading* ThreadPool) {
  using Parallel = parallel::gemm::SchedulerBase<GC_T>;
  using Launcher =
      wrapper::gemm::LauncherBaseV2<GC_T, prologue_a::gemm::ActivationConverterFp32, prologue_b::gemm::WeightKBlockNInt,
                                    epilogue::gemm::AlphaBetaProcessFp32>;
  utils::GemmProblem gp(1, M, N, K, B->block_);
  float alpha = 1.f, beta = bias == nullptr ? 0.f : 1.f;
  typename Launcher::Param args{gp, {A, lda}, {B}, {C, (float*)bias, ldc, 0, alpha, beta}};
  parallel::GemmRun<Parallel, Launcher>(args, ThreadPool);
}

template <class GC_T>
static inline void BTLAGemmNPackBForwardT(void* wsptr, const void* A, const void* B, float* C, const float* bias, int M,
                                          int N, int K, parallel::IThreading* ThreadPool) {
  using Parallel = parallel::gemm::SchedulerBase<GC_T>;
  using Launcher = wrapper::gemm::LauncherBaseV2<GC_T, prologue_a::gemm::ActivationBase, prologue_b::gemm::WeightNPack,
                                                 epilogue::gemm::AlphaBetaProcessFp32>;
  using ProB = bestla::prologue_b::gemm::WeightNPack<GC_T>;
  auto stor = ProB::create_storage(N, K);
  auto wptr = (int8_t*)wsptr;
  auto data_ptr = stor.serialize(wptr);
  stor.set_buffers(data_ptr);
  auto thd = (bestla::parallel::IThreading*)ThreadPool;
  storage::gemm::StorageWeight raw;
  raw.set_nt_data(N, K, N, utils::bestla_dtype<typename GC_T::BType>, (void*)B);
  ProB::convert(raw, stor, thd);
  utils::GemmProblem gp(1, M, N, K);
  float alpha = 1.f, beta = bias == nullptr ? 0.f : 1.f;
  typename Launcher::Param args{gp, {(typename GC_T::AType*)A, K}, {0, 0, &stor}, {C, (float*)bias, N, 0, alpha, beta}};
  parallel::GemmRun<Parallel, Launcher>(args, ThreadPool);
}

static inline void BTLAGemmNPackBForward(BTLA_DTYPE dt, const void* A, const void* B, float* C, const float* bias,
                                         int M, int N, int K, int lda, int ldc, void* wsptr,
                                         parallel::IThreading* ThreadPool) {
  auto id = BTLAGemmCoreId(dt);
  if (id == tAMX_BF16::ID) {
    BTLAGemmNPackBForwardT<tAMX_BF16>(wsptr, A, B, C, bias, M, N, K, ThreadPool);
  } else if (id == tAMX_FP16::ID) {
    BTLAGemmNPackBForwardT<tAMX_FP16>(wsptr, A, B, C, bias, M, N, K, ThreadPool);
  } else if (id == tAVX512F::ID) {
    BTLAGemmNPackBForwardT<tAVX512F>(wsptr, A, B, C, bias, M, N, K, ThreadPool);
  } else if (id == tAVX2::ID) {
    BTLAGemmNPackBForwardT<tAVX2>(wsptr, A, B, C, bias, M, N, K, ThreadPool);
  }
}

static inline size_t BTLAGemmNPackBSize(int N, int K, BTLA_DTYPE dt) {
  auto id = BTLAGemmCoreId(dt);
  if (id == tAMX_BF16::ID) {
    using ProB = prologue_b::gemm::WeightNPack<tAMX_BF16>;
    auto stor = ProB::create_storage(N, K);
    return stor.total_size();
  } else if (id == tAMX_FP16::ID) {
    using ProB = prologue_b::gemm::WeightNPack<tAMX_FP16>;
    auto stor = ProB::create_storage(N, K);
    return stor.total_size();
  } else if (id == tAVX512F::ID) {
    using ProB = prologue_b::gemm::WeightNPack<tAVX512F>;
    auto stor = ProB::create_storage(N, K);
    return stor.total_size();
  } else if (id == tAVX2::ID) {
    using ProB = prologue_b::gemm::WeightNPack<tAVX2>;
    auto stor = ProB::create_storage(N, K);
    return stor.total_size();
  }
  return 0;
}

static inline size_t BTLAWOQGemmForwardWorkspace(void* B, int M, int N, int K, int lda, int ldc,
                                                size_t blob_count = 0) {
  GetCPUDevice();
  using namespace bestla;
  auto prologue = storage::CollectionParser::parse_prologue_id(B);
  if (storage::CollectionParser::valid_prologue(prologue)) {
    if (prologue == BTLA_PROLOGUEB_IDS::WeightKBlockNInteger) {
      storage::gemm::StorageWeightNInt stor;
      auto stor_ptr = (int8_t*)(B);
      auto data_ptr = stor.deserialize(stor_ptr);
      _validate_storage_weight(stor, blob_count);
      stor.set_buffers(data_ptr);
      auto& id = stor.info_.core_id_;
      if (id == tAVX512_VNNI_KBlock::ID) {
        auto storA = prologue_a::gemm::ActivationF32KBlockQuantize<tAVX512_VNNI_KBlock>::createStorage(
            M, K, stor.block_, stor.corr_.zptr());
        return storA.mSize;
      } else if (id == tAVX512_VNNI::ID) {
        auto storA = prologue_a::gemm::ActivationF32KBlockQuantize<tAVX512_VNNI>::createStorage(M, K, stor.block_,
                                                                                                stor.corr_.zptr());
        return storA.mSize;
      } else if (id == tAMX_INT8_SS::ID) {
        auto storA = prologue_a::gemm::ActivationF32KBlockQuantize<tAMX_INT8_SS>::createStorage(M, K, stor.block_,
                                                                                                stor.corr_.zptr());
        return storA.mSize;
      } else if (id == tAMX_INT8_SS_KBlock::ID) {
        auto storA = prologue_a::gemm::ActivationF32KBlockQuantize<tAMX_INT8_SS_KBlock>::createStorage(
            M, K, stor.block_, stor.corr_.zptr());
        return storA.mSize;
      } else if (id == tAVX_VNNI::ID) {
        auto storA = prologue_a::gemm::ActivationF32KBlockQuantize<tAVX_VNNI>::createStorage(M, K, stor.block_,
                                                                                             stor.corr_.zptr());
        return storA.mSize;
      } else if (id == tAVX_VNNI_KBlock::ID) {
        auto storA = prologue_a::gemm::ActivationF32KBlockQuantize<tAVX_VNNI_KBlock>::createStorage(M, K, stor.block_,
                                                                                                    stor.corr_.zptr());
        return storA.mSize;
      }
    }
  }
  return 0;
}

static inline void BTLAWOQGemmFp32Forward(void* B, const float* A, float* C, const float* bias, int M, int N, int K,
                                          int lda, int ldc, void* ws_ptr, parallel::IThreading* ThreadPool,
                                          size_t blob_count = 0) {
  GetCPUDevice();
  using namespace bestla;
  auto prologue = storage::CollectionParser::parse_prologue_id(B);
  if (storage::CollectionParser::valid_prologue(prologue)) {
    if (prologue == BTLA_PROLOGUEB_IDS::WeightKBlockNInteger) {
      auto stor_ptr = (int8_t*)(B);
      storage::gemm::StorageWeightNInt stor;
      auto data_ptr = stor.deserialize(stor_ptr);
      _validate_storage_weight(stor, blob_count);
      stor.set_buffers(data_ptr);
      auto& id = stor.info_.core_id_;
      if (id == tAVX512_VNNI::ID) {
        BTLAWOQGemmFp32S8ForwardT<tAVX512_VNNI, true>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAVX512_VNNI_KBlock::ID) {
        BTLAWOQGemmFp32S8ForwardT<tAVX512_VNNI_KBlock>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAMX_INT8_SS::ID) {
        BTLAWOQGemmFp32S8ForwardT<tAMX_INT8_SS, true>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAMX_INT8_SS_KBlock::ID) {
        BTLAWOQGemmFp32S8ForwardT<tAMX_INT8_SS_KBlock>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAVX_VNNI::ID) {
        BTLAWOQGemmFp32S8ForwardT<tAVX_VNNI, true>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAVX_VNNI_KBlock::ID) {
        BTLAWOQGemmFp32S8ForwardT<tAVX_VNNI_KBlock>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAMX_BF16::ID) {
        BTLAWOQGemmFp32ForwardT<tAMX_BF16>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAMX_FP16::ID) {
        BTLAWOQGemmFp32ForwardT<tAMX_FP16>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAVX512F::ID) {
        BTLAWOQGemmFp32ForwardT<tAVX512F>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      } else if (id == tAVX2::ID) {
        BTLAWOQGemmFp32ForwardT<tAVX2>(&stor, A, C, bias, M, N, K, lda, ldc, ws_ptr, ThreadPool);
      }
    }
  }
}

}  // namespace bestla

namespace ark {

class CpuWrapper {
 public:
  static bestla::parallel::IThreading* get_threading() {
    static bestla::parallel::OMPThreading DefaultThreading;
    return &DefaultThreading;
  }

  static inline size_t get_packw_size(QuantParam* p) {
    auto coreid = bestla::BTLAGemmCoreId(p);
    auto size = bestla::BTLAGemmPackBSize(coreid, p);
    return size;
  }

  static void packq(const int8_t* raws8, const float* scaleptr, const int8_t* zp, int8_t* blob, QuantParam* p) {
    auto coreid = bestla::BTLAGemmCoreId(p);
    bestla::BTLAGemmPackQB(blob, raws8, scaleptr, p->asym ? zp : nullptr, coreid, p, get_threading());
  }

  static void unpackq(BTLA_DTYPE outt, int8_t* blob, void* optr, QuantParam* p, size_t blob_count = 0) {
    assert(outt == BTLA_DTYPE::F32);
    bestla::BTLAGemmUnpack(blob, (float*)optr, get_threading(), blob_count);
  }

  static void gemm(int m, int n, int k, const void* A, BTLA_DTYPE dt, const void* B, bool BT, float* C,
                   const float* bias) {
    auto bsize = bestla::BTLAGemmNPackBSize(n, k, dt);
    auto wssize = bsize;
    wssize += BT ? n * k * bestla::utils::bestla_dtype_bytes(dt) : 0;
    auto ptr = DeviceMemoryPool::Instance()->get_scratch_mem(wssize, 0, nullptr);
    auto packwptr = ptr;
    auto bntptr = (int8_t*)packwptr + bsize;
    auto bptr = B;
    auto thd = get_threading();
    if (BT) {
      bestla::prologue_b::gemm::transpose(n, k, (const int8_t*)B, dt, k, bntptr, n, thd);
      bptr = bntptr;
    }
    bestla::BTLAGemmNPackBForward(dt, A, bptr, C, bias, m, n, k, k, n, packwptr, thd);
  }

  static void woq_gemm(int m, const void* a, const void* b, void* c, const void* bias, BTLA_DTYPE acdt, QuantParam* p,
                       size_t blob_count = 0) {
    auto wssize = bestla::BTLAWOQGemmForwardWorkspace((void*)b, m, p->n, p->k, p->k, p->n, blob_count);
    auto ptr = DeviceMemoryPool::Instance()->get_scratch_mem(wssize, 0, nullptr);
    bestla::BTLAWOQGemmFp32Forward((void*)b, (const float*)a, (float*)c, (const float*)bias, m, p->n, p->k, p->k, p->n,
                                   ptr, get_threading(), blob_count);
  }

  // NUMA-aware N-split (column-parallel / TP) int4 kblock WOQ, the same
  // composition the committed bench uses (bench_gemv_dram_tp.cpp):
  // shared OpenMP pool with per-thread NUMA pinning (enable_numa_binding /
  // get_thread_numa_node), per-node prepack B shards allocated on their home NUMA node
  // (numa_alloc_onnode), per-node cloned quantized A, N-split per-node C
  // written DIRECTLY into the single global [m, n] output buffer (the
  // epilogue offsets its write by `C + m_offset*ldd + n_offset`), and
  // GemmRun(split_m=false).
  //
  // Lifecycle: tp_woq_prepare (weight-load) -> tp_woq_run (every forward)
  // -> tp_woq_free (destructor).  tp_woq_prepare packs B shards once onto
  // their home NUMA nodes; tp_woq_run only needs A (quantized per-call) and
  // the shared C/bias.  tp_woq_supported() == 0 on single-node hosts and the
  // caller falls back to plain single-node woq_gemm.
  static int tp_woq_num_nodes() {
    return bestla::device::CpuDevice::getInstance()->numa_node_count();
  }

  // The NUMA-TP path runs on the SAME shared OpenMP pool that torch and the
  // bestla GEMM kernels already use (`get_threading()`). No extra OS threads
  // and no busy-wait: the previous StdThreading pool spun in
  // `std::this_thread::yield()` on all cores while torch's non-GEMM operators
  // (attention / layernorm / lm_head) tried to run, which made the whole model
  // ~10x slower end-to-end. Per-thread NUMA placement now comes from
  // `enable_numa_binding()`: workers are pinned once to a deterministic core
  // interleaved across nodes, and `get_thread_numa_node(t)` reports the map the
  // scheduler and the packed B shards share.
  static bestla::parallel::IThreading* tp_pool() { return get_threading(); }
  static bool tp_pool_enable_numa(int n) {
    auto* th = get_threading();
    if (!th) return false;
    return th->enable_numa_binding(n);
  }

  static int tp_woq_supported() {
    return (bestla::device::CpuDevice::getInstance()->numa_node_count() > 1) &&
           bestla::device::numa_lib::get().available() ? 1 : 0;
  }

  // `TpWoqState` holds the pinned thread pool plus all per-node B-shard
  // StorageWeightNInt + raw numa_alloc_onnode buffers, created at weight-load
  // time and destroyed by tp_woq_free.  A clones are per-call (quantized
  // inside tp_woq_run); they don't live in the state.
  struct TpWoqState {
    std::vector<bestla::storage::gemm::StorageWeightNInt> wshard;
    std::vector<int8_t*> wbufs;        // raw numa_alloc_onnode pointers, freed with numa_free(wbuf, size)
    std::vector<size_t> wbuf_sizes;    // paired with wbufs[i] for numa_free
    bestla::device::NumaSegments seg;
    int n = 0, k = 0, bs = 0;
    BTLA_DTYPE wt = BTLA_DTYPE::S4_CLIP, st_dt = BTLA_DTYPE::F32;
    bool asym = false;
    uint64_t coreid = 0;

    // Full-N packed weight + its own buffer, used ONLY by tp_woq_solo (the
    // same-pool, no-NUMA-split control). Cannot reuse wshard[0]: that shard only
    // covers seg.size[0] columns, so feeding it to a problem with N == n reads
    // past the buffer. Allocated with plain malloc on the calling thread's node.
    bestla::storage::gemm::StorageWeightNInt wfull;
    int8_t* wfull_buf = nullptr;
    size_t wfull_size = 0;

    // Pool shape the shards were packed for. The shared OpenMP pool's size can
    // change after prepare (torch.set_num_threads / OMP env), which would
    // silently shift the per-thread node map and make the scheduler's segment
    // boundaries disagree with seg/wshard. tp_woq_run checks this and reports
    // RuntimeError (caller falls back to woqgemm) instead of computing on a
    // stale map. See tp_woq_same_pool_layout().
    int n_thr = 0;
    std::vector<int> thread_nodes;

    // Reusable per-call A-quant storage. createStorage() + avector alloc (which
    // zero-initialises the whole slab via std::vector) is the dominant per-call
    // cost at prefill m (probe: m=32 38 us -> 7 us, m=64 53 us -> 8 us when
    // reused). quantize() rewrites every byte it reads, so reusing the backing
    // buffer across calls with the same m is safe. The buffer itself comes from
    // the process-wide DeviceMemoryPool scratch (slot kTpAqScratchLoc, shared
    // by every layer) instead of a per-state malloc — a per-state copy would
    // hold #layers x m*k bytes (e.g. 36 layers x 8 MB at m=2048).
    bestla::storage::gemm::StorageQuantActivation aq_cache;
    int aq_m = -1;
  };

  // DeviceMemoryPool scratch slot for the TP A-quant backing buffer (see the
  // slot map in DeviceMemoryPool). Shared process-wide, grows on demand.
  static constexpr size_t kTpAqScratchLoc = 7;

  // Build per-node StorageWeightNInt B shards allocated on their home NUMA
  // nodes via numa_alloc_onnode, prepack each one with pack_qweight.
  // `w_s8` is [k, n] int8 (QLinear's unpack output); `scales` / `zp` are
  // [k/bs, n] float / int8 (k-major, n-stride n).  All buffers stay in *st;
  // the caller frees them with tp_woq_free.
  static BTLA_CODE tp_woq_prepare(TpWoqState* st, int n, int k, int bs,
                                  const int8_t* w_s8, const float* scales, const int8_t* zp,
                                  BTLA_DTYPE wt, BTLA_DTYPE st_dt, bool asym, int threads,
                                  uint64_t coreid) {
    using namespace bestla;
    GetCPUDevice();
    st->n = n; st->k = k; st->bs = bs; st->wt = wt; st->st_dt = st_dt; st->asym = asym; st->coreid = coreid;
    auto& seg = st->seg;
    if (!tp_pool_enable_numa(threads)) return BTLA_CODE::RuntimeError;
    auto* th = tp_pool();
    int n_thr = th->num_threads();
    std::vector<int> thread_nodes(n_thr);
    for (int t = 0; t < n_thr; t++)
      thread_nodes[t] = th->get_thread_numa_node(t);
    st->n_thr = n_thr;
    st->thread_nodes = thread_nodes;
    // Step must equal Core::NTILE of the kernel used by tp_woq_run
    // (KblockGemmAmxint8SS<64, 16> -> NTILE = 64). A smaller step here would
    // pack shards on a segment map that disagrees with the scheduler's, and
    // every node's shard lands shifted against its C columns.
    seg = device::compute_numa_segments(n, 64, thread_nodes);
    int nn = seg.numa_node_count;
    if (nn <= 1) return BTLA_CODE::Success;  // single-node host; caller falls back
    st->wshard.resize(nn);
    st->wbufs.resize(nn, nullptr);
    st->wbuf_sizes.assign(nn, 0);
    // Pack each shard single-threaded: `pack_qweight` internally runs a
    // Scheduler2D loop that distributes N columns across threads. On a 66-thread
    // pool, the last few 16-col tiles of a 1408-col segment fall off the
    // scheduler's even split and get written out of order — the committed
    // `bench_gemv_dram_tp.cpp` uses `&single` for the same reason. Single-threaded
    // pack is a one-time cost at weight load.
    bestla::parallel::SingleThread pack_th;
    for (int i = 0; i < nn; i++) {
      auto& w = st->wshard[i];
      w = prologue_b::gemm::WeightKBlockNInt<gemm::KblockGemmAmxint8SS<64, 16>>::create_storage(
          seg.size[i], k, bs, wt, st_dt, asym);
      size_t wsize = w.total_size();
      auto* wbuf  = static_cast<int8_t*>(device::numa_lib::get().alloc_on_node(wsize, seg.node_ids[i]));
      if (!wbuf) return BTLA_CODE::RuntimeError;
      st->wbufs[i] = wbuf;       // raw numa_alloc_onnode buffer, freed by tp_woq_free
      st->wbuf_sizes[i] = wsize;
      w.set_buffers(wbuf);
      const int nk = utils::updiv(k, bs);
      std::vector<float> slab(size_t(nk) * seg.size[i], 0.f);
      for (int r = 0; r < nk; r++)
        for (int cc = 0; cc < seg.size[i]; cc++)
          slab[size_t(r) * seg.size[i] + cc] = scales[size_t(r) * n + seg.offset[i] + cc];
      std::vector<int8_t> zps(size_t(nk) * seg.size[i], 0);
      if (asym)
        for (int r = 0; r < nk; r++)
          for (int cc = 0; cc < seg.size[i]; cc++)
            zps[size_t(r) * seg.size[i] + cc] = zp[size_t(r) * n + seg.offset[i] + cc];
      // `w_s8` is a contiguous `[k, n]` tensor (row stride = n). The kernel
      // expects a `[k, N_seg]` tensor (row stride = N_seg), so the column-slice
      // at `seg.offset` must be copied into a new `[k, seg.size]` buffer — a
      // pointer offset alone is wrong: the kernel reads `ptr[k_idx * N_seg + col]`
      // but the correct address is `w_s8[k_idx * n + seg.offset + col]`.
      std::vector<int8_t> wslab(size_t(k) * seg.size[i]);
      for (int r = 0; r < k; r++)
        memcpy(&wslab[size_t(r) * seg.size[i]], w_s8 + size_t(r) * n + seg.offset[i], seg.size[i]);
      prologue_b::gemm::WeightKBlockNInt<gemm::KblockGemmAmxint8SS<64, 16>>::pack_qweight(
          seg.size[i], k, wslab.data(), seg.size[i], slab.data(), asym ? zps.data() : nullptr, w, &pack_th);
      (void)coreid;  // core selected by template; dispatch done by caller
    }

    // Full-N packed weight for tp_woq_solo (same-pool no-split control). Packed
    // straight from w_s8/scales with row stride n, so no column-slice copy is
    // needed. One-time cost at weight-load, same as the shards above.
    st->wfull = prologue_b::gemm::WeightKBlockNInt<gemm::KblockGemmAmxint8SS<64, 16>>::create_storage(
        n, k, bs, wt, st_dt, asym);
    st->wfull_size = st->wfull.total_size();
    st->wfull_buf = static_cast<int8_t*>(malloc(st->wfull_size));
    if (!st->wfull_buf) return BTLA_CODE::RuntimeError;
    st->wfull.set_buffers(st->wfull_buf);
    {
      const int nk = utils::updiv(k, bs);
      std::vector<float> slab(size_t(nk) * n, 0.f);
      for (int r = 0; r < nk; r++)
        for (int cc = 0; cc < n; cc++) slab[size_t(r) * n + cc] = scales[size_t(r) * n + cc];
      std::vector<int8_t> zps(size_t(nk) * n, 0);
      if (asym)
        for (int r = 0; r < nk; r++)
          for (int cc = 0; cc < n; cc++) zps[size_t(r) * n + cc] = zp[size_t(r) * n + cc];
      prologue_b::gemm::WeightKBlockNInt<gemm::KblockGemmAmxint8SS<64, 16>>::pack_qweight(
          n, k, w_s8, n, slab.data(), asym ? zps.data() : nullptr, st->wfull, &pack_th);
    }
    return BTLA_CODE::Success;
  }

  // Per-call A quantization. Two regimes:
  //  - decode (m <= MaxGemvM, i.e. m<=4): the activation is m*k <= 16 KB, so the
  //    arithmetic is ~1.7us single-threaded, while dispatching it across the
  //    66-thread pool costs ~8us/call (probe bench_probe_woq_overhead: QUANT_POOL
  //    8.0us vs QUANT_SGL 1.7us) — barrier/dispatch, not the int math. Quantize on
  //    the CALLER thread (same quantizer, same rows => bitwise-identical).
  //  - prefill (m > MaxGemvM): A is large (m*k floats), so parallelize on the pool
  //    (single-threaded would regress prefill; measured in prefill_ab).
  // Both TP arms (tp_woq_run / tp_woq_solo) use this helper so the control stays fair.
  using TpWoqLauncher = bestla::wrapper::gemm::LauncherIntKBlockV2<
      bestla::gemm::KblockGemmAmxint8SS<64, 16>, bestla::prologue_a::gemm::ActivationF32KBlockQuantize,
      bestla::prologue_b::gemm::WeightKBlockNInt, bestla::epilogue::gemm::AlphaBetaProcessFp32>;
  static void tp_woq_quantize_a(int m, int k, const float* A,
                                bestla::storage::gemm::StorageQuantActivation* aquan) {
    if (m <= TpWoqLauncher::GEMVWrapper::MaxGemvM) {
      static bestla::parallel::SingleThread single;
      TpWoqLauncher::PrologueA::quantize(typename TpWoqLauncher::AParam{A, k, aquan}, m, k, &single);
    } else {
      TpWoqLauncher::PrologueA::quantize(typename TpWoqLauncher::AParam{A, k, aquan}, m, k, tp_pool());
    }
  }

  // Prepare the A-quant storage for this m and quantize A into it, backed by
  // the process-wide DeviceMemoryPool scratch (slot kTpAqScratchLoc). Reusing
  // the pool slab avoids the per-call zero-initialising avector allocation
  // that dominates prefill A-quant (m=32 38 us -> 7 us, m=64 53 us -> 8 us),
  // and shares one buffer across all layers instead of one malloc per layer.
  // The storage metadata (st->aq_cache) is rebuilt only when m changes; the
  // scratch pointer is fetched every call because a grow by another layer
  // reallocates the slab (old pointer would dangle). Returns the ready storage
  // (owned by *st; pointer lives in the pool slab).
  static bestla::storage::gemm::StorageQuantActivation* tp_woq_quant_a_cached(
      TpWoqState* st, int m, const float* A) {
    if (st->aq_m != m) {
      st->aq_cache = TpWoqLauncher::PrologueA::createStorage(m, st->k, st->bs, false);
      st->aq_m = m;
    }
    auto* buf = static_cast<int8_t*>(
        DeviceMemoryPool::Instance()->get_scratch_mem(st->aq_cache.mSize, kTpAqScratchLoc, nullptr));
    if (!buf) { st->aq_m = -1; return nullptr; }
    st->aq_cache.assign(buf);
    tp_woq_quantize_a(m, st->k, A, &st->aq_cache);
    return &st->aq_cache;
  }

  // True when the shared pool still has the same size and per-thread node map
  // that the shards were packed for. Any divergence would make the scheduler's
  // set_numa() segmentation differ from st->seg (which sizes wshard), reading a
  // shard out of bounds — so the call must fail and let the caller fall back.
  static bool tp_woq_same_pool_layout(TpWoqState* st) {
    auto* th = tp_pool();
    if (!th || st->n_thr <= 0 || th->num_threads() != st->n_thr) return false;
    if ((int)st->thread_nodes.size() != st->n_thr) return false;
    for (int t = 0; t < st->n_thr; t++)
      if (th->get_thread_numa_node(t) != st->thread_nodes[t]) return false;
    return true;
  }

  // Per-call run: quantize A (per-call, NOT per-node — the A clone is only a
  // few KB for m<=4), then GemmRun(split_m=false) with per-node C offset.
  static BTLA_CODE tp_woq_run(TpWoqState* st, int m, const float* A, float* C, const float* bias) {
    using namespace bestla;
    using Core     = gemm::KblockGemmAmxint8SS<64, 16>;
    using Parallel = parallel::gemm::SchedulerIntKBlock<Core>;
    using Launcher = wrapper::gemm::LauncherIntKBlockV2<Core, prologue_a::gemm::ActivationF32KBlockQuantize,
                                                         prologue_b::gemm::WeightKBlockNInt,
                                                         epilogue::gemm::AlphaBetaProcessFp32>;
    using AQuT  = storage::gemm::StorageQuantActivation;
    // Reuse the segmentation recorded at prepare time. Recomputing it here from
    // the live thread->node map is unsafe: if the pool's per-thread node
    // assignment shifted (e.g. a different thread count was set between
    // prepare and this run) the recomputed segment boundaries would disagree
    // with the packed shard sizes, and a shard read would run off the end of
    // its buffer (std::vector OOB). st->seg is guaranteed to match wshard.
    auto& seg = st->seg;
    int nn = seg.numa_node_count;
    // Never return Success without having computed anything. A silent
    // early-return here leaves the caller's output buffer untouched (all zeros
    // from torch.empty/zero_) while reporting success, which is indistinguishable
    // from a valid result at the Python level and silently corrupts inference.
    // Signal the mismatch instead so the caller can fall back to woqgemm.
    if (nn <= 1 || nn != (int)st->wshard.size()) return BTLA_CODE::RuntimeError;
    if (!tp_woq_same_pool_layout(st)) return BTLA_CODE::RuntimeError;

    utils::GemmProblem gpf(1, m, st->n, st->k, st->bs);
    // One shared quantized A (layer-invariant decode token); shared paramA
    // (response to hshen14 thread 1352). Quantized on the CALLER thread, not the
    // pool: at m<=MaxGemvM the activation is m*k <= 16 KB, so the arithmetic is
    // ~1.7us single-threaded, while dispatching the quantize across the 66-thread
    // pool costs ~8us/call (probe bench_probe_woq_overhead: QUANT_POOL 8.0us vs
    // QUANT_SGL 1.7us) — barrier/dispatch, not the int math. Bitwise-identical
    // results either way (same quantizer, same rows). tp_woq_solo uses the same
    // quantizer (single-thread decode / pool prefill), keeping the comparison fair.
    // Reusable per-state A-quant storage (avoids per-call createStorage + the
    // zero-initialising avector allocation; quantize overwrites every byte).
    AQuT* aquan_ptr = tp_woq_quant_a_cached(st, m, A);
    if (!aquan_ptr) return BTLA_CODE::RuntimeError;
    AQuT& aquan = *aquan_ptr;

    std::vector<typename Launcher::Param> nodes;
    nodes.reserve(nn);
    float* bias_mut = const_cast<float*>(bias);
    for (int i = 0; i < nn; i++) {
      float* c_node  = C + seg.offset[i];
      float* b_node  = bias ? bias_mut + seg.offset[i] : nullptr;  // per-node bias slice
      nodes.push_back(typename Launcher::Param{
          utils::GemmProblem(1, m, seg.size[i], st->k, st->bs),
          {A, st->k, &aquan},
          {&st->wshard[i]},
          {c_node, b_node, st->n, 0, 1.f, b_node ? 1.f : 0.f},  // ldc=n, ldd=0(1D)
          &nodes});
    }
    typename Launcher::Param outer{gpf, {A, st->k, &aquan}, {nullptr},
                                   {C, bias_mut, st->n, 0, 1.f, bias ? 1.f : 0.f}, &nodes};
    parallel::GemmRun<Parallel, Launcher>(outer, tp_pool(), false);
    return BTLA_CODE::Success;
  }

  // Same pool, same prepared B-shards, same launcher as tp_woq_run — but
  // issued as ONE full-N problem with node_params == nullptr, i.e. the base
  // single-node scheduler instead of the per-node sub-schedulers.
  //
  // This is the control experiment for "what does NUMA sharding itself buy?".
  // Comparing against the plain woqgemm path is not sufficient: that path
  // re-deserializes the packed weight on every call, so its timing conflates
  // NUMA locality with per-call weight prep. (Both now share the same OpenMP
  // pool, so the remaining difference is purely the N-split + shard locality.)
  static BTLA_CODE tp_woq_solo(TpWoqState* st, int m, const float* A, float* C, const float* bias) {
    using namespace bestla;
    using Core     = gemm::KblockGemmAmxint8SS<64, 16>;
    using Parallel = parallel::gemm::SchedulerIntKBlock<Core>;
    using Launcher = wrapper::gemm::LauncherIntKBlockV2<Core, prologue_a::gemm::ActivationF32KBlockQuantize,
                                                         prologue_b::gemm::WeightKBlockNInt,
                                                         epilogue::gemm::AlphaBetaProcessFp32>;
    using AQuT  = storage::gemm::StorageQuantActivation;

    // Guard the same way tp_woq_run does: without the full-N packed weight this
    // would read an uninitialised StorageWeightNInt, and a changed pool layout
    // would make the scheduler disagree with the packed shards.
    if (!st->wfull_buf || !tp_woq_same_pool_layout(st)) {
        printf("[tp_woq_solo] bad state: wfull_buf=%p n=%d k=%d bs=%d wfull_size=%zu pool=%d/%d\n",
               (void*)st->wfull_buf, st->n, st->k, st->bs, st->wfull_size,
               tp_pool() ? tp_pool()->num_threads() : -1, st->n_thr);
        return BTLA_CODE::RuntimeError;
    }

    utils::GemmProblem gpf(1, m, st->n, st->k, st->bs);
    AQuT* aquan_ptr = tp_woq_quant_a_cached(st, m, A);
    if (!aquan_ptr) return BTLA_CODE::RuntimeError;
    AQuT& aquan = *aquan_ptr;

    // node_params left null => SchedulerDispatcher keeps the base single-node
    // scheduler over the full [m, n] problem, reading the full-N packed weight.
    typename Launcher::Param outer{gpf, {A, st->k, &aquan}, {&st->wfull},
                                   {C, const_cast<float*>(bias), st->n, 0, 1.f, bias ? 1.f : 0.f}, nullptr};
    parallel::GemmRun<Parallel, Launcher>(outer, tp_pool(), false);
    return BTLA_CODE::Success;
  }

  // Query the NUMA node that a mapped page actually lives on via the raw
  // move_pages(2) syscall (no libnuma-dev header needed), with
  // MPOL_F_NODE(2) | MPOL_F_ADDR(1) = 3 which reports the node of the existing
  // mapping instead of migrating anything. Returns 0 and writes `node` on
  // success, -1 otherwise.
#ifndef _WIN32
  static int ark_move_page_node(void* addr, int* node) {
#ifdef SYS_move_pages
    if (!addr || !node) return -1;
    constexpr int kMpolFNode = 2;  // MPOL_F_NODE
    constexpr int kMpolFAddr = 1;  // MPOL_F_ADDR
    void* pages[1] = {addr};
    int status[1] = {0};
    long rc = syscall(SYS_move_pages, /*pid=*/0, /*count=*/1ul, pages, /*nodes=*/nullptr,
                      status, kMpolFNode | kMpolFAddr);
    if (rc < 0) return -1;
    *node = status[0];
    return 0;
#else
    (void)addr;
    (void)node;
    return -1;
#endif  // SYS_move_pages
  }
#endif

  // NUMA placement diagnostic: report the OS node that the first page of each
  // per-node B shard actually lives on. numa_alloc_onnode only guarantees
  // placement if the pages are really allocated on that node; if they land
  // elsewhere the "local read" premise of the whole TP design is void and no
  // bandwidth gain is possible. Returns one node id per shard, -1 on error.
  static int tp_woq_shard_node(TpWoqState* st, int i) {
#ifndef _WIN32
    if (!st || i < 0 || i >= (int)st->wbufs.size() || !st->wbufs[i]) return -1;
    int node = -1;
    int rc = ark_move_page_node(st->wbufs[i], &node);
    return rc == 0 ? node : -1;
#else
    (void)st; (void)i;
    return -1;
#endif
  }

  static void tp_woq_free(TpWoqState* st) {
    if (!st) return;
    st->wbufs.clear();  // unique_ptr<avector<int8_t>>, owns NUMA buffers, freed
    st->wshard.clear();
    if (st->wfull_buf) {
      free(st->wfull_buf);
      st->wfull_buf = nullptr;
    }
    // The A-quant buffer lives in the process-wide DeviceMemoryPool scratch
    // (slot kTpAqScratchLoc); nothing per-state to free here.
    delete st;
  }

  // Debug: unpack node's packed shard back to a `[k, seg.size]` int8 buffer so a
  // host test can compare global column `seg.offset + local_col` against the
  // original weight.
  static void tp_woq_dump_shard(TpWoqState* st, int node, int8_t* out) {
    using namespace bestla;
    auto& w = st->wshard[node];
    int nseg = static_cast<int>(w.info_.n_);
    int k = static_cast<int>(w.info_.k_);
    bestla::parallel::SingleThread single;
    prologue_b::gemm::WeightKBlockNInt<gemm::KblockGemmAmxint8SS<64, 16>>::unpack_weight(
        nseg, k, w, out, nseg, &single);
  }
};

}  // namespace ark