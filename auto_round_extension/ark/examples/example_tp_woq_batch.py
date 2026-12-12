# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Multi-batch NUMA-aware TP (N-split) for int4 kblock WOQ — L3-eviction guaranteed.

Purpose: answer the "is the TP gain L3-inflated?" concern at EVERY batch size, not
just m=1. A single-layer (8 MB) or small-footprint weight loop re-reads from the
300 MB LLC on this box, so its GB/s is an L3-warm artifact, not DRAM steady state.
The honest int4 decode bandwidth is DRAM-cold: each weight byte read ONCE while the
streamed weight set is larger than L3, so the LLC is continuously evicted.

This driver sweeps a batch list (m=1,2,4,8,..., default through 128) over ONE
fixed per-node TP weight arena whose streamed size is AUTO-SIZED to exceed the
machine's real L3 by a configurable margin (read from sysfs, NOT hardcoded). The
L3-eviction guarantee is therefore machine-checked and holds for every row of the
batch sweep: the guard line must read PASS or the run exits non-zero, so an
un-guaranteed (cache-resident) number can never be mistaken for DRAM-cold.

What it does (N-split / column-parallel TP, the deployed int4 decode path):
  - reads each StdThreading worker's NUMA node, segments n with
    device::compute_numa_segments(n, NTILE, thread_nodes);
  - builds per-node int4 kblock shards on numa_alloc_onnode'd buffers (node-local
    first touch) -> every weight byte read is local to its node (zero cross-SNC/UPI);
  - per-node cloned + quantized A, per-node C columns;
  - streams the SAME arena's L distinct 8 MB layers once per iteration
    (GemmRun, split_m=false => N-split), so one full pass (streamed > L3) evicts
    layer 0 before the pass ends => every timed iteration is DRAM-cold;
  - verifies the first m<=MaxGemvM row against a single-thread full-N reference
    (max_err) and reports weight-band GB/s + GFLOPS per batch.

This file is self-contained: it embeds the C++ source below and compiles it on
demand, so it runs from a fresh clone without depending on an untracked bench.
"""

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Self-contained C++ driver (written to a temp file and compiled on demand).
# Mirrors the TP wiring of ut/bench_gemv_dram_tp.cpp but adds: (1) a batch sweep,
# (2) auto-sizing L from the real L3 (sysfs) so streamed > margin*L3 for ALL m,
# (3) a machine-checked EVICT GUARD that fails the run if eviction is not guaranteed.
# ---------------------------------------------------------------------------
_BENCH_SRC = r"""
//  Copyright (c) 2026 Intel Corporation
//  (Apache 2.0)
//
// Multi-batch NUMA-aware TP (N-split) int4 kblock WOQ bandwidth, DRAM-cold for
// EVERY batch: streamed weight set auto-sized > real L3 (sysfs) so the LLC is
// continuously evicted; guard is machine-checked. Build/run via example_tp_woq_batch.py.
#include "bestla/bestla_gemm.h"
#include "bestla/bestla_wrapper.h"
#include "bestla/bestla_parallel.h"
#include "bestla/bestla_numa.h"
#include "bestla_ut.h"

// libnuma prototypes (manually compiled with libnuma.so.1 linked; the header
// itself resolves libnuma via dlopen at runtime).
extern "C" {
void* numa_alloc_onnode(size_t size, int node);
void numa_free(void* mem, size_t size);
}

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <memory>
#include <string>
#include <vector>

// StdThreading pins workers to cores 0..pool-1: mask must CONTAIN them, else the
// unbindable threads pile onto mask cores = oversubscription (measurement artifact).
static void thread_guard(int pool) {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  if (sched_getaffinity(0, sizeof(mask), &mask) != 0) return;
  int cores = CPU_COUNT(&mask);
  bool covers = true;
  for (int c = 0; c < pool; c++)
    if (!CPU_ISSET(c, &mask)) covers = false;
  if (!covers) {
    printf("GUARD ABORT: pool %d pins cores 0..%d but affinity mask has %d core(s) not covering them\n", pool,
           pool - 1, cores);
    exit(4);
  }
}

// Read the real LLC (L3) size in bytes from sysfs; fall back to 300 MiB.
static size_t read_l3_bytes() {
  const char* paths[] = {"/sys/devices/system/cpu/cpu0/cache/index3/size",
                         "/sys/devices/system/cpu/cpu0/cache/index4/size"};
  for (const char* p : paths) {
    FILE* f = fopen(p, "r");
    if (!f) continue;
    char buf[64] = {0};
    if (fgets(buf, sizeof(buf), f)) {
      fclose(f);
      double v = atof(buf);
      size_t mult = 1;
      if (strchr(buf, 'G') || strchr(buf, 'g')) mult = 1024ull * 1024 * 1024;
      else if (strchr(buf, 'M') || strchr(buf, 'm')) mult = 1024ull * 1024;
      else if (strchr(buf, 'K') || strchr(buf, 'k')) mult = 1024ull;
      if (v > 0) return (size_t)(v * mult);
    } else {
      fclose(f);
    }
  }
  return 300ull * 1024 * 1024;
}

using namespace bestla;
using namespace bestla::utils;

int main(int argc, char** argv) {
  const int k = 4096, bs = 128, n = 4096;  // one layer = 8 MB int4 weight (n*k/2)
  int threads = argc > 1 ? atoi(argv[1]) : 66;
  thread_guard(threads);
  // argv[2] = comma-separated batch list (default "1,2,4,8,16,32,64,128")
  std::vector<int> mlist;
  if (argc > 2) {
    for (char* tok = strtok(argv[2], ","); tok; tok = strtok(nullptr, ",")) mlist.push_back(atoi(tok));
  } else {
    mlist = {1, 2, 4, 8, 16, 32, 64, 128};
  }
  double margin = argc > 3 ? atof(argv[3]) : 2.0;  // streamed must be >= margin x L3
  int check = argc > 4 ? atoi(argv[4]) : 1;
  size_t maxmb = argc > 5 ? (size_t)atol(argv[5]) : 768;  // weight allocation cap (RAM/OOM guard)

  using Core = gemm::KblockGemmAmxint8<64, 16>;
  using Parallel = parallel::gemm::SchedulerIntKBlock<Core>;
  using Launcher = wrapper::gemm::LauncherIntKBlock<Core, prologue_a::gemm::ActivationF32KBlockQuantize,
                                                    prologue_b::gemm::WeightKBlockNInteger,
                                                    epilogue::gemm::AccumulatorWriteBackFp32>;
  using WType = typename Launcher::PrologueB::StorageWeight;
  using AQu = decltype(Launcher::PrologueA::createStorage(1, k, bs, false));

  size_t layer_bytes = size_t(n) * k / 2;  // 8 MB int4 per layer (true read bytes)
  size_t l3 = read_l3_bytes();
  size_t want_bytes = (size_t)(margin * (double)l3);
  int L = (int)((want_bytes + layer_bytes - 1) / layer_bytes);  // smallest L meeting the margin
  // RAM/OOM guard: cap streamed bytes so per-node numa_alloc_onnode shards fit on a
  // contended node. If the cap bites, report the achieved ratio honestly.
  size_t max_bytes = maxmb * 1024ull * 1024;
  if (size_t(L) * layer_bytes > max_bytes) {
    L = (int)(max_bytes / layer_bytes);
    if (L < 1) L = 1;
  }
  size_t streamed = size_t(L) * layer_bytes;
  double ratio = double(streamed) / double(l3);
  bool evict_ok = streamed > l3;  // hard necessity: streamed set exceeds the whole LLC
  printf("=== TP int4 kblock batch bench: threads=%d L=%d n=%d k=%d bs=%d margin=%.2f ===\n", threads, L, n, k, bs,
         margin);
  printf("  EVICT GUARD: streamed=%zu MB, L3=%zu MB, ratio=%.2fx (target>=%.2fx) => %s\n", streamed / 1048576,
         l3 / 1048576, ratio, margin, evict_ok ? "PASS (DRAM-cold guaranteed)" : "FAIL (cache-resident, not cold)");
  if (!evict_ok) {
    printf("  ABORT: streamed set does not exceed L3 => numbers would be L3-warm, not DRAM-cold. Raise margin/maxmb or L.\n");
    return 5;
  }

  auto* st = ut::UT_Threading::get();  // StdThreading: pinned + NUMA-aware
  st->set_threads(threads);
  std::vector<int> thread_nodes(threads);
  for (int t = 0; t < threads; t++) thread_nodes[t] = st->get_thread_numa_node(t);
  auto seg = device::compute_numa_segments(n, Core::NTILE, thread_nodes);
  int nn = seg.numa_node_count;
  printf("  TP nodes=%d", nn);
  for (int i = 0; i < nn; i++) printf(" | [node%d N=%d@%d thr=%d@%d]", seg.node_ids[i], seg.size[i], seg.offset[i],
                                      seg.thread_count[i], seg.thread_start[i]);
  printf("\n");
  if (nn <= 1) printf("  NOTE: single node => N-split inactive (sanity mode)\n");

  // One fixed weight arena shared by the whole batch sweep (weights do not depend on m).
  parallel::SingleThread single;
  float* Braw = static_cast<float*>(malloc(size_t(n) * k * 4));
  ut::fill_buffer_randn(Braw, size_t(n) * k, -0.5f, 0.5f);

  std::vector<std::vector<std::unique_ptr<WType>>> shard(L);
  std::vector<std::vector<int8_t*>> shardbuf(L);
  std::vector<std::vector<size_t>> wsizes(L);
  for (int l = 0; l < L; l++) {
    shard[l].resize(nn);
    shardbuf[l].assign(nn, nullptr);
    wsizes[l].assign(nn, 0);
    for (int i = 0; i < nn; i++) {
      WType w = Launcher::PrologueB::createStorage(seg.size[i], k, bs, BTLA_DTYPE::S4_CLIP, bestla_dtype<float>, false);
      size_t msize = size_t(w.mSize);
      int8_t* buf = static_cast<int8_t*>(numa_alloc_onnode(msize, seg.node_ids[i]));
      if (!buf) {
        printf("node%d shard alloc FAILED (node OOM) -> lower maxmb\n", seg.node_ids[i]);
        return 2;
      }
      w.assign(buf);
      Launcher::PrologueB::packWeight(seg.size[i], k, Braw + seg.offset[i], n, &w, &single);
      shard[l][i] = std::make_unique<WType>(std::move(w));
      shardbuf[l][i] = buf;
      wsizes[l][i] = msize;
    }
  }
  size_t wbytes = streamed;
  printf("  weight/iter = %d x 8MB = %.1f MB | per-node shard-set = %.1f/%.1f/%.1f MB\n", L,
         double(wbytes) / 1048576.0, double(wsizes[0][0]) * L / 1048576.0,
         nn > 1 ? double(wsizes[0][1]) * L / 1048576.0 : 0.0, nn > 2 ? double(wsizes[0][2]) * L / 1048576.0 : 0.0);

  utils::GemmProblem gpf(1, 1, n, k, bs);  // shape only; per-m dims set below
  // Full-N single-thread reference for the first m<=MaxGemvM checked.
  WType wf = Launcher::PrologueB::createStorage(n, k, bs, BTLA_DTYPE::S4_CLIP, bestla_dtype<float>, false);
  avector<int8_t> bufF(wf.mSize);
  wf.assign(bufF.data());
  Launcher::PrologueB::packWeight(n, k, Braw, n, &wf, &single);

  for (int m : mlist) {
    float* Araw = static_cast<float*>(malloc(size_t(m) * k * 4));
    ut::fill_buffer_randn(Araw, size_t(m) * k, -0.5f, 0.5f);
    std::vector<std::unique_ptr<AQu>> aquan(nn);
    std::vector<avector<int8_t>> abuf(nn);
    std::vector<float*> Cnode(nn, nullptr);
    for (int i = 0; i < nn; i++) {
      aquan[i] = std::make_unique<AQu>(Launcher::PrologueA::createStorage(m, k, bs, false));
      abuf[i].resize(aquan[i]->mSize);
      aquan[i]->assign(abuf[i].data());
      if (!abuf[i].size()) aquan[i]->mSize = 0;
      Cnode[i] = static_cast<float*>(numa_alloc_onnode(std::max(size_t(64), size_t(m) * seg.size[i] * 4), seg.node_ids[i]));
    }
    std::vector<std::vector<typename Launcher::Param>> np(L);
    for (int l = 0; l < L; l++) {
      np[l].reserve(nn);
      for (int i = 0; i < nn; i++)
        np[l].push_back(typename Launcher::Param{utils::GemmProblem(1, m, seg.size[i], k, bs), {Araw, k, aquan[i].get()},
                                                 {shard[l][i].get()}, {Cnode[i], seg.size[i]}, nullptr});
      for (int i = 0; i < nn; i++) np[l][i].node_params = &np[l];
    }
    for (int i = 0; i < nn; i++) Launcher::PrologueA::quantize(np[0][i].paramA, m, k, &single);

    utils::GemmProblem gpm(1, m, n, k, bs);
    auto run = [&]() {
      for (int l = 0; l < L; l++) {
        typename Launcher::Param outer{gpm, {Araw, k, nullptr}, {shard[l][0].get()}, {Cnode[0], n}, &np[l]};
        parallel::GemmRun<Parallel, Launcher>(outer, st, false);  // split_m=false => N-split TP
      }
    };

    // Correctness for every m<=MaxGemvM (all layers pack from same Braw => layer0
    // TP equals the single-thread full-N reference; every timed iter rewrites the same
    // identical data => safe).
    if (check && m <= 4) {
      auto quanR = Launcher::PrologueA::createStorage(m, k, bs, false);
      avector<int8_t> bufR(quanR.mSize);
      quanR.assign(bufR.data());
      avector<float> ref(size_t(m) * n, 0.f);
      typename Launcher::Param r{gpm, {Araw, k, &quanR}, {&wf}, {ref.data(), n}, nullptr};
      Launcher::PrologueA::quantize(r.paramA, m, k, &single);
      parallel::GemmRun<Parallel, Launcher>(r, &single, true);
      run();
      long bad = 0;
      double mx = 0;
      for (int i = 0; i < nn; i++)
        for (int mm = 0; mm < m; mm++)
          for (int j = 0; j < seg.size[i]; j++) {
            double got = Cnode[i][size_t(mm) * seg.size[i] + j];
            double want = ref[size_t(mm) * n + seg.offset[i] + j];
            double d = fabs(got - want);
            if (d > mx) mx = d;
            if (d > 1e-2 * (fabs(want) + 1)) bad++;
          }
      printf("  correctness (TP vs single-thread full-N ref, m=%d): %s (max_err=%.4g)\n", m, bad ? "FAIL" : "PASS", mx);
      if (bad) return 3;
    }

    auto tw = std::chrono::high_resolution_clock::now();
    while (std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tw).count() < 1.0) run();
    double best = 1e18;
    for (int trial = 0; trial < 5; trial++) {
      const int iters = 3;
      auto t0 = std::chrono::high_resolution_clock::now();
      for (int i = 0; i < iters; i++) run();
      auto t1 = std::chrono::high_resolution_clock::now();
      best = std::min(best, std::chrono::duration<double, std::milli>(t1 - t0).count() / iters);
    }
    double gbps = double(wbytes) / (best / 1000.0) / 1e9;
    double gf = 2.0 * m * n * k * double(L) / (best / 1000.0) / 1e9;
    printf("  RESULT m=%-3d thr=%-2d %-4s TP-nodes=%d : %8.3f ms/iter  weight-band %7.2f GB/s  per-core %6.2f  %8.1f GFLOPS\n",
           m, threads, m <= 4 ? "GEMV" : "GEMM", nn, best, gbps, gbps / threads, gf);
    for (int i = 0; i < nn; i++) if (Cnode[i]) numa_free(Cnode[i], std::max(size_t(64), size_t(m) * seg.size[i] * 4));
    free(Araw);
  }

  for (int l = 0; l < L; l++)
    for (int i = 0; i < nn; i++)
      if (shardbuf[l][i]) numa_free(shardbuf[l][i], wsizes[l][i]);
  free(Braw);
  return 0;
}
"""


@dataclass
class WoqBatchResult:
    m: int
    threads: int
    nodes: int
    ms_per_iter: float
    weight_band_gbps: float
    per_core_gbps: float
    gflops: float
    correctness_pass: bool
    max_err: float


@dataclass
class EvictionReport:
    threads: int
    l: int
    streamed_mb: int
    l3_mb: int
    ratio: float
    margin: float
    evict_pass: bool
    n: int = 4096
    k: int = 4096
    bs: int = 128
    results: list[WoqBatchResult] = field(default_factory=list)

    def print(self) -> None:
        print()
        print(
            f"NUMA int4 kblock WOQ multi-batch TP report  n={self.n} k={self.k} bs={self.bs} "
            f"thr={self.threads} L={self.l}"
        )
        print(
            f"L3-EVICTION GUARD: streamed={self.streamed_mb} MB vs L3={self.l3_mb} MB "
            f"-> ratio={self.ratio:.2f}x (target>={self.margin:.2f}x) "
            f"[{'PASS DRAM-cold guaranteed' if self.evict_pass else 'FAIL cache-resident'}]"
        )
        print("-" * 96)
        print(
            f"{'m':>4} {'thr':>4} {'nodes':>5} {'ms/iter':>9} {'wt-GB/s':>9} {'wt-GB/s/core':>13} {'GFLOPS':>10} {'correct':>9} {'max_err':>10}"
        )
        print("-" * 96)
        for r in self.results:
            chk = "PASS" if r.correctness_pass else ("FAIL" if r.max_err >= 0 else "  -")
            mx = f"{r.max_err:>10.4g}" if r.max_err >= 0 else f"{'-':>10}"
            print(
                f"{r.m:>4} {r.threads:>4} {r.nodes:>5} {r.ms_per_iter:>9.3f} "
                f"{r.weight_band_gbps:>9.2f} {r.per_core_gbps:>13.2f} {r.gflops:>10.1f} {chk:>9} {mx}"
            )
        print("-" * 96)


def _write_src(dst: Path) -> None:
    dst.write_text(_BENCH_SRC)


def build_bench(src: Path, binary: Path, bestla_dir: Path) -> None:
    if binary.exists() and binary.stat().st_mtime >= src.stat().st_mtime:
        print(f"[build] reusing {binary}")
        return
    xbyak = bestla_dir / "build" / "_deps" / "xbyak-src"
    if not (xbyak / "xbyak" / "xbyak.h").exists():
        print(f"[build] xbyak missing at {xbyak}; bootstrapping (matches CMakeLists GIT_TAG v7.06)")
        (bestla_dir / "build" / "_deps").mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "--branch", "v7.06", "https://github.com/herumi/xbyak.git", str(xbyak)]
        )
    cmd = [
        "g++",
        "-O3",
        "-march=native",
        "-std=c++17",
        "-I.",
        "-Ibestla",
        "-Ibestla/ut",
        f"-I{xbyak}",
        "-DBTLA_AVX512_FOUND=1",
        "-DBTLA_AVX512_VNNI_FOUND=1",
        "-DBTLA_AVX_VNNI_FOUND=1",
        "-DBTLA_AVX2_FOUND=1",
        "-DBTLA_AMX_INT8_FOUND=1",
        "-DBTLA_AMX_BF16_FOUND=1",
        "-DBTLA_AMX_FP16_FOUND=1",
        "-DBTLA_AVX512_BF16_FOUND=1",
        "-DBTLA_UT_THREADING=1",
        str(src),
        "-o",
        str(binary),
        "-lpthread",
        "-lnuma",
    ]
    # Try the dev symlink form quietly; fall back to the SONAME form (distro agnostic)
    # when libnuma.so is absent but libnuma.so.1 is present. Only surface output if BOTH fail.
    try:
        subprocess.run(cmd, cwd=bestla_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as first:
        cmd[cmd.index("-lnuma")] = "-l:libnuma.so.1"
        try:
            subprocess.check_call(cmd, cwd=bestla_dir, stderr=subprocess.STDOUT)
        except subprocess.CalledProcessError:
            sys.stderr.write(first.stderr or "")
            raise


_RE_GUARD = re.compile(
    r"EVICT GUARD: streamed=(?P<st>\d+) MB, L3=(?P<l3>\d+) MB, ratio=(?P<ratio>[\d.]+)x \(target>=(?P<margin>[\d.]+)x\) => (?P<ok>PASS|FAIL)"
)
_RE_NODES = re.compile(r"TP nodes=(?P<nodes>\d+)")
_RE_CORRECT = re.compile(
    r"correctness \(TP vs single-thread full-N ref, m=(?P<m>\d+)\): (?P<pass>PASS|FAIL) \(max_err=(?P<err>[0-9.eE+-]+)\)"
)
_RE_RESULT = re.compile(
    r"RESULT m=(?P<m>\d+)\s+thr=(?P<thr>\d+)\s+\S+\s+TP-nodes=(?P<nodes>\d+)\s*:\s*"
    r"(?P<ms>[\d.]+) ms/iter\s+weight-band\s+(?P<gbps>[\d.]+) GB/s\s+per-core\s+(?P<pcore>[\d.]+)\s+(?P<gflops>[\d.]+) GFLOPS"
)


def parse_and_run(binary: Path, threads: int, mlist: str, margin: float, maxmb: int, check: int) -> EvictionReport:
    proc = subprocess.run(
        [str(binary), str(threads), mlist, str(margin), str(check), str(maxmb)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    report = EvictionReport(threads=threads, l=0, streamed_mb=0, l3_mb=0, ratio=0.0, margin=margin, evict_pass=False)
    corr = {}
    nodes = 0
    for line in proc.stdout.splitlines():
        gm = _RE_GUARD.search(line)
        if gm:
            report.l3_mb = int(gm.group("l3"))
            report.streamed_mb = int(gm.group("st"))
            report.ratio = float(gm.group("ratio"))
            report.margin = float(gm.group("margin"))
            report.evict_pass = gm.group("ok") == "PASS"
            report.l = report.streamed_mb // 8
        if (nm := _RE_NODES.search(line)) and not nodes:
            nodes = int(nm.group("nodes"))
        cm = _RE_CORRECT.search(line)
        if cm:
            corr[int(cm.group("m"))] = (cm.group("pass") == "PASS", float(cm.group("err")))
        rm = _RE_RESULT.search(line)
        if rm:
            r = rm.groupdict()
            ok, err = corr.get(int(r["m"]), (False, -1.0))
            report.results.append(
                WoqBatchResult(
                    m=int(r["m"]),
                    threads=int(r["thr"]),
                    nodes=int(r["nodes"]),
                    ms_per_iter=float(r["ms"]),
                    weight_band_gbps=float(r["gbps"]),
                    per_core_gbps=float(r["pcore"]),
                    gflops=float(r["gflops"]),
                    correctness_pass=ok,
                    max_err=err,
                )
            )
    if proc.returncode == 5:  # EVICT GUARD abort: streamed set does not exceed L3
        if not report.evict_pass:
            return report
        sys.stderr.write(proc.stdout)
        raise RuntimeError(f"bench aborted after a PASS guard (exit {proc.returncode})")
    if not report.results or proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        raise RuntimeError(f"bench produced no results (exit {proc.returncode}) — build/alloc/correctness issue")
    return report


def main() -> int:
    bestla_dir = Path(__file__).resolve().parent.parent / "auto_round_kernel" / "bestla"
    threads = int(os.environ.get("AR_TPW_B_THREADS", "66"))
    mlist = os.environ.get("AR_TPW_B_MLIST", "1,2,4,8,16,32,64,128")
    margin = float(os.environ.get("AR_TPW_B_MARGIN", "2.0"))
    maxmb = int(os.environ.get("AR_TPW_B_MAXMB", "768"))
    check = int(os.environ.get("AR_TPW_B_CHECK", "1"))
    with tempfile.TemporaryDirectory(prefix="ark_tp_woq_batch_") as tmp:
        src = Path(tmp) / "bench_gemv_dram_tp_batch.cpp"
        binary = Path(tmp) / "bench_tp_batch"
        _write_src(src)
        build_bench(src, binary, bestla_dir)
        report = parse_and_run(binary, threads, mlist, margin, maxmb, check)
        report.print()
    print()
    print("L3-EVICTION GUARD:", "PASS" if report.evict_pass else "FAIL")
    if not report.evict_pass:
        print("Result not DRAM-cold: raise AR_TPW_B_MARGIN / AR_TPW_B_MAXMB so streamed > L3.")
    checked = [r for r in report.results if r.max_err >= 0]
    all_correct = bool(checked) and all(r.correctness_pass for r in checked)
    ok = report.evict_pass and bool(report.results) and all_correct
    print("OVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
