# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""NUMA-aware TP for int4 kblock weight-only-quantized GEMV/GEMM (column-parallel).

Runs the int4 kblock WOQ path across NUMA nodes with N-split (column-parallel
TP): each node owns its B weight shard + C columns and a locally cloned+
quantized A, so every weight byte is read from node-local memory (zero
cross-SNC / cross-UPI traffic). With m<=MaxGemvM (here 1) the GEMV branch is
active, exactly the deployed decode path.

The committed C++ reference driver is ``bench_gemv_dram_tp.cpp``. It:
  - reads each StdThreading worker's NUMA node and segments n with
    device::compute_numa_segments(n, NTILE, thread_nodes);
  - builds per-node int4 shards via launcher::prologue_b::gemm::
    WeightKBlockNInteger on a numa_alloc_onnode'd buffer, then packs with
    packWeight(seg.size, k, Braw+offset, n, &w, &single);
  - clones+quantizes a layer-invariant A per node
    (launcher::prologue_a::gemm::ActivationF32KBlockQuantize);
  - runs ``parallel::GemmRun<SchedulerIntKBlock, ...>(outer, st, false)``
    (split_m=false activates N-split TP);
  - streams L x 8MB int4 weights (> L3=300MB) into a DRAM-cold steady state
    and reports weight-band GB/s + GFLOPS;
  - verifies against a single-thread full-N reference (max_err).

Python wrapper builds the bench from the committed source, runs m=1/2/4 across
the multi-node pool, and parses correctness + bandwidth + GFLOPS.
"""

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

_BENCH_CPP = (
    Path(__file__).resolve().parent.parent / "auto_round_kernel" / "bestla" / "bestla" / "ut" / "bench_gemv_dram_tp.cpp"
)


@dataclass
class WoqResult:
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
class Report:
    n: int
    k: int
    bs: int
    l: int
    results: list[WoqResult] = field(default_factory=list)

    def print(self) -> None:
        print()
        print(f"NUMA-aware int4 kblock WOQ report  n={self.n} k={self.k} " f"bs={self.bs} L={self.l}")
        print("-" * 96)
        print(
            f"{'m':>3} {'thr':>4} {'nodes':>5} {'ms/iter':>9} "
            f"{'wt-GB/s':>9} {'wt-GB/s/core':>13} {'GFLOPS':>10} {'correct':>9} {'max_err':>10}"
        )
        print("-" * 96)
        for r in self.results:
            print(
                f"{r.m:>3} {r.threads:>4} {r.nodes:>5} {r.ms_per_iter:>9.3f} "
                f"{r.weight_band_gbps:>9.2f} {r.per_core_gbps:>13.2f} "
                f"{r.gflops:>10.1f} {'PASS' if r.correctness_pass else 'FAIL':>9} "
                f"{r.max_err:>10.4g}"
            )
        print("-" * 96)
        all_pass = all(r.correctness_pass for r in self.results)
        print("ALL CORRECT:", "PASS" if all_pass else "FAIL")


def build_bench(binary: Path) -> None:
    if binary.exists() and binary.stat().st_mtime >= _BENCH_CPP.stat().st_mtime:
        print(f"[build] reusing {binary}")
        return
    print(f"[build] {binary} from {_BENCH_CPP}")
    src_dir = _BENCH_CPP.parent.parent.parent
    xbyak = src_dir / "build" / "_deps" / "xbyak-src"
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
        str(_BENCH_CPP),
        "-o",
        str(binary),
        "-lpthread",
        "/usr/lib/x86_64-linux-gnu/libnuma.so.1",
    ]
    subprocess.check_call(cmd, cwd=src_dir)


# bench output shapes:
#   correctness (TP vs single-thread full-N ref): PASS (max_err=0)
#   RESULT m=1   thr=66 GEMV TP-nodes=3 :  1.308 ms/iter  weight-band  410.49 GB/s
#           per-core   6.22    1642.0 GFLOPS
_RE_CORRECT = re.compile(
    r"correctness \(TP vs single-thread full-N ref\): (?P<pass>PASS|FAIL) " r"\(max_err=(?P<err>[0-9.eE+-]+)\)"
)
_RE_RESULT = re.compile(
    r"RESULT m=(?P<m>\d+)\s+thr=(?P<thr>\d+)\s+\S+\s+TP-nodes=(?P<nodes>\d+)\s*:\s*"
    r"(?P<ms>[\d.]+) ms/iter\s+weight-band\s+(?P<gbps>[\d.]+) GB/s\s+"
    r"per-core\s+(?P<pcore>[\d.]+)\s+(?P<gflops>[\d.]+) GFLOPS"
)


def run_bench(binary: Path, threads: int, l: int, m: int, n: int = 4096, k: int = 4096, bs: int = 128) -> WoqResult:
    proc = subprocess.run(
        [str(binary), str(threads), str(l), str(m), "1"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        raise RuntimeError(f"bench exited with code {proc.returncode}")
    ok, err = None, 0.0
    res = None
    for line in proc.stdout.splitlines():
        cm = _RE_CORRECT.search(line)
        if cm:
            ok = cm.group("pass") == "PASS"
            err = float(cm.group("err"))
        rm = _RE_RESULT.search(line)
        if rm:
            res = dict(rm.groupdict())
    if res is None or ok is None:
        sys.stderr.write(proc.stdout)
        raise RuntimeError("could not parse bench output")
    return WoqResult(
        m=int(res["m"]),
        threads=int(res["thr"]),
        nodes=int(res["nodes"]),
        ms_per_iter=float(res["ms"]),
        weight_band_gbps=float(res["gbps"]),
        per_core_gbps=float(res["pcore"]),
        gflops=float(res["gflops"]),
        correctness_pass=ok,
        max_err=err,
    )


def main() -> int:
    threads = int(os.environ.get("AR_TPW_OQ_THREADS", "66"))
    l = int(os.environ.get("AR_TPW_OQ_L", "64"))
    with tempfile.TemporaryDirectory(prefix="ark_tp_woq_") as tmp:
        binary = Path(tmp) / "bench_dram_tp"
        build_bench(binary)
        report = Report(n=4096, k=4096, bs=128, l=l)
        for m in (1, 2, 4):
            report.results.append(run_bench(binary, threads, l, m))
        report.print()
        ok = all(r.correctness_pass for r in report.results)
    print()
    print("OVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
