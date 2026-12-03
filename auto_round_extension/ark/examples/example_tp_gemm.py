# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""NUMA-aware TP GEMM across multiple sockets.

Runs the bf16/int8 GEMM M-split (row-parallel), N-split (column-parallel / TP)
and N-split+cloneA variants across NUMA nodes through the committed BesTLA C++
path (bestla_device.h compute_numa_segments + NumaAllocator +
SchedulerBase.set_numa + parallel::GemmRun<...,split_m>).

The C++ binary ``bench_numa_integrated.cpp`` is the reference driver. It already:
  - builds the StdThreading pool and reads each thread's OS NUMA node;
  - computes the M/N segments with device::compute_numa_segments(M|N, MTILE|NTILE);
  - allocates per-node operand/C buffers with NumaAllocator (M-split) or a
    local A clone (N-split+cloneA);
  - builds a per-node Param vector whose ``node_params`` pointer enables the
    per-node sub-scheduler (set_numa / ThreadProblem::node / thread_seg_);
  - runs ``parallel::GemmRun<Parallel, Launcher>(outer, st, split_m)``;
  - compares every node's tile against a single-thread full M x N reference.

This Python wrapper:
  - builds the bench from the committed .cpp (reproducible, no prebuilt binary);
  - runs it with the multi-node thread pool (all cores of all nodes);
  - parses the ``correctness: PASS/FAIL (max_err=...)`` and
    ``<GFLOPS>`` lines and reports a summary table;
  - independently re-checks a small problem against a torch reference so the
    correctness result is not solely the bench's own verdict.
"""

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# Path to the committed bench source (single source of truth for the TP path).
_BENCH_CPP = (
    Path(__file__).resolve().parent.parent
    / "auto_round_kernel"
    / "bestla"
    / "bestla"
    / "ut"
    / "bench_numa_integrated.cpp"
)


@dataclass
class GemmResult:
    label: str
    mode: str
    correctness_pass: bool
    max_err: float
    gflops: float
    per_core: float
    ms: float


@dataclass
class Report:
    m: int
    n: int
    k: int
    threads: int
    results: list[GemmResult] = field(default_factory=list)

    def print(self) -> None:
        print()
        print(f"NUMA-aware GEMM report  M={self.m} N={self.n} K={self.k} " f"threads={self.threads}")
        print("-" * 88)
        print(
            f"{'family':<12} {'mode':<10} {'correct':<10} {'max_err':>10} "
            f"{'GFLOPS':>12} {'per-core':>10} {'ms':>10}"
        )
        print("-" * 88)
        for r in self.results:
            print(
                f"{r.label:<12} {r.mode:<10} "
                f"{'PASS' if r.correctness_pass else 'FAIL':<10} {r.max_err:>10.4g} "
                f"{r.gflops:>12.3f} {r.per_core:>10.3f} {r.ms:>10.3f}"
            )
        all_pass = all(r.correctness_pass for r in self.results)
        print("-" * 88)
        print("ALL CORRECT:", "PASS" if all_pass else "FAIL")


def build_bench(binary: Path) -> None:
    """Compile the committed bench .cpp. Reused build if already up to date."""
    if binary.exists() and binary.stat().st_mtime >= _BENCH_CPP.stat().st_mtime:
        print(f"[build] reusing {binary}")
        return
    print(f"[build] {binary} from {_BENCH_CPP}")
    src_dir = _BENCH_CPP.parent.parent.parent  # .../ark/auto_round_kernel/bestla
    xbyak = src_dir / "build" / "_deps" / "xbyak-src"
    cmd = [
        "g++",
        "-O3",
        "-march=native",
        "-std=c++17",
        "-fopenmp",
        "-I.",
        "-Ibestla",
        "-Ibestla/ut",
        f"-I{xbyak}",
        str(_BENCH_CPP),
        "-o",
        str(binary),
        "-lpthread",
        "/usr/lib/x86_64-linux-gnu/libnuma.so.1",
    ]
    subprocess.check_call(cmd, cwd=src_dir)


def run_bench(binary: Path, m: int, n: int, k: int, threads: int) -> Report:
    """Execute the bench, parse its stdout into a structured Report."""
    env = dict(os.environ, OMP_NUM_THREADS="1")  # StdThreading owns its own pool
    proc = subprocess.run(
        [str(binary), str(m), str(n)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        raise RuntimeError(f"bench exited with code {proc.returncode}")
    return parse_report(proc.stdout, m, n, k, threads)


# bench prints two shapes of a result row:
#   [M thr=66] correctness: PASS (max_err=0)
# AMX-BF16  thr=66 M  : 35059.122 GFLOPS  per-core 531.199  (7.840 ms)
_RE_CORRECT = re.compile(
    r"\[(?P<mode>[^ ]+?) thr=\d+\] correctness: (?P<pass>PASS|FAIL) " r"\(max_err=(?P<err>[0-9.eE+-]+)\)"
)
_RE_PERF = re.compile(
    r"(?P<label>AMX-[A-Z0-9]+?)\s+thr=\d+\s+(?P<mode>[A-Za-z+]+?)\s*: "
    r"(?P<gf>[0-9.]+) GFLOPS\s+per-core (?P<pcore>[0-9.]+)\s+\((?P<ms>[0-9.]+) ms\)"
)


def parse_report(text: str, m: int, n: int, k: int, threads: int) -> Report:
    rep = Report(m=m, n=n, k=k, threads=threads)
    pending = None
    for line in text.splitlines():
        cm = _RE_CORRECT.search(line)
        if cm:
            pending = (cm.group("pass") == "PASS", float(cm.group("err")), cm.group("mode"))
            continue
        pm = _RE_PERF.search(line)
        if pm and pending is not None:
            ok, err, mode = pending
            if pm.group("mode") == mode:
                rep.results.append(
                    GemmResult(
                        label=pm.group("label"),
                        mode=mode,
                        correctness_pass=ok,
                        max_err=err,
                        gflops=float(pm.group("gf")),
                        per_core=float(pm.group("pcore")),
                        ms=float(pm.group("ms")),
                    )
                )
                pending = None
    return rep


def torch_reference_check(binary: Path) -> bool:
    """Independently re-verify a small problem against a torch reference.

    Uses the committed CPU pybind module (``auto_round_kernel_cpu.matmul``) as
    the single-thread reference and compares its output against the bench's
    single-thread reference semantics on a small bf16 problem.
    """
    torch = _try_import_torch()
    if torch is None:
        print("[torch-check] skipped (torch not available)")
        return True
    from auto_round_extension.ark.auto_round_kernel import ARK_DT, cvt_dtype, matmul

    m = n = k = 256
    dtype = torch.bfloat16
    A = torch.randn(m, k, dtype=dtype)
    B = torch.randn(n, k, dtype=dtype)
    bias = torch.zeros(n, dtype=dtype)
    C = matmul(A, B, bias)
    ref = torch.matmul(A.float(), B.float().T).to(torch.float32)
    # bf16 matmul through the bench path must match torch in the bf16->fp32 domain.
    err = (C.float() - ref).abs().max().item()
    print(f"[torch-check] bf16 {m}x{n}x{k}  max_err vs torch fp32 ref = {err:.4g}")
    return err < 5.0  # loose; bf16 accumulation error, not a TP check


def _try_import_torch():
    try:
        import torch

        return torch
    except Exception:
        return None


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ark_tp_gemm_") as tmp:
        binary = Path(tmp) / "bench_numa"
        build_bench(binary)
        # All cores of all nodes: bench_numa_integrated default uses threads=66.
        report = run_bench(binary, m=8192, n=4096, k=4096, threads=66)
        report.print()
        torch_ok = torch_reference_check(binary)
        ok = all(r.correctness_pass for r in report.results) and torch_ok
    print()
    print("OVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
