#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""M=1 W4A16: ARK (split-K4 DPAS / GEMV per dispatch) vs torch oneDNN
int4_gemm_w4a16, across the same K x N grid as the GEMV A/B sweep.

Run inside the container from the ARK directory, with the test dir importable:

    ZE_AFFINITY_MASK=4 PYTHONPATH=$PWD/test python $PWD/pr2676-repro/07_ark_vs_torch_m1.py \
        --blocksize 32,64,128 --runs 512 --warmup 128 --batch 8

ARK takes whatever the installed .so dispatches: split-K4 DPAS is on by
default (see ark_sweep_m1.py:eligible() for the structural rule); ineligible
shapes fall back to GEMV. The `ark_route` column is a *prediction* of the
dispatch — verify actual launches with ARK_VERBOSE=1, without using those
runs for timing.

The torch oneDNN op uses a different packed layout than ARK (a (k//8, n)
int32 blob plus separate scales/zp/bias tensors), so each route builds its
own random weight. Timing is data-independent, but there is no cross-route
accuracy comparison: ARK is checked against its own reference (maxdiff),
torch is timing-only, matching test_woq_s4.py's torch arm.

Timing policy matches the A/B sweep (warmup=128, runs=512, batch=8) so the
ARK column lines up with the sweep's GEMV numbers. M=1, FP16, bias on.
"""

import argparse
import time

import test_woq_s4 as bench
import torch
from ark_sweep_m1 import ELIGIBLE_MAX_N, ELIGIBLE_MIN_KN, ELIGIBLE_TILE_N, K_GRID, MODEL_SHAPES, N_GRID


def ark_eligible(k, n, blocksize):
    """Prediction of the .so dispatch; mirrors ark_sweep_m1.py:eligible()."""
    return (
        n <= ELIGIBLE_MAX_N
        and n % ELIGIBLE_TILE_N == 0
        and k % (4 * max(64, blocksize)) == 0
        and k * n > ELIGIBLE_MIN_KN
    )


def time_ark(n, k, blocksize, batch, runs, warmup):
    activation, packw, bias, ref_c = bench._ark_case(1, n=n, k=k, blocksize=blocksize, with_bias=True)
    act_set = bench._repeat_activation(activation, batch)
    pack_set = bench._repeat_ark_blob(packw, batch)
    out_set = torch.empty(batch, 1, n, dtype=activation.dtype, device=activation.device)

    def call(i):
        idx = i % batch
        return bench.ark.woqgemm(
            act_set[idx],
            pack_set[idx],
            bias,
            n,
            k,
            blocksize,
            bench.COMPUTE_TYPE,
            bench.WEIGHT_TYPE,
            bench.SCALE_TYPE,
            bench.ASYM,
            out=out_set[idx],
        )

    out, dur = bench._benchmark_loop(call, runs, warmup)
    maxdiff = float((out.cpu() - ref_c).abs().max())
    return dur, maxdiff


def time_torch(n, k, blocksize, batch, runs, warmup):
    weight, scales, zero_points, bias = bench._torch_int4_case(n=n, k=k, blocksize=blocksize)
    activation = torch.randn(1, k, dtype=bench.DTYPE, device=bench.DEVICE) - 0.5
    act_set = bench._repeat_activation(activation, batch)
    weight_set = bench._repeat_nt_weight(weight, batch)

    def call(i):
        idx = i % batch
        return torch.ops._xpu_C.int4_gemm_w4a16(
            act_set[idx], weight_set[idx], bias, scales, zero_points, blocksize, None
        )

    _, dur = bench._benchmark_loop(call, runs, warmup)
    return dur


def main():
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        print("No XPU device; nothing to do.")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--blocksize", default="32,64,128", help="comma-separated group sizes, e.g. 32,64,128")
    p.add_argument("--runs", type=int, default=512)
    p.add_argument("--warmup", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--only", default="", help="e.g. 4096x8192,5120x14336")
    args = p.parse_args()
    args.blocksizes = [int(x) for x in args.blocksize.split(",") if x]
    for bs in args.blocksizes:
        if bs not in (32, 64, 128):
            raise SystemExit(f"blocksize {bs} not in (32,64,128)")

    torch_ok = bench._register_xpu_ops()

    shapes = {(k, n) for k in K_GRID for n in N_GRID} | set(MODEL_SHAPES)
    if args.only:
        wanted = set()
        for tok in args.only.split(","):
            a, b = tok.strip().lower().split("x")
            wanted.add((int(a), int(b)))
        shapes &= wanted
    shapes = sorted(shapes)

    dev = torch.xpu.current_device()
    print(
        f"ark vs torch oneDNN: {len(shapes)} shapes, blocksizes={args.blocksizes}, "
        f"device={torch.xpu.get_device_name(dev)} "
        f"({hex(torch.xpu.get_device_properties(dev).device_id)})"
    )
    print(
        "columns: shape=KxN (M=1) | ark_route=predicted dispatch (ELIG=>split-K4 else GEMV) | "
        "ark_ms / torch_ms = wall-clock ms/call (same weight per route, bias on) | "
        "spd=ark/torch (>1 ARK faster) | gflops=2*N*K/dur | maxdiff=ARK max|out-ref| "
        "(one-shot, not timed)"
    )

    for bs in args.blocksizes:
        print(
            f"\n########## blocksize={bs}  bias=ON  warmup={args.warmup} "
            f"runs={args.runs} batch={args.batch} ##########"
        )
        for k, n in shapes:
            if k % bs or n % bs:
                print(f"  skip {k}x{n}: not divisible by blocksize {bs}")
                continue
            ark_dur, maxdiff = time_ark(n, k, bs, args.batch, args.runs, args.warmup)
            if torch_ok:
                torch_dur = time_torch(n, k, bs, args.batch, args.runs, args.warmup)
                spd = ark_dur / torch_dur
                row = (
                    f"  {k:6d}x{n:<6d} {'ELIG' if ark_eligible(k, n, bs) else '----'}  "
                    f"ark {ark_dur * 1e3:7.4f}ms  torch {torch_dur * 1e3:7.4f}ms  "
                    f"spd {spd:5.3f}x  GFLOPS ark {2.0 * n * k / ark_dur / 1e9:7.2f} / "
                    f"torch {2.0 * n * k / torch_dur / 1e9:7.2f}  maxdiff {maxdiff:7.4f}"
                )
            else:
                row = (
                    f"  {k:6d}x{n:<6d} {'ELIG' if ark_eligible(k, n, bs) else '----'}  "
                    f"ark {ark_dur * 1e3:7.4f}ms  torch      n/a  maxdiff {maxdiff:7.4f}"
                )
            print(row)
    print("\ndone.")


if __name__ == "__main__":
    main()
