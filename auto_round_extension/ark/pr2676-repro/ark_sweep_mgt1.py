#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""M=2..8 W4A16 sweep for the PR #2676 split-K4 extension (M>1).

For every M in {2,3,4,5,6,7,8} and every shape in a K x N grid (plus the real
model linears), build the packed INT4 weight ONCE and time two arms on the same
blob, printing one A/B table per blocksize:

  baseline  ARK_WOQ_S4_DPAS_MGT1=k32     -> the pre-existing unsplit DPAS
                                            (M<=4 -> m4_n128 K32, M<=8 -> m8_n128 K32)
                                            This is what M>1 does today.
  candidate ARK_WOQ_S4_DPAS_MGT1=split4  -> K64 split-K4 (M<=4 -> m4_n128_k64_split4,
                                            M<=8 -> m8_n128_k64_split4).
  (optional k64 -> K64 unsplit, only present in builds that compile it)

The OLD .so (pre-extension) ignores ARK_WOQ_S4_DPAS_MGT1, so on an un-updated
build every arm reports the same K32-unsplit number -- that is the clean
baseline. After rebuilding with the extension, the split4 (and k64) arms take
effect and the A/B is meaningful.

M>1, FP16, symmetric INT4, group-major FP16 scales. Timing arms use NO bias
(torch.empty(0) -> data_ptr 0 -> the kernel skips its bias branch). The one-shot
accuracy column always uses the real bias tensor.

Column legend (also printed at the top of every table):
    shape     K x N
    off_ms    baseline (K32 unsplit) wall-clock ms/call
    on_ms     candidate (split4, or k64 if --arm k64) ms/call
    speedup   off/on  (> 1.000 -> candidate is faster than baseline)
    gflops_on 2*M*N*K / on_ms
    maxdiff   max |out - ref| from the one-shot bias accuracy check (not timed)

Usage (inside the container):
    python ark_sweep_mgt1.py [--m 2,3,4,5,6,7,8] [--blocksize 32,64,128]
        [--runs 512] [--warmup 128] [--batch 8] [--arm split4|k64]
        [--only 4096x4096,4096x8192] [--no-model-shapes]
"""

import argparse
import os
import time

import test_woq_s4 as bench
import torch

M1_SWITCH = "ARK_WOQ_S4_DPAS_SPLIT_K4_M1"  # M=1 escape hatch (kept off here)
MGT1_SWITCH = "ARK_WOQ_S4_DPAS_MGT1"  # M>1 policy: k32 | k64 | split4

# K x N grid. Keep it identical to the M=1 sweep so the numbers line up.
K_GRID = [2048, 4096, 4608, 8192, 12288, 14336, 16384]
N_GRID = [2048, 4096, 8192, 12288, 14336, 16384]
MODEL_SHAPES = [
    (5120, 14336),
    (5120, 34816),
    (6144, 5120),
    (17408, 5120),
    (14336, 8192),
    (14336, 12288),
    (14336, 16384),
]
MAX_KB = 1024 * 1024 * 1024

LEGEND = (
    "columns: shape=KxN | off_ms=baseline K32-unsplit ms/call (no bias) | "
    "on_ms=candidate ms/call | speedup=off/on (>1 candidate faster) | "
    "gflops_on=2*M*N*K/on_ms | maxdiff=max|out-ref| one-shot bias check (not timed)"
)


def shape_list(args):
    shapes = {(k, n) for k in K_GRID for n in N_GRID}
    if not args.no_model_shapes:
        shapes.update(MODEL_SHAPES)
    if args.only:
        wanted = set()
        for tok in args.only.split(","):
            a, b = tok.strip().lower().split("x")
            wanted.add((int(a), int(b)))
        shapes &= wanted
    return sorted(shapes)


def time_arm(m, n, k, blocksize, batch, runs, warmup, policy, bias, act_set, pack_set, out_set):
    # Force the M=1 escape hatch off so the M>1 policy under test is the only
    # thing that can change the route.
    os.environ[M1_SWITCH] = "0"
    os.environ[MGT1_SWITCH] = policy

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

    for i in range(warmup):
        call(i)
    torch.xpu.synchronize()
    t0 = time.perf_counter()
    for i in range(runs):
        call(i)
    torch.xpu.synchronize()
    return (time.perf_counter() - t0) / runs


def sweep_blocksize(m, blocksize, shapes, args, device):
    print(
        f"\n########## M={m} blocksize={blocksize} "
        f"bias=NONE(warm) warmup={args.warmup} runs={args.runs} "
        f"batch={args.batch} arm={args.arm} ##########"
    )
    print(LEGEND)
    rows = []
    for k, n in shapes:
        wb = n * k // 2 + (k // blocksize) * n * 2
        if wb > MAX_KB:
            print(f"  skip {k}x{n}: weight {wb / 1e6:.1f} MiB > cap")
            continue
        if k % blocksize or n % blocksize:
            print(f"  skip {k}x{n}: not divisible by blocksize {blocksize}")
            continue
        activation, packw, bias_real, ref_c = bench._ark_case(m, n=n, k=k, blocksize=blocksize)
        bias = torch.empty(0, dtype=activation.dtype, device=activation.device)
        act_set = bench._repeat_activation(activation, args.batch)
        pack_set = bench._repeat_ark_blob(packw, args.batch)
        out_set = torch.empty(args.batch, m, n, dtype=activation.dtype, device=activation.device)

        dur_off = time_arm(
            m, n, k, blocksize, args.batch, args.runs, args.warmup, "k32", bias, act_set, pack_set, out_set
        )
        dur_on = time_arm(
            m, n, k, blocksize, args.batch, args.runs, args.warmup, args.arm, bias, act_set, pack_set, out_set
        )

        os.environ[M1_SWITCH] = "0"
        os.environ[MGT1_SWITCH] = "k32"
        bench.ark.woqgemm(
            act_set[0],
            pack_set[0],
            bias_real,
            n,
            k,
            blocksize,
            bench.COMPUTE_TYPE,
            bench.WEIGHT_TYPE,
            bench.SCALE_TYPE,
            bench.ASYM,
            out=out_set[0],
        )
        torch.xpu.synchronize()
        out0 = out_set[0].cpu()
        ref0 = ref_c.cpu()
        maxdiff = float((out0 - ref0).abs().max())
        finite = bool(torch.isfinite(out0.float()).all())

        flops = 2.0 * m * n * k
        print(
            f"  {k:6d}x{n:<6d}  off {dur_off * 1e3:7.4f}ms  "
            f"on {dur_on * 1e3:7.4f}ms  spd {dur_off / dur_on:5.3f}x  "
            f"GFLOPS_on {flops / dur_on / 1e9:7.2f}  maxdiff {maxdiff:7.4f}" + ("" if finite else "  NON-FINITE!")
        )
        rows.append((k, n, dur_off, dur_on, maxdiff, finite))

    print(f"\n{'=' * 92}")
    print(f"{'shape':>13}  {'off ms':>8}  {'on ms':>8}  {'speedup':>8}  " f"{'gflops_on':>9}  {'maxdiff':>8}  {'note'}")
    print(f"{'-' * 92}")
    for k, n, dur_off, dur_on, maxdiff, finite in rows:
        sp = dur_off / dur_on
        note = "no measurable change" if abs(dur_on - dur_off) / dur_off < 0.05 else ""
        print(
            f"{k:6d}x{n:<6d}  {dur_off * 1e3:8.4f}  {dur_on * 1e3:8.4f}  "
            f"{sp:8.3f}x  {2.0 * m * n * k / dur_on / 1e9:9.2f}  "
            f"{maxdiff:8.4f}  {note}"
        )
    print(f"{'=' * 92}")
    return rows


def main():
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        print("No XPU device; nothing to do.")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--m", default="2,3,4,5,6,7,8", help="comma-separated M values, e.g. 2,4,8")
    p.add_argument("--blocksize", default="32,64,128")
    p.add_argument("--runs", type=int, default=512)
    p.add_argument("--warmup", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--arm", default="split4", choices=["split4", "k64"])
    p.add_argument("--only", default="")
    p.add_argument("--no-model-shapes", action="store_true")
    args = p.parse_args()
    args.m_values = [int(x) for x in args.m.split(",") if x]
    args.blocksizes = [int(x) for x in args.blocksize.split(",") if x]
    for bs in args.blocksizes:
        if bs not in (32, 64, 128):
            raise SystemExit(f"blocksize {bs} not in (32,64,128)")

    shapes = shape_list(args)
    dev = torch.xpu.current_device()
    print(
        f"sweep M>1: m={args.m_values}, {len(shapes)} shapes, "
        f"blocksizes={args.blocksizes}, device="
        f"{torch.xpu.get_device_name(dev)} "
        f"({hex(torch.xpu.get_device_properties(dev).device_id)})"
    )

    for m in args.m_values:
        for bs in args.blocksizes:
            sweep_blocksize(m, bs, shapes, args, dev)
    print("done.")


if __name__ == "__main__":
    main()
