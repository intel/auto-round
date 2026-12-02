#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""M=1 W4A16 sweep for PR #2676 (ARK_WOQ_S4_DPAS_SPLIT_K4_M1).

For every shape in a K x N grid plus the real model shapes, builds the packed
INT4 weight ONCE, then times the flag-OFF (GEMV) and the default (split-K4 if
eligible, GEMV otherwise) arms on the same blob and prints one A/B comparison
table per blocksize. M=1, FP16, symmetric INT4, group-major FP16 scales.

The split-K4 route is enabled by default; ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0
explicitly disables it (force GEMV). The flag is read by the .so on every
dispatch (getenv), so toggling os.environ between arms works in a single
process.

Timing arms use NO bias by default: a torch.empty(0) tensor has data_ptr()==0
(a null pointer), so the kernel's `if (output_bias != nullptr)` branch is
skipped. Pass --with-bias to time the production bias path instead. The
maxdiff accuracy column always uses the real bias tensor (one-shot, not timed).

Column legend (also printed at the top of every table):
    shape      K x N   (K = input features, N = output features; M fixed at 1)
    elig       whether the default split-K4 rule selects this shape for this
               blocksize (structural + amortization floor):
                   N<=65536 (kWoqS4SplitK4MaxN) and N%128==0 and
                   K%(4*max(64,blocksize))==0) and K*N > 16*1024*1024
                   (packed weight > 8 MiB, kWoqS4SplitK4MinKN).
               True  => the default arm runs split-K4; False => it runs GEMV.
    off_ms     wall-clock ms per call, flag "0"   -> always GEMV (no bias).
    on_ms      wall-clock ms per call, flag unset -> split-K4 if elig else GEMV.
    speedup    off_ms / on_ms.  > 1.000  => split-K4 is faster than GEMV.
    gflops_on  2*M*N*K / on_ms  with M=1 (achieved FLOPS of the flag-on arm).
    maxdiff    max |out - ref| from the one-shot bias accuracy check (NOT timed).
    note       "both GEMV (not eligible)" / "eligible, no gain" / (blank).

Usage (inside the container):
    python ark_sweep_m1.py [--blocksize 32,64,128] [--runs 512] [--warmup 128]
                           [--only 4096x4096,4096x8192] [--no-model-shapes]
                           [--with-bias] [--batch 8]
"""

import argparse
import os
import time

import test_woq_s4 as bench
import torch

# K x N grid (cartesian). Eligibility is structural + a minimum K*N floor:
# N<=65536, N%128==0, K%(4*max(64,blocksize))==0, and K*N > 16*1024*1024.
# 2048 / 4608 / 4160 probe the edges (4160 is off-tile -> ineligible; the
# small K*N shapes are below the 8 MiB floor -> ineligible).
K_GRID = [2048, 4096, 4608, 8192, 12288, 14336, 16384]
N_GRID = [2048, 4096, 4160, 8192, 12288, 14336, 16384]
# Real Qwen3.6-27B linear shapes that fall outside the grid.
MODEL_SHAPES = [
    (5120, 14336),
    (5120, 34816),  # gate_up: N=34816, eligible (N<=65536, %128==0, K*N well above floor)
    (6144, 5120),
    (17408, 5120),
    (14336, 8192),
    (14336, 12288),
    (14336, 16384),
]
MAX_KB = 1024 * 1024 * 1024  # weight blob cap per shape (MiB-safe)
ELIGIBLE_MAX_N = 65536
ELIGIBLE_TILE_N = 128
# Must mirror kWoqS4SplitK4MinKN in xpu_wrapper.hpp. Split-K4 is on by
# default; this is the minimum K*N for which it is kept (packed weight > 8 MiB).
ELIGIBLE_MIN_KN = 16 * 1024 * 1024

LEGEND = (
    "columns: shape=KxN (M=1) | elig=split-K4 rule selects this shape "
    "(N<=65536, N%128==0, K%(4*max(64,bs))==0, K*N>16*1024*1024; True=>split-K4 "
    "else GEMV) | off_ms=flag OFF ms/call (always GEMV, no bias) | "
    "on_ms=flag ON ms/call (split-K4 if elig else GEMV) | "
    "speedup=off/on (>1 split-K4 faster) | gflops_on=2*N*K/on_ms (M=1) | "
    "maxdiff=max|out-ref| from the one-shot bias accuracy check (not timed)"
)


def eligible(k, n, blocksize):
    """Predict whether the flag would route this shape to split-K4.

    Mirrors the dispatch in xpu_wrapper.hpp::woq_try_s4_dpas_split4. The
    split-K4 path is enabled by default and is subject to the structural
    constraints (scratch safety cap N <= 65536, tile alignment N % 128,
    K-split alignment k % 4*max(64,blocksize)) plus a minimum K*N floor:
    below it (packed weight <= 8 MiB) the 4-kernel + 1 MiB scratch cost is
    not amortized and the shape is kept on GEMV. Symmetric INT4, FP16
    scale/output, and the DPAS scale layout are already guaranteed by the
    sweep's _ark_case construction.
    """
    return (
        n <= ELIGIBLE_MAX_N
        and n % ELIGIBLE_TILE_N == 0
        and k % (4 * max(64, blocksize)) == 0
        and k * n > ELIGIBLE_MIN_KN
    )


def weight_bytes(k, n, blocksize, dtype=torch.float16):
    return n * k // 2 + (k // blocksize) * n * torch.empty((), dtype=dtype).element_size()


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


def time_arm(n, k, blocksize, batch, runs, warmup, flag, bias, act_set, pack_set, out_set):
    os.environ[bench.M1_SPLIT4_SWITCH] = str(int(flag))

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


def sweep_blocksize(blocksize, shapes, args, device):
    print(
        f"\n########## blocksize={blocksize}  "
        f"bias={'on' if args.with_bias else 'NONE (timing)'}  "
        f"warmup={args.warmup} runs={args.runs} batch={args.batch} ##########"
    )
    print(LEGEND)
    rows = []
    for k, n in shapes:
        wb = weight_bytes(k, n, blocksize)
        if wb > MAX_KB:
            print(f"  skip {k}x{n}: weight {wb / 1e6:.1f} MiB > cap")
            continue
        if k % blocksize or n % blocksize:
            print(f"  skip {k}x{n}: not divisible by blocksize {blocksize}")
            continue
        activation, packw, bias_real, ref_c = bench._ark_case(1, n=n, k=k, blocksize=blocksize)
        # timing bias: null (torch.empty(0) -> data_ptr 0) unless --with-bias
        bias = bias_real if args.with_bias else torch.empty(0, dtype=activation.dtype, device=activation.device)
        act_set = bench._repeat_activation(activation, args.batch)
        pack_set = bench._repeat_ark_blob(packw, args.batch)
        out_set = torch.empty(args.batch, 1, n, dtype=activation.dtype, device=activation.device)

        dur_off = time_arm(n, k, blocksize, args.batch, args.runs, args.warmup, 0, bias, act_set, pack_set, out_set)
        dur_on = time_arm(n, k, blocksize, args.batch, args.runs, args.warmup, 1, bias, act_set, pack_set, out_set)

        # one accuracy check per shape (always with the real bias tensor)
        os.environ[bench.M1_SPLIT4_SWITCH] = "0"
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

        elig = eligible(k, n, blocksize)
        flops = 2.0 * n * k
        print(
            f"  {k:6d}x{n:<6d} {'ELIG' if elig else '----'}  "
            f"off {dur_off * 1e3:7.4f}ms  on {dur_on * 1e3:7.4f}ms  "
            f"spd {dur_off / dur_on:5.3f}x  GFLOPS_on {flops / dur_on / 1e9:7.2f}  "
            f"maxdiff {maxdiff:7.4f}" + ("" if finite else "  NON-FINITE!")
        )
        rows.append((k, n, elig, dur_off, dur_on, maxdiff, finite))

    print(f"\n{'=' * 92}")
    print(
        f"{'shape':>13}  {'elig':>5}  {'off ms':>8}  {'on ms':>8}  "
        f"{'speedup':>8}  {'gflops_on':>9}  {'maxdiff':>8}  {'note'}"
    )
    print(f"{'-' * 92}")
    for k, n, elig, dur_off, dur_on, maxdiff, finite in rows:
        sp = dur_off / dur_on
        if not elig and abs(dur_on - dur_off) / dur_off < 0.05:
            note = "both GEMV (not eligible)"
        elif elig and abs(dur_on - dur_off) / dur_off < 0.05:
            note = "eligible, no measurable gain"
        else:
            note = ""
        print(
            f"{k:6d}x{n:<6d}  {elig!s:>5}  {dur_off * 1e3:8.4f}  "
            f"{dur_on * 1e3:8.4f}  {sp:8.3f}x  {2.0 * n * k / dur_on / 1e9:9.2f}  "
            f"{maxdiff:8.4f}  {note}"
        )
    print(f"{'=' * 92}")
    return rows


def main():
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        print("No XPU device; nothing to do.")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--blocksize", default="32,64,128", help="comma-separated group sizes, e.g. 32,64,128")
    p.add_argument("--runs", type=int, default=512)
    p.add_argument("--warmup", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--only", default="")
    p.add_argument("--no-model-shapes", action="store_true")
    p.add_argument("--with-bias", action="store_true", help="time the production bias path (default: no-bias timing)")
    args = p.parse_args()
    args.blocksizes = [int(x) for x in args.blocksize.split(",") if x]
    for bs in args.blocksizes:
        if bs not in (32, 64, 128):
            raise SystemExit(f"blocksize {bs} not in (32,64,128)")

    shapes = shape_list(args)
    dev = torch.xpu.current_device()
    print(
        f"sweep: {len(shapes)} shapes, blocksizes={args.blocksizes}, "
        f"device={torch.xpu.get_device_name(dev)} "
        f"({hex(torch.xpu.get_device_properties(dev).device_id)})"
    )

    for bs in args.blocksizes:
        sweep_blocksize(bs, shapes, args, dev)
    print("done.")


if __name__ == "__main__":
    main()
