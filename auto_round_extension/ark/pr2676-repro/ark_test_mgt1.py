#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""M=2..8 W4A16 split-K4 correctness for the PR #2676 extension.

For each M in {2,3,4,5,6,7,8} and each group size in {32,64,128}, build a
packed INT4 weight, run woqgemm with ARK_WOQ_S4_DPAS_MGT1=split4, and check the
output against the torch reference that _ark_case already computes. The M=1
escape hatch is forced off so the M>1 policy is the only thing that changes the
route. The output-guards (tile_m - m leading rows) are asserted untouched.

Usage (inside the container):
    python ark_test_mgt1.py [--m 2,3,4,5,6,7,8] [--n 4096] [--k 4096]
"""

import argparse
import os

import test_woq_s4 as bench
import torch

M1_SWITCH = "ARK_WOQ_S4_DPAS_SPLIT_K4_M1"
MGT1_SWITCH = "ARK_WOQ_S4_DPAS_MGT1"


def run_one(m, n, k, blocksize):
    os.environ[M1_SWITCH] = "0"
    # Honor an externally-exported ARK_WOQ_S4_DPAS_MGT1 (e.g. the verify script
    # runs the k32 baseline arm); otherwise default to the split4 candidate.
    os.environ.setdefault(MGT1_SWITCH, "split4")
    activation, packw, bias, ref_c = bench._ark_case(m, n=n, k=k, blocksize=blocksize)
    actual = bench._ark_woqgemm_with_output_guard(activation, packw, bias, n, k, blocksize)
    torch.testing.assert_close(actual, ref_c, rtol=0.1, atol=2.0)
    finite = bool(torch.isfinite(actual.float()).all())
    assert finite, f"m={m} n={n} k={k} bs={blocksize}: non-finite output"
    return float((actual - ref_c).abs().max())


def main():
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        print("No XPU device; nothing to do.")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--m", default="2,3,4,5,6,7,8")
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--k", type=int, default=4096)
    args = p.parse_args()
    m_values = [int(x) for x in args.m.split(",") if x]

    n_passed = 0
    for m in m_values:
        for bs in (32, 64, 128):
            if args.k % bs or args.n % bs:
                continue
            maxdiff = run_one(m, args.n, args.k, bs)
            n_passed += 1
            print(f"  PASS  m={m} n={args.n} k={args.k} bs={bs}  maxdiff={maxdiff:.4f}")
    print(f"\n{n_passed} passed.")


if __name__ == "__main__":
    main()
