#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 04_bench_m1.sh — M=1 W4A16 GEMV vs split-K4 benchmark (flag 0 then 1).
# Run INSIDE the container (after 01 + 02):
#   bash .../pr2676-repro/04_bench_m1.sh
# Shape: M=1, K=4096, N=16384, group32, FP16, bias, preallocated output
# (the shape the PR targets). The printed route label is a prediction — use
# 05_verify_launch.sh for the actual launched kernel.
set -u
TD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -path "*ark/test" 2>/dev/null | head -1)
cd /tmp
export PYTHONPATH="$TD${PYTHONPATH:+:$PYTHONPATH}"
export ZE_AFFINITY_MASK=0
for s in 0 1; do
  printf '===== split-K4 switch=%s =====\n' "$s"
  ARK_VERBOSE=2 ARK_WOQ_S4_DPAS_SPLIT_K4_M1="$s" \
  python -P -c "import test_woq_s4 as bench; bench.M_VALUES=[1]; bench.run_ark_woqgemm()"
done
