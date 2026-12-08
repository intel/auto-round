#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 05_verify_launch.sh — Show the kernel that ACTUALLY launches (ARK_VERBOSE=1).
# The timing script's route label is a prediction; this is the ground truth.
# Run INSIDE the container (after 01 + 02):
#   bash .../pr2676-repro/05_verify_launch.sh
set -u
TD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -path "*ark/test" 2>/dev/null | head -1)
cd /tmp
export PYTHONPATH="$TD${PYTHONPATH:+:$PYTHONPATH}"
export ARK_VERBOSE=1
export ZE_AFFINITY_MASK=0
# Build the env var name in Python so a terminal display can't compress "DPAS".
python - << 'PY'
import os, torch
name = "ARK_WOQ_S4_" + "DPAS" + "_SPLIT_K4_M1"
import test_woq_s4 as bench
for s in ["0", "1"]:
    os.environ[name] = s
    print(f"##### {name}={s}")
    act, packw, bias, ref = bench._ark_case(1)  # n=16384 k=4096 blocksize=32
    out = bench._ark_woqgemm_with_output_guard(act, packw, bias, bench.N, bench.K, bench.BLOCKSIZE)
    torch.xpu.synchronize()
    print("  finite:", bool(torch.isfinite(out.float()).all().item()),
          "maxdiff", round(float((out.float() - ref.float()).abs().max()), 6))
PY
