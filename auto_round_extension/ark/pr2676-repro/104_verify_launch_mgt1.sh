#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 104_verify_launch_mgt1.sh — Confirm the actually-launched kernel for M>1 split4
# (ARK_VERBOSE=1). The route label printed by the test is a prediction; the
# [ARK_WOQ_S4_DPAS] launch line is authoritative.
# Run INSIDE the container (after 100 + 101):
#   bash .../auto-round-m/auto_round_extension/ark/pr2676-repro/104_verify_launch_mgt1.sh [M]
set -u
TD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -path "*ark/test" 2>/dev/null | head -1)
RD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -name pr2676-repro 2>/dev/null | head -1)
cd /tmp
export PYTHONPATH="$TD${PYTHONPATH:+:$PYTHONPATH}"
M=${1:-4}
export ZE_AFFINITY_MASK=0
echo "===== M=$M  baseline (ARK_WOQ_S4_DPAS_MGT1=k32) ====="
ARK_VERBOSE=1 ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0 ARK_WOQ_S4_DPAS_MGT1=k32 \
  python -P "$RD/ark_test_mgt1.py" --m "$M" --n 4096 --k 4096 2>&1 | grep -E "launch:|PASS"
echo "===== M=$M  candidate (ARK_WOQ_S4_DPAS_MGT1=split4) ====="
ARK_VERBOSE=1 ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0 ARK_WOQ_S4_DPAS_MGT1=split4 \
  python -P "$RD/ark_test_mgt1.py" --m "$M" --n 4096 --k 4096 2>&1 | grep -E "launch:|PASS"
