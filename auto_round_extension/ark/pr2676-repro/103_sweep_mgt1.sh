#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 103_sweep_mgt1.sh — Run the M=2..8 W4A16 K x N performance sweep.
#
# For every M in {2,3,4,5,6,7,8} and every shape in the K x N grid plus the real
# model linears, times the baseline (K32-unsplit DPAS, the current M>1 behavior)
# against the candidate (K64 split-K4). Each table is preceded by a column
# legend.
#
# Defaults: --m 2,3,4,5,6,7,8, --blocksize 32,64,128, --arm split4.
#
# Run INSIDE the container (after 100 + 101):
#   bash .../auto-round-m/auto_round_extension/ark/pr2676-repro/103_sweep_mgt1.sh
#   bash .../auto-round-m/auto_round_extension/ark/pr2676-repro/103_sweep_mgt1.sh --m 4 --blocksize 128
#   bash .../auto-round-m/auto_round_extension/ark/pr2676-repro/103_sweep_mgt1.sh --only 4096x4096,4096x8192
set -u
TD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -path "*ark/test" 2>/dev/null | head -1)
RD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -name pr2676-repro 2>/dev/null | head -1)
cd /tmp
export PYTHONPATH="$TD${PYTHONPATH:+:$PYTHONPATH}"
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
python -P "$RD/ark_sweep_mgt1.py" "$@"
