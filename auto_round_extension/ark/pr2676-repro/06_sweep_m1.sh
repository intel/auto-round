#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 06_sweep_m1.sh — Run the M=1 W4A16 K x N performance sweep.
#
# Runs every shape in K x N (grid: K in {2048,4096,4608,8192,12288,14336,16384},
# N in {2048,4096,4160,8192,12288,14336,16384}) plus the real model shapes,
# A/B (flag off = GEMV vs flag on = split-K4 if eligible). Each table is
# preceded by a legend line explaining every column.
#
# Defaults: --blocksize 32,64,128 (group sizes 32/64/128, the full set).
#           Timing arms use NO bias (torch.empty(0) -> null ptr, kernel skips
#           the bias branch). Pass --with-bias to time the production bias path.
#
# Run INSIDE the container (after 01 + 02):
#   bash .../pr2676-repro/06_sweep_m1.sh                     # full sweep
#   bash .../pr2676-repro/06_sweep_m1.sh --blocksize 128     # one group size
#   bash .../pr2676-repro/06_sweep_m1.sh --with-bias --runs 1000
#   bash .../pr2676-repro/06_sweep_m1.sh --only 4096x4096,4096x8192
#
# The sweep needs test_woq_s4.py on PYTHONPATH; this wrapper finds the test
# dir and the installed ARK .so and cds to a neutral dir so the installed
# auto_round_kernel package (not the source dir without the .so) is imported.
set -u
TD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -path "*ark/test" 2>/dev/null | head -1)
RD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -name pr2676-repro 2>/dev/null | head -1)
cd /tmp
export PYTHONPATH="$TD${PYTHONPATH:+:$PYTHONPATH}"
python -P "$RD/ark_sweep_m1.py" "$@"
