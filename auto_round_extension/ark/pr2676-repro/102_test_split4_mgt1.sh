#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 102_test_split4_mgt1.sh — M=2..8 split-K4 correctness.
# Run INSIDE the container (after 100 + 101):
#   bash .../auto-round-m/auto_round_extension/ark/pr2676-repro/102_test_split4_mgt1.sh
set -u
TD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -path "*ark/test" 2>/dev/null | head -1)
RD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -name pr2676-repro 2>/dev/null | head -1)
cd /tmp
export PYTHONPATH="$TD${PYTHONPATH:+:$PYTHONPATH}"
python -P "$RD/ark_test_mgt1.py" "$@"
