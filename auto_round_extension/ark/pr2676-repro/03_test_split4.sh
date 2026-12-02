#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 03_test_split4.sh — Run the PR's split-K4 correctness tests.
# Run INSIDE the container (after 01 + 02):
#   bash .../pr2676-repro/03_test_split4.sh
# Uses the installed ARK .so. Run from a neutral cwd so the installed
# auto_round_kernel package (with the .so) is imported, not the source dir.
set -euo pipefail
TD=$(find /zhenzhong/repo/vllm_ark_moe_s4_perf -type d -path "*ark/test" 2>/dev/null | head -1)
cd /tmp
export PYTHONPATH="$TD${PYTHONPATH:+:$PYTHONPATH}"
export ZE_AFFINITY_MASK=0
python -P -m pytest -q "$TD/test_woq_s4.py" -k "split4" -s
