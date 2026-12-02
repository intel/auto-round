#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 101_install_ark_mgt1.sh — Install the freshly built M>1 split-K4 .so into the
# venv. Run INSIDE the container after 100_build_ark_mgt1.sh:
#   bash .../auto-round-m/auto_round_extension/ark/pr2676-repro/101_install_ark_mgt1.sh
# Backs up the pre-extension .so first (restore it by copying the .bak back).
set -euo pipefail
B=/root/ark_mgt1_xbuild
VENV=/opt/venv/lib/python3.12/site-packages/auto_round_kernel
SRC=$(ls "$B"/auto_round_kernel_xpu*.so)
BASE=$(basename "$SRC")
cp -v "$VENV/$BASE" "$VENV/$BASE.bak.pre_mgt1"
cp -v "$SRC" "$VENV/$BASE"
echo "=== installed ==="
ls -la "$VENV/$BASE"
echo "=== verify import ==="
python -c "
import importlib.util, torch, glob
so=glob.glob('/opt/venv/lib/python3.12/site-packages/auto_round_kernel/auto_round_kernel_xpu*.so')[0]
spec=importlib.util.spec_from_file_location('auto_round_kernel_xpu', so)
lib=importlib.util.module_from_spec(spec); spec.loader.exec_module(lib)
print('.so loaded OK, woqgemm:', hasattr(lib,'woqgemm'))
"
