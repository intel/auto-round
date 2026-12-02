#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 02_install_ark_xpu.sh — Install the freshly built .so into the venv.
# Run INSIDE the container after 01_build_ark_xpu.sh:
#   bash .../pr2676-repro/02_install_ark_xpu.sh
# Backs up the pre-PR .so first (so you can restore it).
set -euo pipefail
B=/root/pr2676_xbuild
VENV=/opt/venv/lib/python3.12/site-packages/auto_round_kernel
SRC=$(ls "$B"/auto_round_kernel_xpu*.so)
BASE=$(basename "$SRC")
cp -v "$VENV/$BASE" "$VENV/$BASE.bak.pr2676"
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
