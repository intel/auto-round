#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 100_build_ark_mgt1.sh — Compile the M>1 split-K4 extension of the XPU ARK .so.
#
# Run INSIDE the vllm-zhenzhong-moe container:
#   bash .../auto-round-m/auto_round_extension/ark/pr2676-repro/100_build_ark_mgt1.sh
#
# Identical to 01_build_ark_xpu.sh except the source tree is auto-round-m
# (branch zhenzhong/dense-woq-small-m-dpas-2) and the build dir is /root/ark_mgt1_xbuild.
# Offline: reuses the cached pybind11 / sycl-tla (CUTLASS 4.2.1) / xbyak deps.
set -euo pipefail

set +u
if [ -f /opt/gfx-deps/dpcpp/setvars.sh ]; then
  source /opt/gfx-deps/dpcpp/setvars.sh --force
elif [ -f /opt/intel/oneapi/setvars.sh ]; then
  source /opt/intel/oneapi/setvars.sh --force
else
  echo "FATAL: no setvars.sh found" >&2; exit 1
fi
set -u

if [ -d /zhenzhong/repo/vllm_ark_moe_s4_perf ]; then
  PREFIX=/zhenzhong
elif [ -d /home/zhenzhong/repo/vllm_ark_moe_s4_perf ]; then
  PREFIX=/home/zhenzhong
else
  echo "FATAL: cannot find vllm_ark_moe_s4_perf" >&2; exit 1
fi
echo "Using mount prefix: $PREFIX"

SRC="$PREFIX/repo/vllm_ark_moe_s4_perf/auto-round-m/auto_round_extension/ark/auto_round_kernel"
[ -d "$SRC" ] || { echo "FATAL: SRC not found: $SRC" >&2; exit 1; }
B=/root/ark_mgt1_xbuild

DEPS="$PREFIX/repo/vllm_ark_moe/pr64399-repro.Rs6nEq/ark-build/_deps"
[ -d "$DEPS" ] || { echo "FATAL: DEPS not found: $DEPS" >&2; exit 1; }

rm -rf "$B"
cmake -S "$SRC" -B "$B" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=icx \
  -DARK_XPU=ON \
  -DARK_RESCALE=ON \
  -DARK_DNNL=OFF \
  -DARK_JOINT_MATRIX=OFF \
  -DARK_SYCL_TLA=ON \
  -DDPCPP_SYCL_TARGET=bmg \
  -DFETCHCONTENT_SOURCE_DIR_PYBIND11="$DEPS/pybind11-src" \
  -DFETCHCONTENT_SOURCE_DIR_SYCL_TLA="$DEPS/sycl_tla-src" \
  -DFETCHCONTENT_SOURCE_DIR_XBYAK="$DEPS/xbyak-src"

cmake --build "$B" -j 12
echo "=== BUILD ARTIFACTS ==="
ls -la "$B"/auto_round_kernel*.so
