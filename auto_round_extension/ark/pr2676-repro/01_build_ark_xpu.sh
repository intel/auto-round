#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# 01_build_ark_xpu.sh — Compile the PR #2676 XPU ARK extension (offline).
#
# Run INSIDE the vllm-zhenzhong-moe container:
#   bash .../pr2676-repro/01_build_ark_xpu.sh
#
# What it does:
#   * sources oneAPI (2026.1.1) and builds ONLY the XPU extension
#     (auto_round_kernel_xpu.*.so) with SYCL-TLA via CMake + icx.
#   * The container has no GitHub access, so CMake FetchContent is pointed at the
#     cached pybind11 / sycl-tla (vendored CUTLASS) / xbyak sources left behind by a
#     previous on-net build. That makes the configure step fully offline.
#   * DPCPP_SYCL_TARGET must be `bmg` (the cached sycl-tla, CUTLASS 4.2.1, only
#     accepts pvc|spir64|bmg_g21|bmg_g31|bmg|pvc; `cri` was valid in an older
#     sycl-tla that is no longer present). `bmg` builds and runs on this 0x674f GPU.
set -euo pipefail

# oneAPI 2026.1.1 — try both known locations.
set +u
if [ -f /opt/gfx-deps/dpcpp/setvars.sh ]; then
  source /opt/gfx-deps/dpcpp/setvars.sh --force
elif [ -f /opt/intel/oneapi/setvars.sh ]; then
  source /opt/intel/oneapi/setvars.sh --force
else
  echo "FATAL: no setvars.sh found (neither /opt/gfx-deps/dpcpp nor /opt/intel/oneapi)" >&2
  exit 1
fi
set -u

# Detect the bind-mount prefix: /zhenzhong (vllm-zhenzhong-moe) or /home/zhenzhong (host / vllm-zhenzhong).
if [ -d /zhenzhong/repo/vllm_ark_moe_s4_perf ]; then
  PREFIX=/zhenzhong
elif [ -d /home/zhenzhong/repo/vllm_ark_moe_s4_perf ]; then
  PREFIX=/home/zhenzhong
else
  echo "FATAL: cannot find vllm_ark_moe_s4_perf under /zhenzhong or /home/zhenzhong" >&2
  exit 1
fi
echo "Using mount prefix: $PREFIX"

# ARK source (bind-mounted from the host workspace).
SRC="$PREFIX/repo/vllm_ark_moe_s4_perf/auto-round/auto_round_extension/ark/auto_round_kernel"
[ -d "$SRC" ] || { echo "FATAL: SRC not found: $SRC" >&2; exit 1; }
AR=$(dirname "$SRC")
B=/root/pr2676_xbuild

# Offline dependency cache from a previous on-net build.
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
