#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Usage (on the Docker host):
#   bash run_woq_gemv_overflow.sh build OUT [extra CMake options]
#   PCI_BDF=... SOC_UUID=... XPU_SELECTOR=level_zero:0 bash run_woq_gemv_overflow.sh probe NEW_OUT
#   Same device variables: bash run_woq_gemv_overflow.sh probe-perf NEW_OUT
#   PCI_BDF=... SOC_UUID=... XPU_UUID=... XPU_SELECTOR=level_zero:0 \
#     bash run_woq_gemv_overflow.sh check OUT [benchmark arguments]
#   IDLE_POWER_MAX_W=... IDLE_MEMORY_MAX_MIB=... [same device variables] \
#     bash run_woq_gemv_overflow.sh perf OUT [benchmark arguments]
set -euo pipefail

mode=${1:?expected build, probe, probe-perf, check, or perf}
out=$(realpath -m "${2:?expected a new or previously built directory under the shared HOME mount}")
shift 2
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$script_dir" rev-parse --show-toplevel)
container=${CONTAINER:-vllm-zhenzhong-gemv-inf}
ark_path=auto_round_extension/ark/auto_round_kernel
header=$ark_path/bestla/bestla/sycl/sycl_prologue_b.h

inside() {
    docker exec "$container" bash -c '
        if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
            source /opt/intel/oneapi/setvars.sh --force >&2 || exit $?
        elif [[ ! -f /opt/gfx-deps/env.sh ]]; then
            echo "Cannot find oneAPI setvars.sh" >&2; exit 1
        fi
        if [[ -f /opt/gfx-deps/env.sh ]]; then source /opt/gfx-deps/env.sh >&2 || exit $?; fi
        if [[ -d /opt/gfx-deps/venv/bin ]]; then export PATH=/opt/gfx-deps/venv/bin:$PATH; fi
        exec "$@"
    ' bash "$@"
}

snapshot() {
    local baseline variant
    baseline=$(git -C "$repo" rev-parse "${BASELINE_REF:-HEAD}^{commit}")
    mkdir -- "$out"
    git -C "$repo" diff --binary "$baseline" -- "$header" > "$out/kernel.patch"
    test -s "$out/kernel.patch"
    printf '%s\n' "$baseline" > "$out/baseline.commit"
    for variant in baseline patched; do
        mkdir -- "$out/$variant"
        git -C "$repo" archive "$baseline" "$ark_path" | tar -x -C "$out/$variant"
    done
    git -C "$out/patched" apply "$out/kernel.patch"
}

verify_device() {
    : "${PCI_BDF:?set the expected host PCI BDF}"
    : "${SOC_UUID:?set the expected xpu-smi SOC UUID}"
    : "${XPU_SELECTOR:?set ONEAPI_DEVICE_SELECTOR for the target, e.g. level_zero:0}"
    xpu-smi discovery -d "$PCI_BDF" | tee "$1/device.txt"
    grep -Fiq "$PCI_BDF" "$1/device.txt"
    grep -Fiq "$SOC_UUID" "$1/device.txt"
}

case "$mode" in
    build)
        snapshot
        dependencies=()
        for dependency in PYBIND11 XBYAK SYCL_TLA; do
            variable=${dependency}_SOURCE_DIR
            if [[ -n ${!variable:-} ]]; then
                source_override=$(realpath "${!variable}")
                test -f "$source_override/CMakeLists.txt"
                dependencies+=("-DFETCHCONTENT_SOURCE_DIR_$dependency=$source_override")
                revision=$(git -C "$source_override" rev-parse HEAD 2>/dev/null || printf 'unversioned')
                printf '%s\t%s\t%s\n' "$dependency" "$revision" "$source_override" >> "$out/dependencies.tsv"
            fi
        done
        for variant in baseline patched; do
            source_dir=$out/$variant/$ark_path
            build_dir=$out/$variant/build
            (
                inside icpx --version
                inside cmake -S "$source_dir" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
                    -DCMAKE_CXX_COMPILER=icx -DARK_XPU=ON -DARK_RESCALE=ON -DARK_DNNL=OFF \
                    -DARK_SYCL_TLA=ON -DDPCPP_SYCL_TARGET="${ARK_SYCL_TARGET:-intel_gpu_bmg_g31}" \
                    -DPython_EXECUTABLE="${PYTHON_EXECUTABLE:-/opt/gfx-deps/venv/bin/python}" "${dependencies[@]}" "$@"
                inside cmake --build "$build_dir" --target auto_round_kernel_xpu --parallel "${BUILD_JOBS:-4}"
                inside bash -c 'cp "$1"/auto_round_kernel_xpu*.so "$2"/' bash "$build_dir" "$source_dir"
                inside chmod a-w "$source_dir"/auto_round_kernel_xpu*.so
                sha256sum "$source_dir"/auto_round_kernel_xpu*.so > "$out/$variant/library.sha256"
                readelf -n "$source_dir"/auto_round_kernel_xpu*.so > "$out/$variant/library.notes"
            ) 2>&1 | tee "$out/$variant/build.log"
        done
        exit
        ;;
    probe|probe-perf)
        [[ $# -eq 0 ]] || { echo 'Use PROBE_PASSES to set the number of native GEMV passes' >&2; exit 2; }
        snapshot
        verify_device "$out"
        inside icpx --version | tee "$out/compiler.txt"
        for variant in baseline patched; do
            binary=$out/$variant/gemv_probe
            inside icpx -fsycl -std=c++20 -O2 -DBTLA_SYCL -I "$out/$variant/$ark_path/bestla" \
                "$script_dir/woq_gemv_overflow_probe.cpp" -o "$binary"
            inside chmod a-w "$binary"
            sha256sum "$binary" | tee "$out/$variant/probe.sha256"
            inside env -u ZE_AFFINITY_MASK -u ZE_ENABLE_PCI_ID_DEVICE_ORDER \
                ONEAPI_DEVICE_SELECTOR="$XPU_SELECTOR" "$binary" "$variant" "$PCI_BDF" | tee "$out/$variant/probe.log"
        done
        if [[ $mode == probe ]]; then exit; fi
        ;;
    check|perf) ;;
    *) echo "expected build, probe, probe-perf, check, or perf" >&2; exit 2 ;;
esac

if [[ $mode != probe-perf ]]; then : "${XPU_UUID:?set the expected torch UUID}"; fi
run_dir=$(mktemp -d "$out/$mode.XXXXXXXX")
verify_device "$run_dir"

run_variant() {
    local variant=$1 label=$2 expectation=$3
    if [[ $mode == probe-perf ]]; then
        sha256sum -c "$out/$variant/probe.sha256"
        inside env -u ZE_AFFINITY_MASK -u ZE_ENABLE_PCI_ID_DEVICE_ORDER \
            ONEAPI_DEVICE_SELECTOR="$XPU_SELECTOR" "$out/$variant/gemv_probe" "$variant" "$PCI_BDF" \
            "${PROBE_PASSES:-150}" | tee "$run_dir/$label.jsonl"
        sha256sum -c "$out/$variant/probe.sha256"
        return
    fi
    local package=$out/$variant/$ark_path
    sha256sum -c "$out/$variant/library.sha256"
    local library=("$package"/auto_round_kernel_xpu*.so)
    [[ ${#library[@]} -eq 1 && -f ${library[0]} ]]
    inside env -u ZE_AFFINITY_MASK -u ZE_ENABLE_PCI_ID_DEVICE_ORDER \
        ONEAPI_DEVICE_SELECTOR="$XPU_SELECTOR" PYTHONPATH="$(dirname "$package")" \
        ARK_WOQ_S4_DPAS_SPLIT_K4_M1=0 "${PYTHON_EXECUTABLE:-/opt/gfx-deps/venv/bin/python}" -u \
        "$script_dir/bench_woq_gemv_overflow.py" "$mode" --expect "$expectation" \
        --uuid "$XPU_UUID" --library "${library[0]}" "${bench_args[@]}" | tee "$run_dir/$label.jsonl"
    sha256sum -c "$out/$variant/library.sha256"
}

bench_args=("$@")
if [[ $mode == check ]]; then
    run_variant baseline baseline overflow
    run_variant patched patched fixed
    exit
fi

if [[ $mode != probe-perf ]]; then
    : "${IDLE_POWER_MAX_W:?set a known idle power ceiling for the reserved GPU}"
    : "${IDLE_MEMORY_MAX_MIB:?set a known idle memory ceiling for the reserved GPU}"
fi
metrics=utilization.gpu,power.draw,temperature.gpu,memory.used,clocks.current.graphics,clocks.throttle.reason
sample_cmd=(xpu-smi dump --device "$PCI_BDF" --metrics "$metrics" --format=csv,nounits)

idle_check() {
    local label=$1
    xpu-smi ps -d "$PCI_BDF" | tee "$run_dir/$label.ps" || return 1
    if [[ $mode != probe-perf ]]; then grep -q 'No data' "$run_dir/$label.ps" || return 1; fi
    "${sample_cmd[@]}" --number 5 | tee "$run_dir/$label.csv" || return 1
    awk -F, -v power="${IDLE_POWER_MAX_W:-}" -v memory="${IDLE_MEMORY_MAX_MIB:-}" '
        NR > 1 {
            for (field = 3; field <= 8; field++) gsub(/^[ \t]+|[ \t\r]+$/, "", $field)
            for (field = 3; field <= 7; field++) if ($field !~ /^[0-9.]+$/) bad = 1
            if ($3 + 0 != 0 || (power != "" && $4 + 0 > power + 0) || (memory != "" && $6 + 0 > memory + 0) || $8 != "None") bad = 1
        }
        END {exit (bad || NR != 6)}
    ' "$run_dir/$label.csv"
}

for entry in baseline:A1 patched:B1 patched:B2 baseline:A2; do
    variant=${entry%:*}
    label=${entry#*:}
    idle_check "$label.before" || { echo "Rejecting $label: idle check failed" >&2; exit 1; }
    "${sample_cmd[@]}" --loop-ms 200 > "$run_dir/$label.csv" &
    sampler=$!
    (
        while kill -0 "$sampler" 2>/dev/null; do
            date -Is
            xpu-smi ps -d "$PCI_BDF"
            xpu-smi stats -d "$PCI_BDF" >/dev/null
        done
    ) > "$run_dir/$label.ps" &
    process_sampler=$!
    trap 'kill "$sampler" "$process_sampler" 2>/dev/null || true' EXIT
    run_variant "$variant" "$label" fixed
    kill "$sampler" "$process_sampler" 2>/dev/null || true
    wait "$sampler" "$process_sampler" 2>/dev/null || true
    trap - EXIT
    xpu-smi stats -d "$PCI_BDF" > "$run_dir/$label.after.stats"
    xpu-smi ps -d "$PCI_BDF" > "$run_dir/$label.after.ps"
    awk -F, '
        NR > 1 {
            for (field = 3; field <= 8; field++) gsub(/^[ \t]+|[ \t\r]+$/, "", $field)
            for (field = 3; field <= 7; field++) if ($field !~ /^[0-9.]+$/) bad = 1
            if ($8 != "None") bad = 1
        }
        END {exit (bad || NR < 3)}
    ' "$run_dir/$label.csv" || { echo "Rejecting $label: throttle or missing telemetry" >&2; exit 1; }
done
printf 'Raw A/B/B/A results and telemetry: %s\n' "$run_dir"
printf 'Inspect process logs for contention before using these ratios.\n'
inside "${PYTHON_EXECUTABLE:-/opt/gfx-deps/venv/bin/python}" "$script_dir/bench_woq_gemv_overflow.py" \
    compare --results "$run_dir" --max-baseline-drift "${MAX_BASELINE_DRIFT:-0.02}" | tee "$run_dir/comparison.jsonl"