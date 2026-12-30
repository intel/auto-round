#!/bin/bash
# Run one group of the CPU/XPU e2e matrix (.azure-pipelines/scripts/e2e/test_e2e_matrix.py) inside the CI container.
# Usage: bash e2e/run_e2e.sh --device cpu|xpu --group <group>   (or E2E_DEVICE / E2E_GROUP env vars)
# Optional env: E2E_CASE (case-id regex), E2E_CACHE_DIR, HF_TOKEN.
set -e

DEVICE=${E2E_DEVICE:-cpu}
GROUP=${E2E_GROUP:-smoke_dense}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) DEVICE=$2; shift 2 ;;
        --group) GROUP=$2; shift 2 ;;
        *) echo "unknown argument: $1"; exit 2 ;;
    esac
done

LOG_DIR=/auto-round/log_dir
E2E_OUT=${LOG_DIR}/e2e
SUMMARY_LOG="${LOG_DIR}/results_summary.log"
LOG_NAME="${LOG_DIR}/e2e_${DEVICE}_${GROUP}.log"

# vLLM has no XPU wheel on PyPI, so build it from source. VLLM_VERSION must match the torch pinned in
# .azure-pipelines/scripts/ut/constraints.txt (see requirements/xpu.txt of that vLLM tag).
VLLM_VERSION=${VLLM_VERSION:-v0.36.0}
function install_vllm_xpu() {
    local src=/tmp/vllm-src
    rm -rf "${src}"
    git clone --depth 1 --branch "${VLLM_VERSION}" https://github.com/vllm-project/vllm.git "${src}"
    uv pip install -r "${src}/requirements/xpu.txt" -c /auto-round/.azure-pipelines/scripts/ut/constraints.txt
    (cd "${src}" && VLLM_TARGET_DEVICE=xpu uv pip install --no-build-isolation \
        -c /auto-round/.azure-pipelines/scripts/ut/constraints.txt .)
    python -c "import vllm, torch; print('vllm:', vllm.__version__, 'torch:', torch.__version__)"
}

function setup_environment() {
    echo "##[group]set up e2e env (${DEVICE}/${GROUP})..."
    cd /auto-round || exit 1
    uv pip install -r .azure-pipelines/scripts/e2e/requirements.txt
    if [[ "${GROUP}" == "gguf_llamacpp" ]]; then
        uv pip install llama-cpp-python
    fi
    if [[ "${GROUP}" == "engine_vllm" && "${DEVICE}" == "xpu" ]]; then
        install_vllm_xpu
    fi
    uv pip list
    echo "##[endgroup]"

    git config --global --add safe.directory /auto-round
    if [[ "${DEVICE}" == "xpu" ]]; then
        echo "ZE_AFFINITY_MASK: ${ZE_AFFINITY_MASK}"
        python -c "import torch; print('torch:', torch.__version__, 'xpu:', torch.xpu.is_available(), torch.xpu.device_count())"
    fi

    export TZ='Asia/Shanghai'
    export TQDM_MININTERVAL=60
    export HF_HUB_DISABLE_PROGRESS_BARS=1
    export LD_LIBRARY_PATH=${HOME}/.venv/lib/:$LD_LIBRARY_PATH
    mkdir -p "${E2E_OUT}"
}

function run_e2e() {
    cd /auto-round/.azure-pipelines/scripts/e2e || exit 1
    echo "##[group]Running e2e ${DEVICE}/${GROUP}..."
    local extra=()
    # E2E_CASE narrows the group to a case-id regex (manual runs).
    if [[ -n "${E2E_CASE}" ]]; then
        extra+=("--e2e-case=${E2E_CASE}")
    fi
    # Failures are reported through collect_result.py / print_summary.py below.
    numactl --physcpubind="${NUMA_CPUSET:-0-27}" --membind="${NUMA_NODE:-0}" \
        python -m pytest test_e2e_matrix.py \
            --e2e-device="${DEVICE}" --e2e-group="${GROUP}" --e2e-out="${E2E_OUT}" \
            --junitxml="${LOG_NAME%.log}.xml" "${extra[@]}" 2>&1 | tee "${LOG_NAME}" || true
    echo "##[endgroup]"
}

function collect_log() {
    touch "${SUMMARY_LOG}"
    python /auto-round/.azure-pipelines/scripts/ut/collect_result.py \
        --test-type "E2E Tests" --log-pattern "e2e_*.log" --log-dir ${LOG_DIR} \
        --summary-log ${SUMMARY_LOG} --failed-logs-dir "${LOG_DIR}/failed_logs"
    python /auto-round/.azure-pipelines/scripts/e2e/framework/report.py summarize --root "${E2E_OUT}" || true
}

setup_environment
run_e2e
collect_log
python /auto-round/.azure-pipelines/scripts/ut/print_summary.py --summary-log "${SUMMARY_LOG}"
