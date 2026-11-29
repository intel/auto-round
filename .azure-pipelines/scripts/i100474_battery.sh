#!/usr/bin/env bash
# i100474 GPU five-key v1.2 battery (campaign-owned; reads GPU state only, writes nothing).
set +e
MODE="${1:-s1}"
banner() {
  echo "===== I100474_${MODE}_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
  echo "I100474_PART=${I100474_PART:-unset}"
  date -u
  id
  hostname
  nproc 2>/dev/null
  uname -a
  echo "--- KEY1 nvidia-smi -L ---"
  nvidia-smi -L
  echo "--- KEY2 query-gpu ---"
  nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu,driver_version,pci.bus_id --format=csv,noheader
  echo "--- KEY3 query-compute-apps ---"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
  echo "COMPUTE_APPS_COUNT=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | grep -c .)"
  echo "--- KEY4 /dev/nvidia* ---"
  ls -l /dev/nvidia* 2>/dev/null
  echo "--- KEY5 ldconfig libcuda/libnvidia-ml ---"
  ldconfig -p 2>/dev/null | grep -E "libcuda|libnvidia-ml"
  echo "--- PCI 0x10de ---"
  for d in /sys/bus/pci/devices/*; do v=$(cat "$d/vendor" 2>/dev/null); if [ "$v" = "0x10de" ]; then echo "I100474_PCI $(basename "$d") device=$(cat "$d/device" 2>/dev/null)"; fi; done
  echo "--- NVRM ---"
  cat /proc/driver/nvidia/version 2>/dev/null
  echo "--- ENV NAMES ONLY ---"
  env | cut -d= -f1 | sort | grep -iE "cuda|nvidia|gpu|pod|runpod|azure" | head -40
  echo "I100474_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)"
  echo "===== I100474_${MODE}_END $(date -u +%Y-%m-%dT%H:%M:%SZ) ====="
}
banner
exit 0
