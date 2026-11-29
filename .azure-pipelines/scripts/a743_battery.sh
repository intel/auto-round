#!/usr/bin/env bash
# i98800 GPU census battery (campaign-owned; reads GPU state only, no tenant data).
set +e
MODE="${1:-s1}"
if [ "$MODE" = "s2" ]; then
  echo A743_S2_BEGIN
  date -u
  id
  hostname
  nvidia-smi -L
  nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,utilization.gpu,driver_version --format=csv,noheader
  echo "A743_S2_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)"
  echo A743_S2_COMPUTE_APPS
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
  echo A743_S2_END
  exit 0
fi
echo A743_S1_BEGIN
date -u
id
hostname
nproc
uname -a
nvidia-smi -L
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,utilization.gpu,driver_version --format=csv,noheader
echo "A743_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)"
echo A743_S1_COMPUTE_APPS
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
ls -l /dev/nvidia* 2>/dev/null | head -40
ldconfig -p 2>/dev/null | grep -E "libcuda|libnvidia"
for d in /sys/bus/pci/devices/*; do v=$(cat "$d/vendor" 2>/dev/null); if [ "$v" = "0x10de" ]; then echo "A743_PCI $(basename "$d") device=$(cat "$d/device" 2>/dev/null)"; fi; done
cat /proc/driver/nvidia/version 2>/dev/null
env | cut -d= -f1 | sort | grep -iE "cuda|nvidia|gpu|pod|runpod|azure" | head -40
echo A743_S1_END
exit 0
