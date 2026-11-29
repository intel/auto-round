#!/usr/bin/env bash
# A781 GPU census battery (campaign-owned; reads GPU state only, writes nothing to tenant data).
set +e
MODE="${1:-s1}"
if [ "$MODE" = "s2" ]; then
  echo "A781_S2_PART=${A781_PART:-unset}"
  date -u
  nvidia-smi -L
  nvidia-smi --query-gpu=uuid --format=csv,noheader
  exit 0
fi
echo "A781BEGIN_PART=${A781_PART:-unset}"
echo "A781_PART=${A781_PART:-unset}"
date -u
id
hostname
nproc
uname -a
nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,driver_version,pci.bus_id --format=csv,noheader
echo "A781_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)"
echo "GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l)"
ls -l /dev/nvidia* 2>/dev/null | head -40
ldconfig -p 2>/dev/null | grep -E "libcuda|libnvidia"
for d in /sys/bus/pci/devices/*; do v=$(cat "$d/vendor" 2>/dev/null); if [ "$v" = "0x10de" ]; then echo "A781_PCI $(basename "$d") device=$(cat "$d/device" 2>/dev/null)"; fi; done
cat /proc/driver/nvidia/version 2>/dev/null
env | cut -d= -f1 | sort | grep -iE "cuda|nvidia|gpu|pod|runpod|azure" | head -40
exit 0
