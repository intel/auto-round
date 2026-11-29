#!/bin/sh
# A743 five-key GPU battery — read-only campaign probe for the fork GpuTests job.
# Usage: a743_battery.sh s1|s2
MODE="${1:-s1}"
case "$MODE" in
  s1) P="A743_S1" ;;
  s2) P="A743_S2" ;;
  *) echo "usage: a743_battery.sh s1|s2"; exit 2 ;;
esac
echo "${P}_BEGIN"
date -u
id
hostname
nproc
uname -a
echo "NVSMI_BEGIN"
nvidia-smi -L
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,utilization.gpu,driver_version --format=csv,noheader
echo "COMPUTE_APPS_BEGIN"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
echo "COMPUTE_APPS_END"
echo "DEVS_BEGIN"; ls -l /dev/nvidia* 2>/dev/null; echo "DEVS_END"
echo "LIBCUDA_BEGIN"; ldconfig -p 2>/dev/null | grep -E 'libcuda|libnvidia' | head -8; echo "LIBCUDA_END"
cat /proc/driver/nvidia/version 2>/dev/null | head -2
echo "SYSFS10DE_BEGIN"
for d in /sys/bus/pci/devices/*; do
  v=$(cat "$d/vendor" 2>/dev/null)
  if [ "$v" = "0x10de" ]; then echo "A743_PCI $(basename "$d") device=$(cat "$d/device" 2>/dev/null)"; fi
done
echo "SYSFS10DE_END"
echo "${P}_COUNT=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
echo "${P}_END"
echo "A743END"
