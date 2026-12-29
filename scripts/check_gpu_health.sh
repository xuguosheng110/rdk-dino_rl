#!/usr/bin/env bash
set -uo pipefail
rc=0
uname -r
cat /proc/driver/nvidia/version || rc=1
module=$(awk '/^NVRM/{for(i=1;i<=NF;i++)if($i~/^[0-9]+\.[0-9]+\.[0-9]+$/)print $i}' /proc/driver/nvidia/version)
nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv || rc=1
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
if [[ -z $module || $module != "$driver" ]]; then echo "NVML/module mismatch"; rc=1; fi
if [[ -e /var/run/reboot-required ]]; then echo "reboot required"; rc=1; else echo "no reboot requested"; fi
rules=$(apt-config dump | grep -i '^Unattended-Upgrade::Package-Blacklist::')
for prefix in nvidia- libnvidia- linux-modules-nvidia- linux-image- linux-headers- linux-generic; do
    grep -F "\"$prefix.*\"" <<< "$rules" || { echo "missing blacklist: $prefix"; rc=1; }
done
exit "$rc"
