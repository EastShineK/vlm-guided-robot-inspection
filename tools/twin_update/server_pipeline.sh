#!/usr/bin/env bash
set -Eeuo pipefail
run=$1 root=$2 base=$3 memory=$4
test -s "$base"
test -s "$memory/manifest.json"
name="vri-twin-$(basename "$run")"
runtime=$(sed -n 's/^NVRM version:.*Kernel Module  \([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)
query=(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
if ! inventory=$("${query[@]}" 2>/dev/null); then
    [[ "$runtime" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
    libraries="$root/cache/nvidia-runtime/$runtime/extracted/usr/lib/x86_64-linux-gnu"
    test -r "$libraries/libcuda.so.$runtime" && test -r "$libraries/libnvidia-ml.so.$runtime"
    export LD_LIBRARY_PATH="$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    inventory=$("${query[@]}")
fi
gpu=$(awk -F, '$2+0<=512 && $3+0<=10 {print $1; exit}' <<<"$inventory")
[[ "$gpu" =~ ^GPU-[0-9a-f-]+$ ]] || { echo 'No idle project GPU is available'; exit 1; }
tmux new-session -d -e "CUDA_VISIBLE_DEVICES=$gpu" -e "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" \
    -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 -s "$name" -c "$run/source" \
    "exec bash tools/twin_update/server_worker.sh $run $root $base $memory"
tmux has-session -t "=$name"
