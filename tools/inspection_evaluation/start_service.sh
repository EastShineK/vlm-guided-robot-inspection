#!/usr/bin/env bash
set -Eeuo pipefail
run=${1:?Evaluation run directory}
root=${2:?VRI project root}
base=${3:?Base manifest file}
memory=${4:?Semantic memory directory}
capture=${5:?Survey capture directory}
name="vri-inspection-$(basename "$run")"
code="$run/source"
port=8012
if [ -n "$(ss -H -ltn sport = :$port)" ]; then
    echo "Evaluation port $port is already in use" >&2
    exit 1
fi
query=(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
if ! inventory=$("${query[@]}"); then
    version=$(sed -n 's/^NVRM version:.*Kernel Module  \([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)
    [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
    libraries="$root/cache/nvidia-runtime/$version/extracted/usr/lib/x86_64-linux-gnu"
    test -r "$libraries/libcuda.so.$version" && test -r "$libraries/libnvidia-ml.so.$version"
    export LD_LIBRARY_PATH="$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    inventory=$("${query[@]}")
    printf 'Evaluation process uses matching NVIDIA userspace %s\n' "$version"
fi
mapfile -t gpus < <(awk -F, '$2+0<=512 && $3+0<=10 {print $1}' <<<"$inventory")
if [ "${#gpus[@]}" -lt 2 ]; then
    echo 'Two idle project GPUs are needed for Qwen and the detector/renderer' >&2
    exit 1
fi
test -s "$base"
test -s "$memory/manifest.json"
test -s "$capture/frames.jsonl"
test -d "$(dirname "$memory")/frame_evidence/detections"
tmux new-session -d -e "CUDA_VISIBLE_DEVICES=${gpus[0]}" -e "HF_HOME=$root/cache/hf-vlm" \
    -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 -e "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" -s "$name" -c "$code" \
    "exec bash $code/tools/inspection_evaluation/supervise_service.sh $run $root ${gpus[1]} $base $memory $capture $port"
tmux has-session -t "=$name"
