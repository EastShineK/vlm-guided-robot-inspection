#!/usr/bin/env bash
set -Eeuo pipefail
root=${1:?VRI project root}
code=${2:?Verification code directory}
memory=${3:?Semantic memory directory}
base=${4:?Base manifest file}
name=vri-active-reobservation-vlm
log="$root/runs/active_reobservation/service"
test -f "$code/qwen_verifier.json"
test -d "$memory"
test -f "$base"
mkdir -p "$log"
if tmux has-session -t "=$name" 2>/dev/null; then
    exit 0
fi
if [ -n "$(ss -H -ltn sport = :8010)" ]; then
    echo 'Port 8010 is in use' >&2
    exit 1
fi
gpu=$(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F, '$2+0<=512 && $3+0<=10 {print $1; exit}')
test -n "$gpu"
tmux new-session -d -s "$name" -c "$code" "env HF_HOME=$root/cache/hf-vlm HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 timeout 2700 $root/envs/rx-vlm/bin/python -u -m server.target_verification.serve --port 8010 --config $code/qwen_verifier.json --semantic-memory $memory --base-manifest $base >>$log/service.log 2>&1"
tmux has-session -t "=$name"
