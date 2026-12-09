#!/usr/bin/env bash
set -Eeuo pipefail
run=$1 root=$2 vision=$3 base=$4 memory=$5 capture=$6 port=$7
exec >>"$run/service.log" 2>&1
python="$root/envs/rx-vlm/bin/python"
sample_pid=''
service_pid=''
cleanup() {
    if [ -n "$service_pid" ]; then kill -TERM -- "-$service_pid" 2>/dev/null || true; fi
    if [ -n "$sample_pid" ]; then kill "$sample_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 143' TERM HUP INT
(
    while :; do
        nvidia-smi --query-gpu=timestamp,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
        if [ -f "$run/stop.request" ]; then
            if [ -s "$run/service.pid" ]; then
                kill -TERM -- "-$(cat "$run/service.pid")" 2>/dev/null || true
            fi
            break
        fi
        sleep 5
    done
) >>"$run/gpu_samples.csv" 2>&1 &
sample_pid=$!
setsid timeout 48h "$python" -u -m server.inspection_evaluation.service \
    --project "$root" --run "$run" --base "$base" --memory "$memory" \
    --capture "$capture" --evidence "$(dirname "$memory")/frame_evidence" --vision-gpu "$vision" --port "$port" &
service_pid=$!
echo "$service_pid" >"$run/service.pid"
wait "$service_pid"
