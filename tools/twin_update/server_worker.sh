#!/usr/bin/env bash
set -Eeuo pipefail
run=$1 root=$2 base=$3 memory=$4
exec >>"$run/process.log" 2>&1
perception="$root/envs/rx-perception/bin/python"
gs="$root/envs/rx-gs"
phase='loading robot observations'

status() {
    "$perception" - "$run" "$1" "$phase" "${2:-}" <<'PY'
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
root, state, phase, detail = sys.argv[1:]
path = Path(root, "STATUS.json")
pending = path.with_suffix(".tmp")
pending.write_text(json.dumps({"state":state, "phase":phase, "detail":detail,
                               "gpu":os.environ.get("CUDA_VISIBLE_DEVICES"),
                               "updated_at":datetime.now(timezone.utc).isoformat()}, indent=2))
pending.replace(path)
PY
}
trap 'status failed "See process.log"' ERR
status running
phase='detecting change from blind RGB-D evidence'
status running
env HF_HOME="$root/cache/hf-semantic-memory" timeout 24m "$perception" -u -m server.twin_update.evidence \
    --input-dir "$run/observations" --memory "$memory" \
    --detector-config configs/semantic_memory/open_vocab_small_v1.json --output "$run/evidence"

phase='confirming matched object labels from robot crops'
status running
env HF_HOME="$root/cache/hf-vlm" timeout 12m "$root/envs/rx-vlm/bin/python" -u -m server.twin_update.confirm_labels \
    --evidence "$run/evidence" --detector-config configs/semantic_memory/open_vocab_small_v1.json \
    --parser-config configs/object_query/qwen_parser.json

phase='updating 3DGS and rendering fixed camera views'
status running
env PATH="$gs/bin:/usr/bin:/bin" CUDA_HOME="$gs" \
    CPATH="$gs/targets/x86_64-linux/include" LIBRARY_PATH="$gs/targets/x86_64-linux/lib:$gs/lib" \
    TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=6 TORCH_EXTENSIONS_DIR="$root/cache/torch_extensions" \
    timeout 35m "$gs/bin/python" -u -m server.twin_update.update_scene \
    --input-dir "$run/observations" --base-manifest "$base" --memory "$memory" \
    --evidence "$run/evidence" --output "$run/edits"

phase='blind edits saved, waiting for isolated USD oracle'
status awaiting_oracle
for _ in $(seq 1 180); do
    if test -s "$run/oracle/cases.json"; then break; fi
    sleep 2
done
test -s "$run/oracle/cases.json" || { status failed 'Independent oracle upload timed out'; exit 1; }
phase='scoring held-out views and semantic consistency'
status running
"$perception" -u -m server.twin_update.evaluate --input-dir "$run/observations" \
    --truth "$run/oracle/cases.json" --memory "$memory" --evidence "$run/evidence" \
    --edits "$run/edits" --output "$run/result"
phase='score and comparison saved'
result=$("$perception" -c 'import json,sys; print(json.load(open(sys.argv[1]))["state"])' "$run/result/report.json")
status "$result"
