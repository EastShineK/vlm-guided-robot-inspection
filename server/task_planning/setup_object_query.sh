#!/usr/bin/env bash
set -Eeuo pipefail
root=${1:?project root}
config=${2:?model configuration}
setup="$root/runs/object_query/setup"
prefix="$root/envs/rx-vlm"
conda=${CONDA_EXE:-conda}
mkdir -p "$setup"
exec >>"$setup/setup.log" 2>&1
exec 9>"$setup/setup.lock"
flock -n 9

status() {
    printf '{"state":"%s","phase":"%s"}\n' "$1" "$2" >"$setup/STATUS.tmp"
    mv "$setup/STATUS.tmp" "$setup/STATUS.json"
}
trap 'status failed "environment or model preparation failed"' ERR
export CONDA_PKGS_DIRS="$root/cache/conda"
export PIP_CACHE_DIR="$root/cache/pip"
export HF_HOME="$root/cache/hf-vlm"
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1

status running "creating isolated rx-vlm environment"
if [ ! -x "$prefix/bin/python" ]; then
    "$conda" create -y -p "$prefix" --clone "$root/envs/rx-perception"
fi
"$prefix/bin/python" -m pip install 'transformers==4.57.1' 'huggingface-hub==0.36.0' 'accelerate==1.11.0' 'jsonschema==4.25.1'
"$prefix/bin/python" -m pip check
"$prefix/bin/python" -m pip freeze >"$setup/pip-freeze.txt"
status running "downloading pinned Qwen checkpoint"
"$prefix/bin/python" - "$config" <<'PY'
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

config = json.loads(Path(sys.argv[1]).read_text())
print(snapshot_download(
    config["model"], revision=config["revision"], max_workers=2,
    allow_patterns=["*.json", "*.safetensors", "merges.txt"],
))
PY
status passed "isolated environment and pinned Qwen snapshot ready"
