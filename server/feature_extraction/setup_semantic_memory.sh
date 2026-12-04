#!/usr/bin/env bash
set -Eeuo pipefail
root=$(realpath -m -- "${1:?project root}")
config=$(realpath -e -- "${2:?configuration}")
setup="$root/runs/semantic_memory/setup"
prefix="$root/envs/rx-perception"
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
export HF_HOME="$root/cache/hf-semantic-memory"
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1

status running "creating isolated rx-perception environment"
if [ ! -x "$prefix/bin/python" ]; then
    "$conda" create -y -p "$prefix" --clone "$root/envs/rx-gs"
fi
"$prefix/bin/python" -m pip install 'transformers==4.57.1' 'huggingface-hub==0.36.0'
"$prefix/bin/python" -m pip check
"$prefix/bin/python" -m pip freeze >"$setup/pip-freeze.txt"
status running "downloading pinned model checkpoints"
"$prefix/bin/python" - "$config" <<'PY'
import json
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import GroundingDinoForObjectDetection, Sam2Model, Sam2Processor

config = json.loads(Path(sys.argv[1]).read_text())
for model in config["models"].values():
    print(snapshot_download(
        model["id"], revision=model["revision"],
        allow_patterns=["*.json", "*.safetensors", "vocab.txt"],
    ), flush=True)
PY
status passed "isolated environment and pinned model snapshots ready"
