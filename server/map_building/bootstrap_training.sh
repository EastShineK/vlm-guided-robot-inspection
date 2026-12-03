#!/usr/bin/env bash
# Install the experiment dependencies under the project root.
set -Eeuo pipefail

root=$(realpath -m -- "${1:?project root}")
log_dir="$root/runs/map_building/setup"
env_prefix="$root/envs/rx-gs"
ext="$root/external/gsplat"
conda=${CONDA_EXE:-conda}

mkdir -p "$log_dir" "$root/envs" "$root/external" "$root/cache"
exec >>"$log_dir/setup.log" 2>&1
exec 9>"$log_dir/setup.lock"
flock -n 9 || exit 0
exec python3 "$(dirname "$0")/setup_environment.py" "$root" "$conda" "$env_prefix" "$ext"
