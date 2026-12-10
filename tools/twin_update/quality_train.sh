#!/usr/bin/env bash
set -Eeuo pipefail
run=$1 mode=$2 root=$3 base=$4 memory=$5 legacy=$6 split=$7 previous=$8
test -s "$base"
test -s "$memory/manifest.json"
test -s "$legacy/frames.jsonl"
test -s "$split"
envdir="$root/envs/rx-gs"
query=(nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
if ! stats=$("${query[@]}" 2>/dev/null); then
    kmod=$(sed -n 's/^NVRM version:.*Kernel Module  \([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)
    [[ "$kmod" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
    libraries="$root/cache/nvidia-runtime/$kmod/extracted/usr/lib/x86_64-linux-gnu"
    test -r "$libraries/libcuda.so.$kmod"
    export LD_LIBRARY_PATH="$libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    stats=$("${query[@]}")
fi
gpu=$(awk -F, '$2+0<=512 && $3+0<=10 {print $1; exit}' <<<"$stats")
[[ "$gpu" =~ ^GPU-[0-9a-f-]+$ ]] || { echo 'No idle CUDA GPU'; exit 1; }
name="vri-twin-quality-$(basename "$run")-$mode"
export PATH="$envdir/bin:/usr/bin:/bin" CUDA_HOME="$envdir" \
    CPATH="$envdir/targets/x86_64-linux/include" LIBRARY_PATH="$envdir/targets/x86_64-linux/lib:$envdir/lib"
export TORCH_CUDA_ARCH_LIST=8.6 TORCH_EXTENSIONS_DIR="$root/cache/torch_extensions" MAX_JOBS=6 OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="$gpu"
if [ "$mode" = precheck ]; then
    args="--smoke --output $run"
else
    test "$mode" = full
    test -s "$previous/result/report.json"
    args="--capture $run/input --output $run/result --settings configs/twin_update/high_detail.json --previous $previous"
fi
tmux new-session -d -e "CUDA_VISIBLE_DEVICES=$gpu" -e "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" \
    -e "PATH=$PATH" -e "CUDA_HOME=$CUDA_HOME" -e "CPATH=$CPATH" -e "LIBRARY_PATH=$LIBRARY_PATH" \
    -e "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" -e "TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR" \
    -e "MAX_JOBS=$MAX_JOBS" -e "OMP_NUM_THREADS=$OMP_NUM_THREADS" -s "$name" -c "$run/source" \
    "$envdir/bin/python -u -m server.twin_update.train_quality --base-manifest $base --memory $memory --legacy-capture $legacy --legacy-split $split $args >$run/$mode.log 2>&1; echo \$? >$run/$mode.exit"
tmux has-session -t "=$name"
