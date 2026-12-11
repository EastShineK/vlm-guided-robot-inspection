#!/usr/bin/env bash
set -Eeuo pipefail
run=$1 mode=$2 root=$3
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
[[ "$gpu" =~ ^GPU-[0-9a-f-]+$ ]] || { echo 'No idle CUDA GPU'; exit 75; }
name="vri-twin-quality-$(basename "$run")-$mode"
export PATH="$envdir/bin:/usr/bin:/bin" CUDA_HOME="$envdir" \
    CPATH="$envdir/targets/x86_64-linux/include" LIBRARY_PATH="$envdir/targets/x86_64-linux/lib:$envdir/lib"
export TORCH_CUDA_ARCH_LIST=8.6 TORCH_EXTENSIONS_DIR="$root/cache/torch_extensions" MAX_JOBS=6 OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="$gpu"
source_dir="$run/source"
if [[ "$mode" =~ ^(precheck|full)$ ]]; then
    base=$4 memory=$5 legacy=$6 split=$7
    test -s "$base"
    test -s "$memory/manifest.json"
    test -s "$legacy/frames.jsonl"
    test -s "$split"
    trainer="server.twin_update.train_quality"
    args="--base-manifest $base --memory $memory --legacy-capture $legacy --legacy-split $split"
    if [ "$mode" = precheck ]; then
        args+=" --smoke --output $run"
    else
        previous=$8
        test -s "$previous/result/report.json"
        args+=" --capture $run/input --output $run/result --settings configs/twin_update/high_detail.json --previous $previous"
    fi
elif [ "$mode" = object_quality_study ]; then
    source_run=$4
    trainer=server.twin_update.object_quality_study
    args="--source-run $source_run --output $run/object_study --steps 20000"
elif [ "$mode" = warehouse_quality_followup ]; then
    source_run=$4
    source_dir="$run/followup_source"
    trainer=server.twin_update.warehouse_quality_followup
    original=$5
    args="--run $run --source-run $source_run --original $original --output $run/result"
elif [[ "$mode" =~ ^(boundary_repair|boundary_confirmation)$ ]]; then
    recent=$4 history=$5
    original=$6
    module="$envdir/bin/python -u -m server.twin_update.boundary_quality"
    common="--recent $recent --history $history --original $original"
    if [ "$mode" = boundary_repair ]; then
        command="$module repair $common --output $run/smoke --steps 2 --floor-steps 2 &&"
        command+=" $module repair $common --output $run/repair"
    else
        source_dir="$run/confirmation_source"
        command="$module confirm $common --previous $run/repair --confirmation $run/confirmation --output $run/result"
    fi
elif [ "$mode" = multiview_quality_study ]; then
    initial=$4
    original=$5
    module="$envdir/bin/python -u -m server.twin_update.multiview_quality_study"
    common="--input $run --initial $initial --original $original --settings $run/multiview_settings.json"
    command="$module $common --output $run/smoke --smoke && $module $common --output $run/result"
elif [ "$mode" = baseline ]; then
    source_dir="$run/../source"
    trainer=server.twin_update.train_survey_baseline
    args="--capture $run/input --output $run/result --steps 60000 --points 230000"
elif [[ "$mode" =~ ^(survey_update|driven_update|driven_quality|driven_quality_resume)$ ]]; then
    if [ "$mode" != survey_update ]; then
        baseline=$4
    else
        source_dir="$run/../source"
        baseline="$run/../../$(basename "$run")/result"
    fi
    module="$envdir/bin/python -u -m server.twin_update.survey_updates"
    inputs="--baseline $baseline"
    fit_options=""
    score_options=""
    command=""
    smoke_input="$run/input/test"
    smoke_dir="$run/smoke"
    smoke_options=""
    if [[ "$mode" == driven_quality* ]]; then
        if [ "$mode" = driven_quality_resume ]; then
            test -s "$run/reference_quality/report.json"
            source_dir="$run/source_resume"
            smoke_dir="$run/smoke_resume"
        else
            replay=$5
            command="$module refine-reference $inputs --input $run/input/train --validation $run/input/validation"
            command+=" --replay $replay --output $run/reference_quality --steps 12000 &&"
        fi
        score_options="--quality --original-baseline $baseline"
        inputs="--baseline $run/reference_quality"
        fit_options="--validation $run/input/validation"
        smoke_input="$run/input/validation"
        smoke_options="--score-split validation"
    fi
    command+=" $module fit $inputs --input $run/input/train --output $smoke_dir --steps 2 --limit 1 $fit_options &&"
    command+=" $module score $inputs --input $smoke_input --oracle $run/truth/oracle.json --output $smoke_dir --limit 1 $smoke_options &&"
    command+=" $module fit $inputs --input $run/input/train --output $run/result --steps 20000 $fit_options &&"
    command+=" $module score $inputs --input $run/input/test --oracle $run/truth/oracle.json --output $run/result $score_options"
else
    echo "Unknown twin update mode: $mode" >&2
    exit 2
fi
command=${command:-"$envdir/bin/python -u -m $trainer $args"}
tmux new-session -d -e "CUDA_VISIBLE_DEVICES=$gpu" -e "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" \
    -e "PATH=$PATH" -e "CUDA_HOME=$CUDA_HOME" -e "CPATH=$CPATH" -e "LIBRARY_PATH=$LIBRARY_PATH" \
    -e "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" -e "TORCH_EXTENSIONS_DIR=$TORCH_EXTENSIONS_DIR" \
    -e "MAX_JOBS=$MAX_JOBS" -e "OMP_NUM_THREADS=$OMP_NUM_THREADS" -s "$name" -c "$source_dir" \
    "($command) >$run/$mode.log 2>&1; echo \$? >$run/$mode.exit"
tmux has-session -t "=$name"
