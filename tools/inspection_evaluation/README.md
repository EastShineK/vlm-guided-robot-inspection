# Inspection evaluation

The warehouse benchmark compares seven approaches on the same instructions and fixture seeds. The robot runs in Isaac Sim with ROS 2 and Nav2. The server runs Qwen, RGB-D detection, 3DGS rendering, and paired scoring. The USD oracle runs separately from robot inference.

## Configure

Follow the [live verification setup](../../server/target_verification/README.md) for the local Isaac Sim and ROS workspace. The Linux server needs the project's `rx-vlm`, `rx-perception`, and `rx-gs` environments, cached model weights, and two idle GPUs. Copy `evaluation.example.psd1` to `.env.evaluation.psd1` and fill in your SSH host alias and artifact paths. Use the same survey capture that produced the frozen 3DGS and semantic memory. The semantic memory directory must sit alongside the `frame_evidence` directory from semantic memory extraction.

Export the evaluator's USD catalog once for the warehouse scene. From the repository root in PowerShell, set the two local paths for your installation:

```powershell
$repo = (Get-Location).Path
$env:VRI_ROS_WORKSPACE = 'C:/path/to/jazzy_ws'
$env:VRI_ISAAC_SIM_BAT = 'C:/path/to/isaac-sim.bat'
$env:PYTHONPATH = "$repo/ros2_ws/src/rgbd_capture;$repo/ros2_ws/src/inspection_navigation"
$runs = Join-Path $repo 'local_runs/inspection_evaluation'
New-Item -ItemType Directory -Force -Path $runs | Out-Null
$catalogRun = Join-Path $runs ('catalog_' + (Get-Date -Format yyyyMMdd_HHmmss))
pixi run --manifest-path "$env:VRI_ROS_WORKSPACE/pixi.toml" python .\tools\inspection_evaluation\probe_scene.py --session $catalogRun
```

## Run

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\inspection_evaluation\evaluation_job.ps1 -Action Start
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\inspection_evaluation\evaluation_job.ps1 -Action Status
```

Use `-RunId` to inspect a specific run and `-Catalog` to select a particular USD export. The runner freezes the instructions, scoring inputs, and source under `local_runs/inspection_evaluation/`. The development split has 84 trials, followed by 210 final trials when evidence coverage checks pass. Final outputs include a JSON report, paired confidence intervals, per-trial CSV files, a comparison plot, and a failure case index. A `passed` status means the batch and its coverage checks finished.

## Warehouse results

The completed run recorded 294 trials. On the 30 final tasks, the semantic object map achieved 8 successes. The semantic object map paired with 3DGS and active reobservation achieved 13 successes. The same object map paired with representative RGB-D keyframes and active reobservation also achieved 13 successes. Each active reobservation method completed eight follow-up verifications. The observed paired success difference between those two methods was zero, with a paired bootstrap 95% interval of −10 to +10 percentage points.

## Regression tests

```bash
python -m unittest server.inspection_evaluation.test_geometry server.task_planning.test_reobservation
```
