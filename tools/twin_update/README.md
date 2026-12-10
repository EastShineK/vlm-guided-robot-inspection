# Observation-based digital twin updates

The robot surveys staged changes in an Isaac Sim warehouse. Synchronized RGB-D and camera poses provide multi-view evidence for additions and removals. The server saves a new 3DGS checkpoint and semantic map after a confirmed edit. The evaluator receives the USD ground truth after the sensor-driven edits are saved and scores them on a held-out camera visit.

## Setup

Use the [local Isaac Sim and ROS setup](../../server/target_verification/README.md) and the [Linux server layout](../inspection_evaluation/README.md). Put `pixi.exe`, Python 3.11 or later via `py -3`, and OpenSSH on the Windows `PATH`. The server uses the project environments `rx-perception`, `rx-vlm`, and `rx-gs` under `envs/`, the corresponding cached models under `cache/`, `tmux`, and an idle CUDA GPU. The CUDA build settings used for the experiment target the RTX 3090 (compute capability 8.6).

Set these values in your PowerShell session before starting the jobs. The base manifest and semantic memory must refer to the same frozen 3DGS checkpoint.

| Variable | Value |
|---|---|
| `VRI_ROS_WORKSPACE` | Windows ROS workspace with `pixi.toml` |
| `VRI_ISAAC_SIM_BAT` | Windows path to `isaac-sim.bat` |
| `VRI_TWIN_SERVER` | OpenSSH host alias or `user@host` with batch authentication |
| `VRI_TWIN_PROJECT_ROOT` | Absolute Linux project directory containing `envs/` and `cache/` |
| `VRI_TWIN_BASE_MANIFEST` | Absolute Linux path to the base `model_manifest.json` |
| `VRI_TWIN_SEMANTIC_MEMORY` | Absolute Linux path to the matching semantic memory directory |
| `VRI_TWIN_LOCAL_SURVEY` | Local baseline RGB-D survey directory containing `frames.jsonl`, used for high-resolution capture |
| `VRI_TWIN_LEGACY_CAPTURE` | Absolute Linux path to the baseline RGB-D survey containing `frames.jsonl`, used for refinement |
| `VRI_TWIN_LEGACY_SPLIT` | Absolute Linux path to the reconstruction's original `split.json` |
| `VRI_TWIN_FEATURE_RUN` | Absolute Linux path to a completed functional update run under `runs/twin_update/`, used for refinement |

Use Linux paths without spaces. Assign values with PowerShell syntax such as `$env:VRI_TWIN_SERVER = 'robot-gpu'`. Run the commands below from the repository root.

## Capture and process warehouse changes

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\twin_update\twin_job.ps1 -Action Start
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\twin_update\twin_job.ps1 -Action Status
```

Once `capture.state` reaches `passed`, start `-Action Process` with the same script. `-RunId` selects a specific run and defaults to the latest for processing and status. If the final capture visit needs recovery, `-Action Recover -RunId <capture-run-id>` acquires the planned holdout in a fresh simulator session and reuses the successful visits. `-Action Reprocess -RunId <capture-run-id>` starts a new processing run from a verified capture.

The local run under `local_runs/twin_update/` contains the status, `report.json`, and `comparison.png`. On Linux, the corresponding `runs/twin_update/` directory also contains the evidence, updated checkpoints and semantic maps. `processing.state: passed` records the comparison verdict. `review_required` keeps the results for inspection.

## Refine the reference scene and changed regions

Set the four survey/refinement variables in the table and point `VRI_TWIN_FEATURE_RUN` to the completed run from the preceding section. The capture job uses calibrated preset camera poses in the simulator. The Linux job checks CUDA first, then optimizes the reference scene and each changed region from separately assigned training views.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\twin_update\quality_job.ps1 -Action Start
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\twin_update\quality_job.ps1 -Action Status
```

Start `-Action Train` after capture is `passed`. The local `local_runs/twin_quality/` run receives the report and the held-out comparison renders. The Linux run under `runs/twin_quality/` also stores checkpoints and logs. Training settings are in [high_detail.json](../../configs/twin_update/high_detail.json), and the functional survey positions are in [warehouse_survey.json](../../configs/twin_update/warehouse_survey.json).

## Warehouse results

The first experiment verified the addition of a drum, the removal of a fire extinguisher, temporary occlusion, and absence of change. The robot captured 40 synchronized RGB-D frames. Three camera visits supplied the change evidence and the fourth was held out. The evaluator recorded two true changes, zero false positives, and zero false negatives.

The refinement experiment used 302 RGB-D frames at 1280 × 960, followed by 60,000 optimization steps for the reference scene and 20,000 per changed region. The table reports RGB PSNR from independent evaluation views.

| Evaluation | Initial PSNR (dB) | Refined PSNR (dB) |
|---|---:|---:|
| Reference scene, high-resolution area of interest | 14.62 | 30.70 |
| Drum addition region | 17.95 | 34.63 |
| Extinguisher removal region | 16.73 | 26.41 |
| Reference scene, original low-resolution views | 29.10 | 27.97 |

The reference rows compare the original and refined reference scenes. The object rows compare the initial functional edits with the optimized edits. These results describe the simulated warehouse and its selected objects.

## Regression tests

Run with an environment that provides NumPy, SciPy, and Pillow.

```bash
python -m unittest server.twin_update.test_evidence server.twin_update.test_quality_data
```
