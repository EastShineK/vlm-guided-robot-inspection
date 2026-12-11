# Coverage-guided 3DGS refinement

Nova Carter captures synchronized 1280 × 960 RGB-D and camera poses during an
Isaac Sim warehouse survey. Observed depth populates a voxel map. A surface is
well observed when nearby views provide support from multiple directions. Nav2
visits eligible viewpoints ranked by predicted coverage gain per travel cost.
The fixed and active routes start from the same pose and use the same image
budget. Reserved evaluation poses and near-duplicate camera poses are excluded
from capture selection. Training and evaluation use robot observations.

## Setup

Use the [local Isaac Sim and ROS setup](../../server/target_verification/README.md)
and the [3DGS server environment](../twin_update/README.md#setup).
Set `VRI_ROS_WORKSPACE`, `VRI_ISAAC_SIM_BAT`, `VRI_TWIN_SERVER`, and
`VRI_TWIN_PROJECT_ROOT` in PowerShell. The Linux project directory needs the
`envs/rx-gs` environment with CUDA, PyTorch, gsplat 1.5.3, and fused-ssim.
The workflow uses OpenSSH batch authentication and tmux.

## Collect and compare

Run the commands from the repository root in PowerShell. They start background
jobs and print the run ID and status file. Assign the printed run ID to
`$coverageRun` for subsequent commands.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\scene_coverage\coverage_job.ps1 -Action Start
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\scene_coverage\coverage_job.ps1 -Action Status -RunId $coverageRun
```

`-BaselineRunId` reuses a validated high-resolution survey from
`tools/rgbd_capture/rgbd_capture_job.ps1`. If the paired routes finished and the
independent capture is incomplete, `-Action Start -ResumeRunId $coverageRun`
collects the missing views in a new run. Use its printed ID for follow-up jobs.

The server trains a baseline and three controls from the same baseline
checkpoint. These use more iterations on the same images, ten fixed-route
images, and ten active-route images, respectively. A CUDA smoke run precedes
the full fit. Check `report.json` and `comparisons/` locally when evaluation
finishes. A completed comparison can return `review_required` when a quality
threshold is missed.

## Diagnose and refine

Once the coverage run has downloaded its report, verify
`cart_reference` in [quality_followup.json](../../configs/scene_coverage/quality_followup.json).
It identifies a robot test frame containing the cart and a normalized
`[left, top, right, bottom]` box. Use the reference image and pose from the
locally saved `capture/sensor/` dataset. The residual job uses the earlier
evaluation images for diagnosis and requests fresh images for scoring.

```powershell
$sweepRun = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\scene_coverage\quality_job.ps1 -RunId $sweepRun -SourceRunId $coverageRun
```

Check status with `coverage_job.ps1 -Action Status -RunId $sweepRun`. If the
residual route completed and fresh views are missing, start a new quality run
with `-CaptureRunId $sweepRun` and the same `-SourceRunId`. Reassign
`$sweepRun` to the successful run ID.

After the residual comparison report is available, compare fixed density and
adaptive density control (ADC) using the same initial splats and robot images.
The robot captures extra cart views when its close-range and multi-direction
support is insufficient.

```powershell
$densityRun = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\scene_coverage\cart_job.ps1 -RunId $densityRun -PriorRunId $coverageRun -SweepRunId $sweepRun
```

If the cart capture produces a supplemental checkpoint and comparison, use
it to refine the visible floor color. The floor fit optimizes spherical
harmonics for selected Gaussians and checks that their geometry and opacity
remain identical. A missed floor threshold triggers a separate retake.

```powershell
$floorRun = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\scene_coverage\floor_job.ps1 -RunId $floorRun -PriorRunId $coverageRun -SweepRunId $sweepRun -DensityRunId $densityRun
```

Use the status command with each run ID. Reports and comparison images are
saved under `local_runs/scene_coverage/<run-id>/`. The Linux counterpart under
`runs/scene_coverage/<run-id>/` also stores the training logs and checkpoints.
