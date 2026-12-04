# Open-vocabulary 3D semantic memory

Grounding DINO detects prompted objects and SAM 2.1 produces RGB-resolution
masks. The pipeline backprojects masked optical depth into the Isaac Sim world
frame, groups observations across camera poses, and saves representative crops.
It assigns cluster IDs to Gaussians using nearby RGB-D surface points,
depth-consistent votes from at least two views, and Gaussian opacity.

## Inputs

- A [validated RGB-D survey](../../tools/rgbd_capture/) with its checksums and camera poses.
- The [trained 3DGS scene](../map_building/) from the same survey with its
  `model_manifest.json` and checkpoint. The arrays use checkpoint row order.
- Hand-drawn annotations for 6–10 objects on frames omitted from multi-view
  association. The [annotation example](../../configs/semantic_memory/evaluation_small_v1.json)
  describes the warehouse reference survey. Supply matching annotations when using another capture.

## Run on the server

Use Linux with a CUDA-capable RTX 3090, tmux, Python 3, and the Conda environment
from scene training under `$root/envs/rx-gs`. Add Conda to `PATH` or set
`CONDA_EXE` to its executable. Run the setup command from the repository root.

```bash
root=/path/to/project-data
bash server/feature_extraction/setup_semantic_memory.sh \
  "$root" configs/semantic_memory/open_vocab_small_v1.json
```

Setup clones the training environment and caches the pinned model weights.
Setup status and logs are under `$root/runs/semantic_memory/setup/`.

From Windows PowerShell with OpenSSH configured, start the server job and check
its progress. Use absolute server paths without spaces. The optional
`-EvaluationFile` points to local JSON annotations.

```powershell
$job = '.\tools\semantic_memory\perception_job.ps1'
$server = 'gpu-server'
$root = '/path/to/project-data'
& $job -Action Start -Server $server -ProjectRoot $root `
  -Capture '/path/to/verified-survey' -GsManifest '/path/to/model_manifest.json' `
  -EvaluationFile '.\warehouse_annotations.json'
& $job -Action Status -Server $server -ProjectRoot $root
```

To reuse machine-specific values, put `Server`, `ProjectRoot`, `Capture`,
`GsManifest`, and optionally `EvaluationFile` in a PowerShell data hashtable
at `tools/semantic_memory/.env.perception.psd1`. The repository ignores this file.
Explicit parameters override the local settings.

The run writes frame detections, masks, 3D points, and representative views
under `result/`. The semantic-memory manifest links the cluster ID and
confidence arrays to the SHA-256 and Gaussian count of the frozen checkpoint.
The held-out evaluation report and annotated images are under `result/evaluation/`.

On the reference warehouse survey, 183 sampled frames yielded 60 candidate
clusters. The pipeline matched 6 of 8 annotated targets to 3D clusters, with
a median visible-surface center error of 9.6 cm.
