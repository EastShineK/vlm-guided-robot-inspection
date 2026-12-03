# Metric 3D Gaussian Splatting

Train a scene from a validated Isaac Sim RGB-D survey. The converter writes
COLMAP cameras and images from the recorded poses and seeds Gaussians from
training depth. It preserves the Isaac Sim world frame and metric scale.

## Run on the training server

Use Linux with an RTX 3090, a CUDA 12.6-compatible NVIDIA driver, Conda, Git,
Python 3, and tmux. Add Conda to `PATH` or set `CONDA_EXE` to its executable.
Use a survey transferred by
[`transfer_rgbd_dataset.py`](../../tools/rgbd_capture/transfer_rgbd_dataset.py)
with its `SHA256SUMS`, `manifest.json`, and passed `validation_report.json`.

From the repository root, set the two data paths and start a tmux session.

```bash
root=/path/to/project-data
capture=/path/to/verified-survey
code="$PWD/server/map_building"
mkdir -p "$root/runs/map_building"
run=$(mktemp -d "$root/runs/map_building/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")

tmux new-session -d -s "$(basename "$run")" -- env "PATH=$PATH" "CONDA_EXE=${CONDA_EXE:-conda}" bash -c '
  exec >"$4/job.log" 2>&1
  bash "$1/bootstrap_training.sh" "$2" &&
    exec python3 "$1/run_training.py" --root "$2" --source "$3" --run-dir "$4"
' _ "$code" "$root" "$capture" "$run"
```

Setup records its status in `$root/runs/map_building/setup/STATUS.json` and
its output in `setup.log` in the same directory. Once training starts, check
`$run/STATUS.json` and the logs in `$run`. The runner verifies the capture
hashes and runs a 1,000-iteration smoke test before full training at 12,000
iterations. Use a new run directory for each invocation.

A successful run writes the final checkpoint to `full/ckpts/`, the Gaussian
cloud to `full/ply/frozen.ply`, and renders to `full/renders/`.
`full/model_manifest.json` records held-out PSNR, SSIM, and LPIPS, output
hashes, and the Gaussian count.
