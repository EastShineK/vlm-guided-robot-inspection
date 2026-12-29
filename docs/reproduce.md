# Reproduce the experiments

Start from the repository root. The CPU smoke test exercises the server-side logic on a fresh Python environment. The full experiments also require an Isaac Sim workstation, a configured ROS 2 workspace and a Linux GPU server.

## CPU smoke test

Use Python 3.12. The commands were verified in a new Windows virtual environment.

~~~powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r docs/smoke-requirements.txt
& $python -m pytest -q --import-mode=importlib -o consider_namespace_packages=true server
~~~

Expected output for this revision is `40 passed`. The tests cover semantic association, object queries, re-observation, verification, benchmark geometry and twin-update logic. Read the [sample structured task](sample-task.json) and [short result recorded from the distant-target episode](sample-result.json), or validate the task with the same schema used by the parser.

~~~powershell
& $python -c "import json; from pathlib import Path; from server.task_planning.task_schema import TASK_SCHEMA, validate; validate(TASK_SCHEMA, json.loads(Path('docs/sample-task.json').read_text(encoding='utf-8'))); print('sample task valid')"
~~~

## Experiment environment

| Component | Experiment setup |
| --- | --- |
| Simulator and robot | Windows, Isaac Sim Full 6.0.1-rc.7, Nova Carter, sample warehouse |
| ROS | ROS 2 Jazzy, Nav2 and `rmw_zenoh_cpp` in NVIDIA's Pixi workspace at `dd3eeede7912755996a18f4884285d9f50843f79` |
| Navigation | Simulator pose/TF, prebuilt occupancy map and the [repository's Nav2 configuration](../configs/nav2/carter_replanning.yaml) |
| GPU server | Linux, OpenSSH, Conda, tmux, CUDA 12.6-compatible driver and RTX 3090. The benchmark configuration uses two GPUs. |
| Models | Qwen VLM for language and visual checks, Grounding DINO and SAM 2.1 for semantic RGB-D association, and gsplat 1.5.3 for the coverage training runs |

Install Isaac Sim and its assets from NVIDIA, and provision the ROS workspace separately. In the Jazzy workspace's `pixi.toml`, set `isaac_sim_package_path` under `target.win.activation` to your Isaac Sim install directory. Point the repository launchers to that installation and workspace as shown below. Use an OpenSSH host alias for the GPU machine and your own project-data directory. [Isaac Sim downloads](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/download.html) · [NVIDIA ROS workspaces](https://github.com/isaac-sim/IsaacSim-ros_workspaces)

## Collect and train a scene

1. On the Windows workstation, configure the Isaac Sim and Jazzy paths. With OpenSSH available, choose the destination server. Start the detached survey and query its status. The survey writes a manifest, RGB and optical-axis depth, calibration, camera poses and timestamped frame records. At `local_ready`, the captures and validation report are available in the printed survey path.

   ~~~powershell
   $env:VRI_ISAAC_SIM_BAT = 'C:/path/to/IsaacSim/isaac-sim.bat'
   $env:VRI_ROS_WORKSPACE = 'C:/path/to/isrws/jazzy_ws'
   $env:VRI_TWIN_SERVER = 'gpu-server'
   $env:VRI_TWIN_PROJECT_ROOT = '/path/to/project-data'
   $capture = '.\tools\rgbd_capture\rgbd_capture_job.ps1'

   powershell -NoProfile -ExecutionPolicy Bypass -File $capture -Action Start -Width 1280 -Height 960 -SurveyOnly
   powershell -NoProfile -ExecutionPolicy Bypass -File $capture -Action Status
   ~~~

2. Copy the survey path from the status output into `$survey`. Transfer the dataset over SSH and verify the remote file counts and checksums.

   ~~~powershell
   $survey = 'C:/path/to/completed/survey'
   py -3 .\tools\rgbd_capture\transfer_rgbd_dataset.py $survey --host $env:VRI_TWIN_SERVER --server-root $env:VRI_TWIN_PROJECT_ROOT --receipt "$survey/../server_transfer.json"
   ~~~

3. On the Linux server, use the verified survey to train the [baseline 3DGS scene](../server/map_building/README.md), then build its [semantic object memory](../server/feature_extraction/README.md). The memory must match the checkpoint by SHA-256 and Gaussian count. Use the resulting manifest, semantic memory and matching RGB-D capture for the project jobs.

| Artifact | Records |
| --- | --- |
| [Robot RGB-D survey](../ros2_ws/src/rgbd_capture/rgbd_capture/rgbd_dataset_writer.py) | `frames.jsonl` indexes timestamps and the files under `rgb/`, `depth/`, `intrinsics/` and `poses/`. The survey also contains `manifest.json`, `validation_report.json` and `SHA256SUMS`. |
| [Trained scene](../server/map_building/README.md) | `model_manifest.json` identifies the checkpoint, camera convention and evaluated metrics. |
| [Structured inspection task](../server/task_planning/task_schema.py) | The validated JSON describes the intent, target attributes, evidence requirements and re-observation budget. |

## Run a mission and reproduce the comparisons

1. Generate the warehouse requests with the [language-to-object query pipeline](../server/task_planning/README.md), then follow the [live verification setup](../server/target_verification/README.md) for the verifier and local fixture paths. Once the verifier and scene are ready, queue `Extinguisher` with the episode launcher. Use the [re-observation runner](../tools/active_reobservation/README.md) to exercise the distant, occluded, wrong-object and blocked scenarios.
2. Run the [inspection evaluation](../tools/inspection_evaluation/README.md) with its evaluation fixture configuration. Use [the aggregation module](../server/inspection_evaluation/aggregate.py) to regenerate a table from scored episodes. The aggregate keeps development and final tasks distinct.
3. Run the [twin-update controls and held-out comparisons](../tools/twin_update/README.md). Use the [coverage runner](../tools/scene_coverage/README.md) for the high-resolution route comparison, ADC, and extra cart and floor views. A new capture creates new run IDs and may produce different scores.

The archived episode paths and held-out view IDs behind the demo are listed with the [results](results.md). The repository contains selected simulation outputs, configurations and sample records. Acquire simulator assets and model weights from their upstream sources and follow their respective terms. [Isaac Sim license FAQ](https://docs.isaacsim.omniverse.nvidia.com/6.0.0/common/license-faq.html) · [Original 3D Gaussian Splatting paper and code](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

## Repository map

| Path | Contents |
| --- | --- |
| [ros2_ws/src/](../ros2_ws/src/) | Navigation helpers, RGB-D recorders and dataset validation |
| [configs/](../configs/) | Nav2, sensor, perception and experiment settings |
| [server/](../server/) | Scene training, semantic memory, task parsing, verification and experiment scoring |
| [tools/](../tools/) | PowerShell entry points and experiment orchestration |
| [docs/](./) | Experiment results, sample task and reproducibility notes |
| [docs/reference/](reference/) | Diagrams, demo GIFs and comparisons |

The README presentation was inspired by the demo-first structure of [Open Reality View](https://github.com/niconielsen32/open-reality-view#readme).
