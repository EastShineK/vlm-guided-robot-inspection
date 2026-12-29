# VLM-Guided Robot Inspection

A simulated warehouse robot takes a request such as “Find the red fire extinguisher,” drives to a reachable viewpoint, and verifies the target with its live camera. It also updates a 3D Gaussian Splatting (3DGS) digital twin when RGB-D observations confirm that an object appeared or disappeared.

> **Simulation setup.** The robot runs in NVIDIA Isaac Sim with ROS 2 and Nav2. Navigation uses simulator poses and a prebuilt occupancy map. USD change labels go to a separate evaluator.

![Nova Carter drives around a box placed in its path during an Isaac Sim trial](docs/reference/warehouse-obstacle-avoidance.gif)

The viewport recording shows Nova Carter replanning around a box placed in its path.

| Find and verify the red extinguisher | Capture a new drum for the digital twin |
| --- | --- |
| [![Recorded first and second camera views with the Nav2 poses and verification outcomes](docs/reference/extinguisher-inspection.gif)](docs/reference/extinguisher-inspection.gif) | [![Recorded RGB-D survey views and camera positions around the added drum](docs/reference/drum-survey.gif)](docs/reference/drum-survey.gif) |

These two loops replay saved robot camera frames and poses. The extinguisher episode goes from a language request to a second view and live verification. The drum survey shows six Nav2 capture stops after the drum appears.

![A drum addition from a held-out robot viewpoint, showing live RGB, the twin before addition, the RGB-D seed, and the twin refined from 24 training viewpoints](docs/reference/barrel-addition-multiview.jpg)

| Drum removal | Inspecting an extinguisher from a second viewpoint |
| --- | --- |
| ![The updated 3DGS render matches the newly empty space in the robot image](docs/reference/barrel-removal.jpg) | ![The projected target is too small in the first view and visible in the second](docs/reference/inspection.jpg) |

The drum addition image uses a held-out view from a separate multi-view update study. The 24-view model recovers the handle and rim more clearly than the RGB-D seed.

## What it does

- **Find a named object.** A vision-language model (VLM) parses the request into a structured task. The semantic object map supplies candidates and representative views.
- **Drive and verify.** Nav2 checks reachability and drives to the observation pose. After the robot stops, the VLM checks a fresh camera image. Weak evidence can trigger another reachable observation.
- **Add and remove objects in 3D.** Multi-view RGB-D confirms a change before the pipeline edits the 3DGS checkpoint and semantic object map.
- **Revisit poorly observed surfaces.** The robot uses surface coverage and rendering errors to choose where to capture more images.

## How it works

![Inspection loop, digital twin maintenance and the evaluator-only USD boundary](docs/reference/architecture.png)

In the extinguisher example, the first view spanned 9.8 pixels across the target and the evidence gate returned `uncertain`. Nav2 reached a second pose after 12.0 m of travel. The target then spanned 41.7 pixels and the verifier returned `verified`. [Recorded task](docs/sample-task.json) · [Recorded result](docs/sample-result.json)

## Requirements

- Windows workstation with Isaac Sim 6.0.1, ROS 2 Jazzy, Nav2 and the NVIDIA Pixi ROS workspace.
- Linux GPU server with a CUDA 12.6-compatible NVIDIA driver, Conda, OpenSSH and tmux for inference and 3DGS training.
- Python 3.12 for the standalone CPU checks.

| Setup | What was verified |
| --- | --- |
| Windows workstation and Linux RTX 3090 server | Robot RGB-D collection, warehouse inspection, twin updates and coverage refinement. The benchmark setup uses two GPUs. |
| Standalone Python environment | 40 server-side tests covering semantic memory, task planning, verification, scoring and twin updates. |

## Install

~~~powershell
git clone https://github.com/EastShineK/vlm-guided-robot-inspection.git
Set-Location vlm-guided-robot-inspection
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r docs/smoke-requirements.txt
~~~

For the full pipeline, install Isaac Sim and provision the Jazzy workspace. Use the environment and model setup in the component guides. [Workstation and GPU setup](docs/reproduce.md#experiment-environment)

## Collect the data

Set the Isaac Sim and ROS workspace paths, then start a robot survey from the repository root.

~~~powershell
$env:VRI_ISAAC_SIM_BAT = 'C:/path/to/IsaacSim/isaac-sim.bat'
$env:VRI_ROS_WORKSPACE = 'C:/path/to/isrws/jazzy_ws'
$capture = '.\tools\rgbd_capture\rgbd_capture_job.ps1'
powershell -NoProfile -ExecutionPolicy Bypass -File $capture -Action Start -Width 1280 -Height 960 -SurveyOnly
powershell -NoProfile -ExecutionPolicy Bypass -File $capture -Action Status
~~~

The survey saves synchronized RGB, depth, calibration and camera poses. The high-resolution warehouse experiment collected **423 RGB-D pairs** across **18 Nav2 goals**. A new survey can be transferred to the GPU server for training. [Survey files and transfer procedure](docs/reproduce.md#collect-and-train-a-scene)

## Run

After building the scene memory and setting up the verifier and local scene, queue a live inspection from PowerShell. [Launch order and fixture settings](server/target_verification/README.md#run)

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\target_verification\episode_job.ps1 -Action Queue -Target Extinguisher
~~~

| To run | Guide |
| --- | --- |
| Train the baseline scene and index objects | [Metric 3DGS training](server/map_building/README.md) · [Semantic memory](server/feature_extraction/README.md) |
| Generate requests and inspect the live results | [Object query](server/task_planning/README.md) · [Live verification](server/target_verification/README.md) |
| Exercise distant, occluded, wrong-object and blocked cases | [Active re-observation](tools/active_reobservation/README.md) |
| Compare inspection baselines | [Inspection evaluation](tools/inspection_evaluation/README.md) |
| Edit or refine the twin | [Object addition and removal](tools/twin_update/README.md) · [Coverage-guided refinement](tools/scene_coverage/README.md) |

## Check a result

~~~powershell
& .\.venv\Scripts\python.exe -m pytest -q --import-mode=importlib -o consider_namespace_packages=true server
~~~

| Experiment | Measured result |
| --- | --- |
| Final warehouse inspection tasks | **13/30** with 3DGS and re-observation, and **13/30** with the matched representative-keyframe condition |
| Updates across three Isaac Sim asset scenes | **9/9 cases** passed with six held-out views per object. This batch used preset camera poses. |
| Robot revisits with the same image budget | **37.40%** sufficient surface coverage with coverage and render-error cues, **28.82%** with coverage alone, and **16.88%** with a fixed route |

[Full evaluation tables, held-out renders and failure cases](docs/results.md)

## Repository layout

~~~text
ros2_ws/src/    Navigation helpers, RGB-D capture and dataset validation
configs/        Sensor, Nav2, model and experiment settings
server/         3DGS training, semantic memory, VLM services and scoring
tools/          Capture, evaluation and update launchers
docs/           Experiment results, reproduction guide and sample records
docs/reference/ Diagrams, demo GIFs and comparisons
~~~

## Limitations

- **Simulation.** The robot uses simulator poses and a prebuilt occupancy map. Evaluation used Isaac Sim scenes.
- **Inspection success.** The benchmark observed equal success for 3DGS and representative keyframes under matched re-observation.
- **Scene quality.** The twin is refined offline. Floor markings and distant surfaces can remain blurry. The final floor update improved the mean target-region score, with two of four fresh robot views regressing.

## Assets and references

The preview and comparisons use renders from VRI's Isaac Sim experiments. Obtain the simulator assets and model weights from their upstream distributions. [Isaac Sim setup and asset sources](docs/reproduce.md#experiment-environment) · [Original 3D Gaussian Splatting paper and code](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
