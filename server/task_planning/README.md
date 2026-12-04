# Natural-language object queries

Qwen3-VL-4B-Instruct converts a Korean or English inspection command into a
validated task. The parser records each raw response and can retry once after a
validation error. The retriever ranks objects in the
[semantic memory](../feature_extraction/) by category, color, spatial relation,
and observation confidence. Unresolved or unsupported constraints produce
explicit statuses and keep candidates ineligible for approach planning.

## Run on the server

Use Linux with an RTX 3090, tmux, Python 3, and the semantic-memory Conda
environment under `$root/envs/rx-perception`. Add Conda to `PATH` or set
`CONDA_EXE` to its executable. Run setup from the repository root.

```bash
root=/path/to/project-data
bash server/task_planning/setup_object_query.sh "$root" configs/object_query/qwen_parser.json
```

Setup caches the pinned Qwen snapshot and writes its status and log under
`$root/runs/object_query/setup/`. The launcher takes the semantic-memory
directory and the corresponding frozen 3DGS model manifest.

```powershell
$job = '.\tools\object_query\query_job.ps1'
$server = 'gpu-server'
$root = '/path/to/project-data'
& $job -Action Start -Server $server -ProjectRoot $root `
  -SemanticMemory '/path/to/semantic_memory' -BaseManifest '/path/to/model_manifest.json'
& $job -Action Status -Server $server -ProjectRoot $root
```

Use absolute server paths without spaces. To reuse local values, put `Server`,
`ProjectRoot`, `SemanticMemory`, and `BaseManifest` in a PowerShell data
hashtable at `tools/object_query/.env.query.psd1`. The repository ignores this
file. Explicit parameters override local settings.

The [warehouse benchmark](../../configs/object_query/warehouse_commands.jsonl)
uses the cluster IDs from the reference warehouse run. For a different map,
provide matching expected IDs and map direction metadata to
`python -m server.task_planning.evaluate_parser`. Use `--instruction` in
place of `--tasks` to query a single command.

Each run writes the schema, raw replies, validated tasks, ranked candidates,
and evaluation under `result/`. The reference run passed all 30 schemas,
found the expected top-ranked cluster in 15 of 16 scored requests, and kept
all 14 unresolved or unsupported requests out of approach planning.

## Check an observation pose locally

Use a running Nav2 instance and the calibrated planar transform from `map`
to the Isaac Sim world. The local tool checks clearance and line of sight in
the costmap, then uses `ComputePathToPose` to score the feasible observation
poses. It outputs a checked pose and the path length.

```text
python tools/object_query/check_observation_pose.py --request-result REQUEST_JSON --cluster-id CLUSTER_ID --world-from-map X_M Y_M YAW_RAD
```

Run unit tests from the repository root with NumPy, SciPy, and jsonschema.

```bash
python -m unittest server.task_planning.test_object_query
```
