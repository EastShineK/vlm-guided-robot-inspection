# Live target verification

Select an eligible object-query candidate and compute a reachable observation pose in Nav2. After arrival, the Isaac Sim robot waits for stationary odometry and captures an RGB frame newer than the request. The verifier compares the live image against the task criteria with a representative view from semantic memory. It returns a validated verdict with the evidence used for the decision.

The verifier binds to loopback on the server. The local runner uses OpenSSH forwarding to send the image and read the response. The camera pose and map frame determine the observation goal and optional image crop. The model returns evidence and a verdict. Local code applies the confidence threshold and handles timeouts and invalid responses.

## Configure

Use the `rx-vlm` environment and model cache from [object query](../task_planning/README.md). On Windows, the local scene uses the existing Isaac Sim, Pixi ROS workspace, Zenoh router, Nav2 configuration, and RGB-D camera launcher. Use `VRI_ROS_WORKSPACE` and `VRI_ISAAC_SIM_BAT` if their installations differ from the repository's sibling-directory layout.

Create the ignored `tools/target_verification/.env.verification.psd1` on each local checkout that launches the jobs. Use the paths corresponding to the supplied warehouse evaluation fixtures.

```powershell
@{
    Server             = 'inspection-server'
    ProjectRoot        = '/path/to/project'
    SemanticMemory     = '/path/to/semantic_memory'
    BaseManifest       = '/path/to/frozen_3dgs/model_manifest.json'
    Capture            = '/path/to/warehouse_rgbd_capture'
    QueryRequests      = '/path/to/object_query/result/requests'
    LocalQueryRequests = 'C:/path/to/local/object_query/requests'
}
```

`Capture` needs the survey's `rgb/` directory. Both request directories must contain the saved object-query JSON used by the fixtures and the live episode. The scripts also accept the settings as named PowerShell parameters.

## Run

From the repository root, start the verifier and check its status. The background job starts the loopback API and runs the 30-case warehouse evaluation.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\target_verification\verification_job.ps1 -Action Start
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\target_verification\verification_job.ps1 -Action Status
```

When the server prints `offline_ready`, bring up the local scene and wait for `scene_ready`. Then queue the extinguisher episode.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\target_verification\episode_job.ps1 -Action StartScene
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\target_verification\episode_job.ps1 -Action Status
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\target_verification\episode_job.ps1 -Action Queue -Target Extinguisher
```

Use `verification_job.ps1 -Action PublishEpisode -RunId <server-run-id> -EpisodeRunId <local-run-id>` after the local run passes. Server evaluation files are under `runs/target_verification/` in the configured project directory. The local episode records the request, selected pose, navigation result, live RGB, raw model response, and validated verdict under `local_runs/target_verification/`.

## Validation

```bash
python -m unittest server.target_verification.test_verification server.task_planning.test_object_query
```

The warehouse experiment produced valid responses for all 30 offline images. It verified 8 of 10 positive examples, rejected 7 of 10 negative examples, and withheld a verdict on all 10 degraded images. There were no false verifications in the 20 negative or degraded cases. The live extinguisher episode reached the planned observation pose and verified the red extinguisher in the newly captured RGB frame.
