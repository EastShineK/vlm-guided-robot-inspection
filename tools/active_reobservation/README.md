# Active reobservation

After an uncertain live verdict, the warehouse runner evaluates alternative camera poses around the target. It filters candidates against the Nav2 costmap, checks paths, and sends at most one follow-up goal. After the robot stops, the runner captures a fresh synchronized RGB-D pair and verifies the target again. The optional 3DGS audit renders the initial view and reachable alternatives after the run. Live target verdicts use the robot's camera.

## Configure

Follow the [live target verification setup](../../server/target_verification/README.md) for the Isaac Sim and ROS workspace, SSH host alias, and server environments. Use the same semantic memory, frozen 3DGS manifest, and object-query results as the warehouse fixtures. Add these entries to the ignored `tools/target_verification/.env.verification.psd1` configuration:

```powershell
VerificationCode   = '/path/to/verification_run/code'
LocalQueryRequests = 'C:/path/to/local/object_query/requests'
```

The code directory comes from a deployed verification run and contains `qwen_verifier.json` and the verifier modules. The local request directory needs the `color_01.json`, `color_03.json`, and `color_04.json` warehouse object-query results. The server uses the project `rx-vlm` environment and cached model. The virtual-view audit uses `rx-gs` and the frozen checkpoint referenced by the base manifest.

## Run

From the repository root, start the background job and check its status:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\active_reobservation\reobservation_job.ps1 -Action Start
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\active_reobservation\reobservation_job.ps1 -Action Status
```

Each run records the original verdict, candidate and path checks, fresh observations, and state transitions under `local_runs/active_reobservation/`. The virtual-view collector records its result separately in `artifact_status.json`.

After an initial navigation timeout or abort, `retry_failed_routes.ps1 -RunId <run-id>` retries eligible cases in a fresh warehouse. Check the original run again with `-Action Status -RunId <run-id>` to see its `combined_result`. The full `combined_report.json` records which run supplied each case.

## Validation

```bash
python -m unittest server.task_planning.test_reobservation server.task_planning.test_object_query server.target_verification.test_verification
```

The Isaac Sim experiment passed all four scenarios after an independent retry for the distant route. Both the partially obscured and distant extinguisher were verified after one additional observation each. The wrong object was rejected, and the blocked scenario ended without dispatching a follow-up goal. The runs recorded zero non-floor contact reports and saved 3DGS audit views for both successful follow-ups.
