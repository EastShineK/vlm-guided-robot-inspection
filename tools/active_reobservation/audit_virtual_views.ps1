[CmdletBinding()]
param(
    [ValidateSet('Start','Status')][string]$Action = 'Status',
    [Parameter(Mandatory)][ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [ValidateSet('partial_occlusion','distant_observation')][string]$Case = 'partial_occlusion'
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/settings.ps1"
$settings = Get-ReobservationSettings
$server = $settings.Server
$remote = $settings.ProjectRoot
$base = "$remote/runs/active_reobservation/$RunId/virtual_views/$Case"
$code = "$base/code"
$name = "vri-observation-audit-$RunId-$Case"
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$local = Join-Path $root "local_runs/active_reobservation/$RunId/cases/$Case"
$opts = @('-o','BatchMode=yes','-o','StrictHostKeyChecking=yes')

function Invoke-AuditSsh([string]$Command) {
    & ssh @opts $server $Command
    if ($LASTEXITCODE) { throw "Audit SSH failed with exit code $LASTEXITCODE" }
}

if ($Action -eq 'Start') {
    $plan = Get-Content -Raw -Encoding utf8 "$local/candidate_goals.json" | ConvertFrom-Json
    $capture = Get-Content -Raw -Encoding utf8 "$local/initial_view/capture.json" | ConvertFrom-Json
    $target = Get-Content -Raw -Encoding utf8 "$local/candidate.json" | ConvertFrom-Json
    $views = @(@{id = 'initial_camera'; T_world_camera = $capture.T_world_camera})
    foreach ($candidate in ($plan.candidates | Where-Object reachable)) {
        $views += @{id = $candidate.goal_id; T_world_camera = $candidate.camera_pose_world}
    }
    if ($views.Count -lt 2) { throw 'Expected at least one checked follow-up camera' }
    $payload = @{cluster_id = $target.cluster_id; intrinsics = $capture.intrinsics; views = $views } | ConvertTo-Json -Depth 10
    $bundle = Join-Path $local 'virtual_view_bundle.json'
    [IO.File]::WriteAllText($bundle, $payload, [Text.UTF8Encoding]::new($false))
    Invoke-AuditSsh "mkdir -p $base"
    Invoke-AuditSsh "mkdir $code && mkdir -p $code/server/map_building $code/server/feature_extraction"
    & scp -q @opts "$root/server/map_building/render_observation_views.py" "${server}:$code/server/map_building/"
    if ($LASTEXITCODE) { throw 'Cannot deploy virtual renderer' }
    & scp -q @opts "$root/server/feature_extraction/rgbd.py" "$root/server/feature_extraction/gaussian_memory.py" "${server}:$code/server/feature_extraction/"
    if ($LASTEXITCODE) { throw 'Cannot deploy renderer utilities' }
    & scp -q @opts $bundle "${server}:$base/"
    if ($LASTEXITCODE) { throw 'Cannot upload camera bundle' }
    $gpus = Invoke-AuditSsh 'nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits'
    $gpu = $gpus | ForEach-Object {
        $parts = $_ -split ','
        if ($parts.Count -eq 3 -and [int]$parts[1] -le 512 -and [int]$parts[2] -le 10) { $parts[0].Trim() }
    } | Select-Object -First 1
    if ($gpu -notmatch '^GPU-[0-9a-f-]+$') { throw 'An idle GPU is needed for the optional virtual-view audit' }
    $envdir = "$remote/envs/rx-gs"
    $memory = $settings.SemanticMemory
    $gs = $settings.BaseManifest
    $envOptions = "PATH=$envdir/bin:/usr/bin:/bin CUDA_VISIBLE_DEVICES=$gpu CUDA_HOME=$envdir CPATH=$envdir/targets/x86_64-linux/include LIBRARY_PATH=$envdir/targets/x86_64-linux/lib:$envdir/lib TORCH_CUDA_ARCH_LIST=8.6 TORCH_EXTENSIONS_DIR=$remote/cache/torch_extensions MAX_JOBS=6 OMP_NUM_THREADS=4"
    $launch = "env $envOptions $envdir/bin/python -u -m server.map_building.render_observation_views --bundle $base/virtual_view_bundle.json --semantic-memory $memory --base-manifest $gs --output $base/result"
    Invoke-AuditSsh "tmux new-session -d -s $name -c $code '$launch >$base/run.log 2>&1' && tmux has-session -t =$name"
    Write-Output $base
    return
}
Invoke-AuditSsh "if test -f $base/result/report.json; then cat $base/result/report.json; elif tmux has-session -t =$name 2>/dev/null; then echo running; else tail -n 16 $base/run.log; fi"
