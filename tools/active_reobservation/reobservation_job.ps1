[CmdletBinding()]
param(
    [ValidateSet('Start','Status')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [string]$ScenarioConfig
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/active_reobservation'
if ($Action -eq 'Start') {
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'A warehouse session is already running'
    }
    . "$PSScriptRoot/settings.ps1"
    $settings = Get-ReobservationSettings -ForStart
    $server = $settings.Server
    $remote = $settings.ProjectRoot
    if (!$RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $session = Join-Path $runs $RunId
    if (Test-Path -LiteralPath $session) { throw "Run already exists: $session" }
    $jobConfig = @{server = $server; port = 8010; query_requests = $settings.LocalQueryRequests }
    if ($ScenarioConfig) { $jobConfig.scenario_config = (Resolve-Path -LiteralPath $ScenarioConfig).Path }
    $service = "$remote/runs/active_reobservation/service"
    $opts = @('-o','BatchMode=yes','-o','StrictHostKeyChecking=yes')
    & ssh @opts $server "mkdir -p $service"
    if ($LASTEXITCODE) { throw 'Cannot prepare the verification service directory' }
    & scp -q @opts "$PSScriptRoot/start_verifier.sh" "${server}:$service/"
    if ($LASTEXITCODE) { throw 'Cannot deploy the verification service launcher' }
    & ssh @opts $server "bash $service/start_verifier.sh $remote $($settings.VerificationCode) $($settings.SemanticMemory) $($settings.BaseManifest)"
    if ($LASTEXITCODE) { throw 'Verification service startup failed' }

    New-Item -ItemType Directory -Path $session | Out-Null
    $request = $jobConfig | ConvertTo-Json
    [IO.File]::WriteAllText("$session/episode_request.json", $request, [Text.UTF8Encoding]::new($false))
    $env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
    $workspace = if ($env:VRI_ROS_WORKSPACE) { $env:VRI_ROS_WORKSPACE } else { Join-Path (Split-Path $root -Parent) 'isrws/jazzy_ws' }
    $options = @{
        FilePath = "$env:LOCALAPPDATA/pixi/bin/pixi.exe"
        ArgumentList = 'run python -u "' + "$PSScriptRoot/run_suite.py" + '" "' + $session + '"'
        WorkingDirectory = $workspace; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$session/job.out.log"; RedirectStandardError = "$session/job.err.log"
    }
    $process = Start-Process @options
    $collector = @{
        FilePath = 'powershell.exe'
        ArgumentList = '-NoProfile -ExecutionPolicy Bypass -File "' + "$PSScriptRoot/collect_results.ps1" + '" -RunId ' + $RunId
        WorkingDirectory = $root; WindowStyle = 'Hidden'
        RedirectStandardOutput = "$session/collection.out.log"; RedirectStandardError = "$session/collection.err.log"
    }
    Start-Process @collector
    [pscustomobject]@{ session = $session; launcher_pid = $process.Id }
    return
}
if (!$RunId) {
    $latest = Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' |
        Sort-Object Name -Descending | Select-Object -First 1
    if (!$latest) { throw 'No active-reobservation runs found' }
    $RunId = $latest.Name
}
$session = Join-Path $runs $RunId
$statusFile = Join-Path $session 'STATUS.json'
if (!(Test-Path -LiteralPath $statusFile)) {
    [pscustomobject]@{ state = 'starting'; session = $session }
    return
}
$status = Get-Content -Encoding utf8 -Raw -LiteralPath $statusFile | ConvertFrom-Json
if ($status.state -in ('running','scene_ready')) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($status.worker_pid)"
    if (!$process -or $process.CommandLine -notlike "*run_suite.py*$RunId*") { $status.state = 'interrupted' }
}
foreach ($name in @('episode_progress','case_results','artifact_status','route_retry')) {
    $path = Join-Path $session "$name.json"
    if (Test-Path -LiteralPath $path) {
        $value = Get-Content -Encoding utf8 -Raw -LiteralPath $path | ConvertFrom-Json
        if ($name -eq 'case_results') {
            $value = $value | Select-Object id,passed,terminal,error
        }
        $status | Add-Member -NotePropertyName $name -NotePropertyValue $value
    }
}
$combinedPath = Join-Path $session 'combined_report.json'
if (Test-Path -LiteralPath $combinedPath -PathType Leaf) {
    $combined = Get-Content -Encoding utf8 -Raw -LiteralPath $combinedPath | ConvertFrom-Json
    $status | Add-Member -NotePropertyName combined_result -NotePropertyValue (
        $combined | Select-Object state, scenario_count, successful_reobservations, non_floor_contact_reports
    )
}
$status | ConvertTo-Json -Depth 10
