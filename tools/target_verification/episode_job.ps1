[CmdletBinding()]
param(
    [ValidateSet('StartScene', 'Queue', 'Status')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [ValidateRange(1024, 65535)][int]$ServerPort = 8010,
    [ValidateSet('Extinguisher','Forklift')][string]$Target = 'Extinguisher',
    [string]$Server,
    [string]$LocalQueryRequests
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$jobs = Join-Path $root 'local_runs/target_verification'
if ($Action -eq 'StartScene') {
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'Close or finish the current Isaac Sim or Nav2 session first'
    }
    if (-not $RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $workspace = if ($env:VRI_ROS_WORKSPACE) { $env:VRI_ROS_WORKSPACE } else { Join-Path (Split-Path $root -Parent) 'isrws/jazzy_ws' }
    $session = Join-Path $jobs $RunId
    New-Item -ItemType Directory -Path $session | Out-Null
    $env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
    $options = @{
        FilePath = "$env:LOCALAPPDATA/pixi/bin/pixi.exe"
        ArgumentList = 'run python -u "' + "$PSScriptRoot/run_scene.py" + '" "' + $session + '"'
        WorkingDirectory = $workspace; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$session/job.out.log"; RedirectStandardError = "$session/job.err.log"
    }
    $worker = Start-Process @options
    [pscustomobject]@{ session = $session; launcher_pid = $worker.Id }
    return
}
if (-not $RunId) {
    $latest = Get-ChildItem -LiteralPath $jobs -Directory -Filter 'run_*' |
        Sort-Object Name -Descending | Select-Object -First 1
    if (-not $latest) { throw 'No verification scene runs were found' }
    $RunId = $latest.Name
}
$session = Join-Path $jobs $RunId
$statusPath = Join-Path $session 'STATUS.json'
if (!(Test-Path -LiteralPath $statusPath)) {
    [pscustomobject]@{ state = 'starting'; session = $session }
    return
}
$status = Get-Content -Encoding utf8 -Raw -LiteralPath $statusPath | ConvertFrom-Json
if ($Action -eq 'Queue') {
    $localSettings = Join-Path $PSScriptRoot '.env.verification.psd1'
    if (Test-Path -LiteralPath $localSettings -PathType Leaf) {
        $settings = Import-PowerShellDataFile -LiteralPath $localSettings
        if (-not $Server) { $Server = $settings.Server }
        if (-not $LocalQueryRequests) { $LocalQueryRequests = $settings.LocalQueryRequests }
    }
    if ($Server -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$') {
        throw 'Queue requires -Server as an OpenSSH host alias or user@host.'
    }
    if (-not $LocalQueryRequests -or -not (Test-Path -LiteralPath $LocalQueryRequests -PathType Container)) {
        throw 'Queue requires -LocalQueryRequests pointing to the local copy of the object-query requests directory.'
    }
    $instruction = Join-Path $session 'episode_request.json'
    if ($status.state -ne 'scene_ready' -or (Test-Path -LiteralPath $instruction)) {
        throw 'The scene is not waiting for a verification episode'
    }
    $targetOptions = if ($Target -eq 'Forklift') {
        @{ task = 'color_02'; cluster = 'cluster_0000'; standoffs = @(2.0,2.5,3.0) }
    } else {
        @{ task = 'color_01'; cluster = 'cluster_0048'; standoffs = @(1.85,2.2,2.6) }
    }
    $query = (Resolve-Path -LiteralPath (Join-Path $LocalQueryRequests "$($targetOptions.task).json")).Path
    $payload = @{
        port = $ServerPort; server = $Server; query_result = $query
        cluster_id = $targetOptions.cluster; standoffs_m = $targetOptions.standoffs
    } | ConvertTo-Json
    $temporary = Join-Path $session 'episode_request.tmp'
    [IO.File]::WriteAllText($temporary, $payload, [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temporary -Destination $instruction
    [pscustomobject]@{ state = 'queued'; session = $session }
    return
}
if ($status.state -in @('running', 'scene_ready')) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($status.worker_pid)"
    if (!$process -or $process.CommandLine -notlike "*run_scene.py*$RunId*") {
        $status.state = 'interrupted'
    }
}
$progress = Join-Path $session 'episode_progress.json'
if (Test-Path -LiteralPath $progress) {
    $status | Add-Member -NotePropertyName episode -NotePropertyValue (Get-Content -Encoding utf8 -Raw -LiteralPath $progress | ConvertFrom-Json)
}
$status
