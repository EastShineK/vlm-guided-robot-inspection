param(
    [ValidateSet('Start', 'Status')]
    [string]$Action = 'Status',
    [string]$Session,
    [int]$Width,
    [int]$Height,
    [switch]$SurveyOnly
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/rgbd_capture'
if ($Action -eq 'Start') {
    if (($Width -or $Height) -and ($Width -lt 1 -or $Height -lt 1)) {
        throw 'Specify both -Width and -Height as positive dimensions.'
    }
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'Close the running Isaac Sim or Nav2 session before starting the survey.'
    }
    $pixi = "$env:LOCALAPPDATA/pixi/bin/pixi.exe"
    $installRoot = Split-Path -Parent $root
    $workspace = if ($env:VRI_ROS_WORKSPACE) {
        $env:VRI_ROS_WORKSPACE
    } else {
        Join-Path $installRoot 'isrws/jazzy_ws'
    }
    $isaac = if ($env:VRI_ISAAC_SIM_BAT) {
        $env:VRI_ISAAC_SIM_BAT
    } else {
        Join-Path $installRoot 'IsaacSim/isaac-sim.bat'
    }
    foreach ($file in @($pixi, "$workspace/pixi.toml", $isaac)) {
        if (!(Test-Path -LiteralPath $file)) { throw "Missing dependency $file" }
    }
    $env:VRI_ROS_WORKSPACE = (Resolve-Path -LiteralPath $workspace).Path
    $env:VRI_ISAAC_SIM_BAT = (Resolve-Path -LiteralPath $isaac).Path
    $name = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
    $Session = Join-Path $runs $name
    $null = New-Item -ItemType Directory -Path $Session
    $env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
    $workerArguments = if ($Width) { " --camera-size $Width $Height" } else { '' }
    if ($SurveyOnly) { $workerArguments += ' --survey-only' }
    $invocation = @{
        FilePath = $pixi
        ArgumentList = 'run python -u "' + "$PSScriptRoot/rgbd_capture_job.py" + '" "' + $Session + '"' + $workerArguments
        WorkingDirectory = $env:VRI_ROS_WORKSPACE
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = "$Session/job.out.log"
        RedirectStandardError = "$Session/job.err.log"
    }
    $process = Start-Process @invocation
    [pscustomobject]@{ session = $Session; launcher_pid = $process.Id; status_file = "$Session/STATUS.json" }
    return
}

if (!$Session) {
    $latest = Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if (!$latest) { throw 'No RGB-D capture sessions found. Use -Session for a saved run.' }
    $Session = $latest.FullName
}
$Session = (Resolve-Path -LiteralPath $Session).Path
$file = Join-Path $Session 'STATUS.json'
if (!(Test-Path -LiteralPath $file)) {
    [pscustomobject]@{ state = 'starting'; detail = "Check $Session/job.err.log if startup does not progress." }
    return
}
$status = Get-Content -Raw -LiteralPath $file | ConvertFrom-Json
if ($status.state -in 'running', 'transferring') {
    $scriptName = if ($status.state -eq 'running') { 'rgbd_capture_job.py' } else { 'transfer_rgbd_dataset.py' }
    $logName = if ($status.state -eq 'running') { 'job.err.log' } else { 'transfer.err.log' }
    $worker = Get-CimInstance Win32_Process -Filter "ProcessId=$($status.worker_pid)"
    if (!$worker -or $worker.CommandLine -notlike "*$scriptName*$(Split-Path -Leaf $Session)*") {
        $status.state = 'interrupted'
        $status.detail = "Worker exited before writing final status. See $Session/$logName."
    }
}
$datasets = Join-Path $Session 'datasets.json'
if (Test-Path -LiteralPath $datasets) {
    $paths = Get-Content -Raw -LiteralPath $datasets | ConvertFrom-Json
    foreach ($name in @('smoke', 'survey')) {
        $index = Join-Path $paths.$name 'frames.jsonl'
        $count = if (Test-Path -LiteralPath $index) { @(Get-Content -LiteralPath $index).Count } else { 0 }
        $status | Add-Member -NotePropertyName "${name}_frames" -NotePropertyValue $count
    }
}
$status
