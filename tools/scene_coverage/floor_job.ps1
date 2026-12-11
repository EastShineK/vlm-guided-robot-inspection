param(
    [Parameter(Mandatory)] [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')] [string]$RunId,
    [Parameter(Mandatory)] [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')] [string]$PriorRunId,
    [Parameter(Mandatory)] [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')] [string]$SweepRunId,
    [Parameter(Mandatory)] [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')] [string]$DensityRunId,
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')] [string]$ResumeFromRunId
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/scene_coverage'
$session = Join-Path $runs $RunId
$prior = Join-Path $runs $PriorRunId
$sweep = Join-Path $runs $SweepRunId
$density = Join-Path $runs $DensityRunId
if (Test-Path -LiteralPath $session) { throw 'Choose an unused run ID.' }
if (!$ResumeFromRunId -and (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue)) {
    throw 'An Isaac Sim or Nav2 session is already running.'
}
$workspace = if ($env:VRI_ROS_WORKSPACE) { $env:VRI_ROS_WORKSPACE } else {
    Join-Path (Split-Path -Parent $root) 'isrws/jazzy_ws'
}
$pixi = "$env:LOCALAPPDATA/pixi/bin/pixi.exe"
$resumeArgs = ''
$floorProtocol = Join-Path $root 'configs/scene_coverage/floor_color.json'
if ($ResumeFromRunId) {
    $previous = Join-Path $runs $ResumeFromRunId
    $floorProtocol = Join-Path $previous 'floor_color.json'
    $resumeArgs = ' --resume-from "' + $previous + '"'
}
foreach ($path in @($pixi, "$workspace/pixi.toml", $floorProtocol, "$prior/STATUS.json", "$sweep/STATUS.json", "$density/report.json")) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing $path" }
}
$null = New-Item -Path $session -ItemType Directory
Copy-Item -LiteralPath $floorProtocol -Destination "$session/floor_color.json"
$env:VRI_ROS_WORKSPACE = (Resolve-Path -LiteralPath $workspace).Path
$env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
$launch = @{
    FilePath = $pixi
    ArgumentList = ('run python -u "{0}" "{1}" "{2}" "{3}" "{4}"' -f "$PSScriptRoot/floor_job.py", $session, $prior, $sweep, $density) + $resumeArgs
    WorkingDirectory = $env:VRI_ROS_WORKSPACE
    WindowStyle = 'Hidden'
    PassThru = $true
    RedirectStandardOutput = "$session/floor_job.out.log"
    RedirectStandardError = "$session/floor_job.err.log"
}
$worker = Start-Process @launch
[pscustomobject]@{ run_id = $RunId; launcher_pid = $worker.Id; status_file = "$session/STATUS.json" }
