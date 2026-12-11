param(
    [Parameter(Mandatory)] [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')] [string]$RunId,
    [Parameter(Mandatory)] [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')] [string]$SourceRunId,
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')] [string]$CaptureRunId
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/scene_coverage'
$session = Join-Path $runs $RunId
$source = Join-Path $runs $SourceRunId
if (Test-Path -LiteralPath $session) { throw 'Choose an unused run ID.' }
if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
    throw 'An Isaac Sim or Nav2 session is already running.'
}
$workspace = if ($env:VRI_ROS_WORKSPACE) { $env:VRI_ROS_WORKSPACE } else {
    Join-Path (Split-Path -Parent $root) 'isrws/jazzy_ws'
}
$pixi = "$env:LOCALAPPDATA/pixi/bin/pixi.exe"
$recoveryArgs = ''
$dependencies = @($pixi, "$workspace/pixi.toml", "$source/STATUS.json")
if ($CaptureRunId) {
    $diagnosticRun = Join-Path $runs $CaptureRunId
    $dependencies += "$diagnosticRun/diagnostics/residual_map.json"
    $recoveryArgs = ' --capture-from "' + $diagnosticRun + '"'
}
foreach ($path in $dependencies) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing $path" }
}
$null = New-Item -Path $session -ItemType Directory
$env:VRI_ROS_WORKSPACE = (Resolve-Path -LiteralPath $workspace).Path
$env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
$launch = @{
    FilePath = $pixi
    ArgumentList = ('run python -u "{0}" "{1}" "{2}"' -f "$PSScriptRoot/quality_job.py", $session, $source) + $recoveryArgs
    WorkingDirectory = $env:VRI_ROS_WORKSPACE
    WindowStyle = 'Hidden'
    PassThru = $true
    RedirectStandardOutput = "$session/job.out.log"
    RedirectStandardError = "$session/job.err.log"
}
$worker = Start-Process @launch
[pscustomobject]@{ run_id = $RunId; launcher_pid = $worker.Id; status_file = "$session/STATUS.json" }
