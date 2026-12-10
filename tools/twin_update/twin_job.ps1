[CmdletBinding()]
param(
    [ValidateSet('Start','Recover','Process','Reprocess','Status')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/twin_update'
. "$PSScriptRoot/read_status.ps1"

if ($Action -in ('Start','Recover')) {
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'An Isaac Sim or Nav2 session is already running.'
    }
    $source = $null
    if ($Action -eq 'Recover') {
        if (!$RunId) { throw 'Pass the source capture run ID to Recover.' }
        $source = Join-Path $runs $RunId
        if (!(Test-Path -LiteralPath "$source/STATUS.json" -PathType Leaf)) { throw 'Source run status is missing.' }
        $RunId = $null
    }
    if (!$RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $session = Join-Path $runs $RunId
    if (!$env:VRI_ROS_WORKSPACE -or !(Test-Path -LiteralPath "$env:VRI_ROS_WORKSPACE/pixi.toml" -PathType Leaf)) {
        throw 'Set VRI_ROS_WORKSPACE to the ROS workspace containing pixi.toml.'
    }
    if (!$env:VRI_ISAAC_SIM_BAT -or !(Test-Path -LiteralPath $env:VRI_ISAAC_SIM_BAT -PathType Leaf)) {
        throw 'Set VRI_ISAAC_SIM_BAT to your Isaac Sim launcher.'
    }
    $pixi = (Get-Command pixi.exe -ErrorAction Stop).Source
    $env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
    $arguments = if ($source) {
        "run python -u `"$PSScriptRoot/recover_holdout.py`" --source `"$source`" --session `"$session`""
    } else {
        "run python -u `"$PSScriptRoot/capture_survey.py`" --launch --session `"$session`""
    }
    New-Item -ItemType Directory -Path $session | Out-Null
    $options = @{
        FilePath = $pixi; ArgumentList = $arguments
        WorkingDirectory = $env:VRI_ROS_WORKSPACE; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$session/capture.out.log"; RedirectStandardError = "$session/capture.err.log"
    }
    $process = Start-Process @options
    [pscustomobject]@{ state = 'starting'; run_id = $RunId; session = $session; launcher_pid = $process.Id }
    return
}

if (!$RunId) {
    $RunId = (Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1).Name
}
if (!$RunId) { throw 'No digital twin update runs found.' }
$session = Join-Path $runs $RunId
if (!(Test-Path -LiteralPath $session -PathType Container)) { throw "No such twin run $RunId." }

if ($Action -in ('Process','Reprocess')) {
    $runner = (py -3 -c 'import sys; print(sys.executable)').Trim()
    if ($LASTEXITCODE -or !(Test-Path -LiteralPath $runner -PathType Leaf)) { throw 'Python 3 is unavailable.' }
    $reuse = ''
    if ($Action -eq 'Reprocess') {
        $reuse = " --reuse `"$session`""
        $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
        $session = Join-Path $runs $RunId
        New-Item -ItemType Directory -Path $session | Out-Null
    }
    if (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like "*process_job.py*$RunId*" }) {
        throw 'A processing job already exists for this capture.'
    }
    $options = @{
        FilePath = $runner
        ArgumentList = "-u `"$PSScriptRoot/process_job.py`" --session `"$session`"$reuse"
        WorkingDirectory = $root; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$session/process.out.log"; RedirectStandardError = "$session/process.err.log"
    }
    $process = Start-Process @options
    [pscustomobject]@{ state = 'starting'; run_id = $RunId; session = $session; launcher_pid = $process.Id }
    return
}

$state = @{ run_id = $RunId; session = $session }
foreach ($entry in @(@('capture','STATUS.json'), @('processing','PROCESS_STATUS.json'), @('report','report.json'))) {
    $file = Join-Path $session $entry[1]
    if (Test-Path -LiteralPath $file -PathType Leaf) { $state[$entry[0]] = Read-TwinStatus $file }
}
$state | ConvertTo-Json -Depth 8
