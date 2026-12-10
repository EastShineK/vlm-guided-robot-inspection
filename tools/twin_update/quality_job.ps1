[CmdletBinding()]
param(
    [ValidateSet('Start','Train','Status')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/twin_quality'
. "$PSScriptRoot/read_status.ps1"
if ($Action -eq 'Start') {
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'A warehouse session is already running.'
    }
    if (!$RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    if (!$env:VRI_ISAAC_SIM_BAT -or !(Test-Path -LiteralPath $env:VRI_ISAAC_SIM_BAT -PathType Leaf)) {
        throw 'Set VRI_ISAAC_SIM_BAT to your Isaac Sim launcher.'
    }
    if (!$env:VRI_TWIN_LOCAL_SURVEY -or !(Test-Path -LiteralPath "$env:VRI_TWIN_LOCAL_SURVEY/frames.jsonl" -PathType Leaf)) {
        throw 'Set VRI_TWIN_LOCAL_SURVEY to the local RGB-D survey containing frames.jsonl.'
    }
    $folder = Join-Path $runs $RunId
    New-Item -ItemType Directory -Path $folder | Out-Null
    $launcher = (Resolve-Path -LiteralPath $env:VRI_ISAAC_SIM_BAT).Path
    $env:VRI_QUALITY_SESSION = $folder
    $env:VRI_TWIN_LOCAL_SURVEY = (Resolve-Path -LiteralPath $env:VRI_TWIN_LOCAL_SURVEY).Path
    $command = '/d /c call "' + $launcher + '" --/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge --exec "' +
        "$PSScriptRoot/quality_capture.py" + '"'
    $options = @{
        FilePath = 'cmd.exe'; ArgumentList = $command; WorkingDirectory = (Split-Path -Parent $launcher); WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$folder/capture.out.log"; RedirectStandardError = "$folder/capture.err.log"
    }
    $process = Start-Process @options
    [pscustomobject]@{ run_id = $RunId; session = $folder; launcher_pid = $process.Id }
    return
}
if (!$RunId) {
    $RunId = (Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1).Name
}
if (!$RunId) { throw 'No high-detail survey run found.' }
$folder = Join-Path $runs $RunId
if (!(Test-Path -LiteralPath $folder -PathType Container)) { throw "Unknown run $RunId" }
if ($Action -eq 'Train') {
    $python = (py -3 -c 'import sys;print(sys.executable)').Trim()
    if ($LASTEXITCODE -or !(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Python 3 is unavailable.' }
    if (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like "*quality_transfer.py*$RunId*" }) {
        throw 'A training job already exists for this capture.'
    }
    $options = @{
        FilePath = $python; ArgumentList = '-u "' + "$PSScriptRoot/quality_transfer.py" + '" --session "' + $folder + '"'
        WorkingDirectory = $root; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$folder/train.out.log"; RedirectStandardError = "$folder/train.err.log"
    }
    $process = Start-Process @options
    [pscustomobject]@{ run_id = $RunId; session = $folder; launcher_pid = $process.Id }
    return
}
$status = @{ run_id = $RunId; session = $folder }
foreach ($entry in @(@('capture','STATUS.json'), @('training','TRAIN_STATUS.json'))) {
    $file = Join-Path $folder $entry[1]
    if (Test-Path -LiteralPath $file -PathType Leaf) {
        $status[$entry[0]] = Read-TwinStatus $file
    }
}
$status | ConvertTo-Json -Depth 8
