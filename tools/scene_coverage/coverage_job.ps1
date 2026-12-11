param(
    [ValidateSet('Start', 'Status')]
    [string]$Action = 'Status',
    [string]$RunId,
    [string]$BaselineRunId,
    [string]$ResumeRunId
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/scene_coverage'
$baselineRuns = Join-Path $root 'local_runs/rgbd_capture'
$captureTool = Join-Path $root 'tools/rgbd_capture/rgbd_capture_job.ps1'

if ($Action -eq 'Start') {
    if (!$env:VRI_TWIN_SERVER -or !$env:VRI_TWIN_PROJECT_ROOT) {
        throw 'Set VRI_TWIN_SERVER and VRI_TWIN_PROJECT_ROOT before starting the capture.'
    }
    $pixi = "$env:LOCALAPPDATA/pixi/bin/pixi.exe"
    $workspace = if ($env:VRI_ROS_WORKSPACE) { $env:VRI_ROS_WORKSPACE } else {
        Join-Path (Split-Path -Parent $root) 'isrws/jazzy_ws'
    }
    foreach ($file in @($pixi, "$workspace/pixi.toml")) {
        if (!(Test-Path -LiteralPath $file)) { throw "Missing dependency $file" }
    }
    if (Test-Path -LiteralPath $runs) {
        $running = Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' | ForEach-Object {
            $candidateRun = $_.Name
            $statusFile = Join-Path $_.FullName 'STATUS.json'
            if (Test-Path -LiteralPath $statusFile) {
                $job = Get-Content -Raw -LiteralPath $statusFile | ConvertFrom-Json
                if ($job.state -eq 'running') {
                    Get-CimInstance Win32_Process -Filter "ProcessId=$($job.worker_pid)" |
                        Where-Object CommandLine -Like "*scene_coverage*job.py*$candidateRun*"
                }
            }
        }
        if ($running) { throw 'A scene-coverage worker is already running.' }
    }
    $resumeOption = ''
    if ($ResumeRunId) {
        if ($ResumeRunId -notmatch '^run_\d{8}_\d{6}_\d{3}$') { throw 'Invalid resume run ID.' }
        $previous = Join-Path $runs $ResumeRunId
        $status = Get-Content -Raw -LiteralPath (Join-Path $previous 'STATUS.json') | ConvertFrom-Json
        $sourceId = Split-Path -Leaf $status.baseline_session
        if ($BaselineRunId -and $BaselineRunId -ne $sourceId) { throw 'The resume run uses a different baseline.' }
        if ($status.state -ne 'review_required' -or !$status.capture) { throw 'Expected an incomplete capture run.' }
        $BaselineRunId = $sourceId
        $resumeOption = ' --resume-from "' + $previous + '"'
    }
    if (!$BaselineRunId) {
        $settings = Get-Content -Raw -LiteralPath "$root/configs/scene_coverage/warehouse.json" | ConvertFrom-Json
        $started = & $captureTool -Action Start -Width $settings.camera.width -Height $settings.camera.height -SurveyOnly
        $BaselineRunId = Split-Path -Leaf $started.session
    }
    if ($BaselineRunId -notmatch '^run_\d{8}_\d{6}_\d{3}$') { throw 'Invalid baseline run ID.' }
    $baseline = Join-Path $baselineRuns $BaselineRunId
    if (!(Test-Path -LiteralPath $baseline -PathType Container)) { throw "Missing baseline $baseline" }
    $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
    $session = Join-Path $runs $RunId
    $null = New-Item -ItemType Directory -Path $session
    $env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
    $env:VRI_ROS_WORKSPACE = (Resolve-Path -LiteralPath $workspace).Path
    $invocation = @{
        FilePath = $pixi
        ArgumentList = ('run python -u "{0}" "{1}" "{2}"' -f "$PSScriptRoot/job.py", $session, $baseline) + $resumeOption
        WorkingDirectory = $env:VRI_ROS_WORKSPACE
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = "$session/job.out.log"
        RedirectStandardError = "$session/job.err.log"
    }
    $process = Start-Process @invocation
    [pscustomobject]@{ run_id = $RunId; baseline_run_id = $BaselineRunId; launcher_pid = $process.Id; status_file = "$session/STATUS.json" }
    return
}

if (!$RunId) {
    $latest = Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if (!$latest) { throw 'No scene-coverage runs found.' }
    $RunId = $latest.Name
}
if ($RunId -notmatch '^run_\d{8}_\d{6}_\d{3}$') { throw 'Invalid coverage run ID.' }
$session = Join-Path $runs $RunId
if (!(Test-Path -LiteralPath $session -PathType Container)) { throw "Unknown coverage run $RunId." }
$file = Join-Path $session 'STATUS.json'
if (!(Test-Path -LiteralPath $file)) {
    $errorLog = Get-ChildItem -LiteralPath $session -Filter '*job.err.log' |
        Where-Object Length -GT 0 | Select-Object -First 1
    $state = if ($errorLog) { 'failed' } else { 'starting' }
    [pscustomobject]@{ state = $state; detail = if ($errorLog) { $errorLog.FullName } else { $session } }
    return
}
$status = Get-Content -Raw -LiteralPath $file | ConvertFrom-Json
if ($status.state -eq 'running') {
    $worker = Get-CimInstance Win32_Process -Filter "ProcessId=$($status.worker_pid)"
    if (!$worker -or $worker.CommandLine -notlike "*scene_coverage*job.py*$RunId*") {
        $status.state = 'interrupted'
        $status | Add-Member -NotePropertyName detail -NotePropertyValue "Check $session/job.err.log and the remote training log." -Force
    }
}
if ($status.baseline_session) {
    $detail = & $captureTool -Action Status -Session $status.baseline_session
    $status | Add-Member -NotePropertyName baseline_state -NotePropertyValue $detail.state
    $status | Add-Member -NotePropertyName baseline_frames -NotePropertyValue $detail.survey_frames
}
$episodeDir = if ($status.episode_dir) { $status.episode_dir } else { 'capture' }
$episode = Join-Path $session "$episodeDir/episode_progress.json"
$captureStatus = Join-Path $session "$episodeDir/STATUS.json"
if (Test-Path -LiteralPath $captureStatus) {
    $capture = Get-Content -Raw -LiteralPath $captureStatus | ConvertFrom-Json
    $status | Add-Member -NotePropertyName capture_phase -NotePropertyValue $capture.phase
}
if (Test-Path -LiteralPath $episode) {
    $status | Add-Member -NotePropertyName capture_progress -NotePropertyValue (Get-Content -Raw -LiteralPath $episode | ConvertFrom-Json)
}
$status
