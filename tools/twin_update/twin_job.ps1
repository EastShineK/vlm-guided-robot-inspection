[CmdletBinding()]
param(
    [ValidateSet('Start','DriveSurvey','DriveQualitySurvey','Recover','Process','Reprocess','ProcessDriveSurvey','ResumeDriveQuality','CaptureQualityFollowup','ProcessQualityFollowup','ProcessBoundaryQuality','CaptureMultiviewSurvey','ResumeMultiviewSurvey','ProcessMultiviewStudy','Status')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [string]$MultiviewConfig
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/twin_update'
. "$PSScriptRoot/read_status.ps1"

if ($Action -in ('Start','DriveSurvey','DriveQualitySurvey','Recover')) {
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'An Isaac Sim or Nav2 session is already running.'
    }
    $source = $null
    if ($Action -eq 'Recover') {
        if (!$RunId) { throw 'Pass the source capture run ID to Recover.' }
        $source = Join-Path $runs $RunId
        if (!(Test-Path -LiteralPath "$source/STATUS.json")) { throw 'Source run status is missing.' }
        $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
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
    New-Item -ItemType Directory -Path $session | Out-Null
    $env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
    $arguments = if ($source) {
        'run python -u "' + "$PSScriptRoot/recover_holdout.py" + '" --source "' + $source + '" --session "' + $session + '"'
    } else {
        $captureScript = if ($Action -in ('DriveSurvey','DriveQualitySurvey')) { 'capture_driven_survey.py' } else { 'capture_survey.py' }
        $qualityArgs = if ($Action -eq 'DriveQualitySurvey') { ' --quality' } else { '' }
        'run python -u "' + "$PSScriptRoot/$captureScript" + '" --launch --session "' + $session + '"' + $qualityArgs
    }
    $options = @{
        FilePath = $pixi
        ArgumentList = $arguments
        WorkingDirectory = $env:VRI_ROS_WORKSPACE; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$session/capture.out.log"; RedirectStandardError = "$session/capture.err.log"
    }
    $process = Start-Process @options
    [IO.File]::WriteAllText("$session/LAUNCH.json", (@{ worker_pid = $process.Id; action = $Action } | ConvertTo-Json))
    [pscustomobject]@{ state = 'starting'; run_id = $RunId; session = $session; launcher_pid = $process.Id }
    return
}
if ($Action -in ('CaptureMultiviewSurvey','ResumeMultiviewSurvey')) {
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'An Isaac Sim or Nav2 session is already running.'
    }
    $resume = $Action -eq 'ResumeMultiviewSurvey'
    if ($resume -and !$RunId) { throw 'Pass the incomplete multiview run ID to resume.' }
    if (!$RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $session = Join-Path $runs $RunId
    $runner = (py -3 -c 'import sys;print(sys.executable)').Trim()
    if ($LASTEXITCODE -or !(Test-Path -LiteralPath $runner)) { throw 'Python 3 runtime is unavailable.' }
    $arguments = '-u "' + "$PSScriptRoot/capture_multiview_survey.py" + '" --session "' + $session + '"'
    if ($MultiviewConfig) {
        $config = (Resolve-Path -LiteralPath $MultiviewConfig).Path
        $arguments += ' --config "' + $config + '"'
    }
    $log = 'capture'
    if ($resume) {
        $launch = Read-TwinStatus "$session/LAUNCH.json"
        $status = Read-TwinStatus "$session/STATUS.json"
        if ($launch.action -ne 'CaptureMultiviewSurvey' -or $status.state -ne 'failed' -or
            (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like "*capture_multiview_survey.py*$RunId*" })) {
            throw 'Expected a stopped multiview survey with missing viewpoints.'
        }
        $arguments += ' --resume'
        $log = 'recovery_' + (Get-Date -Format 'HHmmss_fff')
    } else {
        New-Item -ItemType Directory -Path $session | Out-Null
        [IO.File]::WriteAllText("$session/LAUNCH.json", (@{ action = $Action } | ConvertTo-Json))
    }
    $options = @{
        FilePath = $runner
        ArgumentList = $arguments
        WorkingDirectory = $root; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$session/$log.out.log"; RedirectStandardError = "$session/$log.err.log"
    }
    $process = Start-Process @options
    [pscustomobject]@{ state = 'starting'; run_id = $RunId; session = $session; launcher_pid = $process.Id }
    return
}
if (!$RunId) {
    $latest = Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending | Select-Object -First 1
    if (!$latest) { throw 'No digital twin update runs found.' }
    $RunId = $latest.Name
}
$session = Join-Path $runs $RunId
if (!(Test-Path -LiteralPath $session)) { throw "No such twin run $RunId." }
if ($Action -in ('Process','Reprocess','ProcessDriveSurvey','ResumeDriveQuality','CaptureQualityFollowup','ProcessQualityFollowup','ProcessBoundaryQuality','ProcessMultiviewStudy')) {
    $reuse = ''
    $logPrefix = 'process'
    $processingScript = switch ($Action) {
        { $_ -in ('ProcessDriveSurvey','ResumeDriveQuality') } { 'process_driven_survey.py' }
        'CaptureQualityFollowup' { $logPrefix = 'capture'; 'collect_quality_followup.py' }
        'ProcessQualityFollowup' { 'process_quality_followup.py' }
        'ProcessBoundaryQuality' { 'process_boundary_quality.py' }
        'ProcessMultiviewStudy' { 'process_multiview_study.py' }
        default { 'process_job.py' }
    }
    if ($Action -in ('CaptureQualityFollowup','ProcessQualityFollowup') -and
        (Read-TwinStatus "$session/LAUNCH.json").action -ne 'QualityFollowup') {
        throw 'Expected a quality follow-up run.'
    }
    if ($Action -eq 'CaptureQualityFollowup' -and (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue)) {
        throw 'An Isaac Sim or Nav2 session is already running.'
    }
    if ($Action -eq 'ResumeDriveQuality') { $reuse = ' --resume-reference' }
    if ($Action -eq 'ProcessMultiviewStudy') {
        if ((Read-TwinStatus "$session/LAUNCH.json").action -ne 'CaptureMultiviewSurvey' -or
            (Read-TwinStatus "$session/STATUS.json").state -ne 'passed') {
            throw 'Expected a verified multiview capture for comparison training.'
        }
        $capture = $RunId
        $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
        $session = Join-Path $runs $RunId
        New-Item -ItemType Directory -Path $session | Out-Null
        [IO.File]::WriteAllText("$session/LAUNCH.json", (@{ action = $Action; capture_run = $capture } | ConvertTo-Json))
    }
    if ($Action -eq 'Reprocess') {
        $reuse = ' --reuse "' + $session + '"'
        $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
        $session = Join-Path $runs $RunId
        New-Item -ItemType Directory -Path $session | Out-Null
    }
    if (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like "*$processingScript*$RunId*" }) {
        throw 'A processing job already exists for this capture.'
    }
    $runner = (py -3 -c 'import sys;print(sys.executable)').Trim()
    if ($LASTEXITCODE -or !(Test-Path -LiteralPath $runner)) { throw 'Python 3 runtime is unavailable.' }
    $options = @{
        FilePath = $runner
        ArgumentList = '-u "' + "$PSScriptRoot/$processingScript" + '" --session "' + $session + '"' + $reuse
        WorkingDirectory = $root; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$session/$logPrefix.out.log"; RedirectStandardError = "$session/$logPrefix.err.log"
    }
    $process = Start-Process @options
    [pscustomobject]@{ state = 'starting'; run_id = $RunId; session = $session; launcher_pid = $process.Id }
    return
}
$state = @{}
foreach ($filename in @('STATUS','episode_progress','PROCESS_STATUS','OBJECT_STATUS','report')) {
    $path = Join-Path $session "$filename.json"
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        $state[$filename] = Read-TwinStatus $path
    }
}
if (!$state['episode_progress'] -and (Test-Path -LiteralPath "$session/holdout_visit/episode_progress.json")) {
    $state['episode_progress'] = Read-TwinStatus "$session/holdout_visit/episode_progress.json"
}
$supplemental = $null
$supplementalProgress = $null
$latestSupplement = Get-ChildItem -LiteralPath $session -Directory -Filter 'supplemental*' |
    Sort-Object Name -Descending | Select-Object -First 1
if ($latestSupplement) {
    $supplement = $latestSupplement.FullName
    if (Test-Path -LiteralPath "$supplement/STATUS.json") {
        $supplemental = Read-TwinStatus "$supplement/STATUS.json"
    }
    if (Test-Path -LiteralPath "$supplement/episode_progress.json") {
        $supplementalProgress = Read-TwinStatus "$supplement/episode_progress.json"
    }
}
if ($state['PROCESS_STATUS'].state -eq 'running') {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId=$($state['PROCESS_STATUS'].worker_pid)"
    if (!$process -or ($process.CommandLine -notlike "*process_job.py*$RunId*" -and
        $process.CommandLine -notlike "*process_driven_survey.py*$RunId*" -and
        $process.CommandLine -notlike "*process_quality_followup.py*$RunId*" -and
        $process.CommandLine -notlike "*process_boundary_quality.py*$RunId*" -and
        $process.CommandLine -notlike "*process_multiview_study.py*$RunId*")) { $state['PROCESS_STATUS'].state = 'interrupted' }
}
$captureDir = $session
if (!$state['STATUS'] -and (Test-Path -LiteralPath "$session/confirmation/STATUS.json")) {
    $captureDir = "$session/confirmation"
    $state['STATUS'] = Read-TwinStatus "$captureDir/STATUS.json"
}
$route = $state['STATUS'].route
if ($route -match '^routes/[a-z0-9_]+$') {
    $path = Join-Path $captureDir "$route/episode_progress.json"
    if (Test-Path -LiteralPath $path) { $state['episode_progress'] = Read-TwinStatus $path }
}
[pscustomobject]@{ session = $session; capture = $state['STATUS']; capture_progress = $state['episode_progress'];
                    supplemental = $supplemental; supplemental_progress = $supplementalProgress;
                    object_study = $state['OBJECT_STATUS']; processing = $state['PROCESS_STATUS'];
                    report = $state['report'] } | ConvertTo-Json -Depth 8
