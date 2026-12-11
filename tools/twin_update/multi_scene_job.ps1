[CmdletBinding()]
param(
    [ValidateSet('Start','Resume','Train','Update','Status')][string]$Action = 'Status',
    [ValidateSet('Full','Smoke','AssetPreview','AssetSurvey')][string]$Mode = 'Full',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [switch]$WaitForCapture,
    [switch]$CompletedScenes,
    [switch]$ResumeTraining
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/twin_multi_scene'
function Read-StatusFile([string]$Path) {
    $sharing = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = [IO.File]::Open($Path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $sharing)
    $reader = [IO.StreamReader]::new($stream, [Text.Encoding]::UTF8)
    try { return $reader.ReadToEnd() | ConvertFrom-Json }
    finally { $reader.Dispose() }
}
if ($Action -in @('Start','Resume')) {
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'An Isaac Sim or ROS capture session is already running.'
    }
    if ($Action -eq 'Resume' -and !$RunId) { throw 'Resume requires a run ID.' }
    if (!$RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $folder = Join-Path $runs $RunId
    if (!$env:VRI_ISAAC_SIM_BAT -or !(Test-Path -LiteralPath $env:VRI_ISAAC_SIM_BAT -PathType Leaf)) {
        throw 'Set VRI_ISAAC_SIM_BAT to your Isaac Sim launcher.'
    }
    $launcher = (Resolve-Path -LiteralPath $env:VRI_ISAAC_SIM_BAT).Path
    $isaac = Split-Path -Parent $launcher
    $log = 'capture'
    if ($Action -eq 'Resume') {
        $previous = Read-StatusFile "$folder/LAUNCH.json"
        if (Get-Process -Id $previous.launcher_pid -ErrorAction SilentlyContinue) { throw 'Capture launcher is active.' }
        if (Test-Path -LiteralPath "$folder/STATUS.json" -PathType Leaf) {
            if ((Read-StatusFile "$folder/STATUS.json").state -eq 'passed') { throw 'Capture already completed.' }
        }
        $log = 'capture.resume.' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
        $Mode = $previous.mode
        $env:VRI_MULTI_SCENE_RESUME = '1'
    } elseif ($Mode -eq 'AssetPreview') {
        $settings = Read-StatusFile "$root/configs/twin_update/asset_scene_preview.json"
        $settings | Add-Member -NotePropertyName asset_preview -NotePropertyValue $true
        New-Item -ItemType Directory -Path $folder | Out-Null
        [IO.File]::WriteAllText("$folder/survey_config.json", ($settings | ConvertTo-Json -Depth 10))
    } elseif ($Mode -eq 'AssetSurvey') {
        $settings = Read-StatusFile "$root/configs/twin_update/asset_scene_survey.json"
        $settings | Add-Member -NotePropertyName asset_survey -NotePropertyValue $true
        New-Item -ItemType Directory -Path $folder | Out-Null
        [IO.File]::WriteAllText("$folder/survey_config.json", ($settings | ConvertTo-Json -Depth 10))
    } else {
        $settings = Read-StatusFile "$root/configs/twin_update/multi_scene_survey.json"
        foreach ($scene in $settings.scenes) {
            $scene.objects = @($scene.objects) + @($settings.shared_objects)
        }
        $settings.PSObject.Properties.Remove('shared_objects')
        if ($Mode -eq 'Smoke') {
            $settings.scenes = @($settings.scenes[0])
            $settings.scenes[0].objects = @($settings.scenes[0].objects[0])
            $settings.resolution = @(640,480)
            $settings.training_views_per_object = 8
            $settings.evaluation_views_per_object = 4
        }
        New-Item -ItemType Directory -Path $folder | Out-Null
        [IO.File]::WriteAllText("$folder/survey_config.json", ($settings | ConvertTo-Json -Depth 10))
    }
    $env:VRI_MULTI_SCENE_SESSION = $folder
    $command = '/d /c call "' + $launcher + '" --no-window --exec "' + "$PSScriptRoot/multi_scene_capture.py" + '"'
    $options = @{
        FilePath = 'cmd.exe'; ArgumentList = $command; WorkingDirectory = $isaac; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$folder/$log.out.log"; RedirectStandardError = "$folder/$log.err.log"
    }
    $process = Start-Process @options
    [IO.File]::WriteAllText("$folder/LAUNCH.json", (@{ launcher_pid = $process.Id; mode = $Mode; log = $log } | ConvertTo-Json))
    [pscustomobject]@{ run_id = $RunId; session = $folder; launcher_pid = $process.Id; mode = $Mode }
    return
}
if (!$RunId) {
    $RunId = (Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' | Sort-Object Name -Descending | Select-Object -First 1).Name
}
if (!$RunId) { throw 'No multi-scene survey run found.' }
$folder = Join-Path $runs $RunId
if (!(Test-Path -LiteralPath $folder -PathType Container)) { throw "Unknown run $RunId" }
$launch = Read-StatusFile "$folder/LAUNCH.json"
$alive = $null -ne (Get-Process -Id $launch.launcher_pid -ErrorAction SilentlyContinue)
$capture = @{ state = 'starting'; frames = 0; phase = 'waiting for Isaac Sim' }
if (Test-Path -LiteralPath "$folder/STATUS.json" -PathType Leaf) {
    $capture = Read-StatusFile "$folder/STATUS.json"
}
if ($alive -and $launch.log -like 'capture.resume.*' -and $capture.updated_at -and
    ([datetimeoffset]$capture.updated_at).UtcDateTime -lt (Get-Item -LiteralPath "$folder/LAUNCH.json").LastWriteTimeUtc) {
    $capture = @{ state = 'starting'; phase = 'starting Isaac Sim for capture recovery';
        frames = $capture.frames; planned_frames = $capture.planned_frames; previous_state = $capture.state }
}
if (!$alive -and $capture.state -in @('starting','running')) {
    $capture.state = 'failed'
    $capture.phase = 'capture launcher exited before completion, see capture logs'
}
$result = @{ run_id = $RunId; session = $folder; mode = $launch.mode; log = $launch.log; capture = $capture }
$trainingPath = Join-Path $folder 'TRAIN_STATUS.json'
$trainingLaunchPath = Join-Path $folder 'TRAIN_LAUNCH.json'
if ($Action -eq 'Train') {
    if ($launch.mode -eq 'AssetPreview') { throw 'An asset preview does not contain a training survey.' }
    if ($WaitForCapture -and $CompletedScenes) { throw 'Choose one capture selection.' }
    $hasSelectedScenes = $CompletedScenes -and $capture.state -eq 'review_required' -and $capture.completed_scenes.Count -gt 0
    if ($capture.state -ne 'passed' -and !$hasSelectedScenes -and (!$WaitForCapture -or $capture.state -notin @('starting','running'))) {
        throw 'Reference training requires a completed or active RGB-D capture.'
    }
    $trainingLog = 'baseline'
    if ((Test-Path -LiteralPath $trainingPath) -or (Test-Path -LiteralPath $trainingLaunchPath)) {
        $safeToRequeue = $false
        if (Test-Path -LiteralPath $trainingPath -PathType Leaf) {
            $previousTraining = Read-StatusFile $trainingPath
            $safeToRequeue = $previousTraining.phase -eq 'capture ended before reference training' -or
                ($previousTraining.state -eq 'passed' -and $capture.state -eq 'passed' -and
                 $previousTraining.completed_scenes.Count -lt $previousTraining.survey_scenes)
            if ($ResumeTraining -and (Test-Path -LiteralPath $trainingLaunchPath -PathType Leaf)) {
                $priorLauncher = Read-StatusFile $trainingLaunchPath
                if (Get-Process -Id $priorLauncher.worker_pid -ErrorAction SilentlyContinue) {
                    throw 'The local training worker is still active.'
                }
                $safeToRequeue = $previousTraining.state -ne 'passed' -or $safeToRequeue
            }
        }
        if (!$safeToRequeue) { throw 'A reference training run is already recorded. Check Status.' }
        $trainingLog = 'baseline.retry.' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
    }
    $python = (py -3 -c 'import sys; print(sys.executable)').Trim()
    if ($LASTEXITCODE) { throw 'Cannot find Python 3.' }
    $arguments = '-u "' + "$PSScriptRoot/multi_scene_training.py" + '" --session "' + $folder + '"'
    if ($WaitForCapture) { $arguments += ' --wait-for-capture' }
    if ($CompletedScenes) { $arguments += ' --completed-scenes' }
    $options = @{
        FilePath = $python
        ArgumentList = $arguments
        WorkingDirectory = $root; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$folder/$trainingLog.out.log"; RedirectStandardError = "$folder/$trainingLog.err.log"
    }
    $process = Start-Process @options
    [IO.File]::WriteAllText($trainingLaunchPath, (@{ worker_pid = $process.Id } | ConvertTo-Json))
    [pscustomobject]@{ run_id = $RunId; session = $folder; training_worker_pid = $process.Id }
    return
}
if (Test-Path -LiteralPath $trainingLaunchPath -PathType Leaf) {
    $trainingLaunch = Read-StatusFile $trainingLaunchPath
    $training = @{ state = 'starting'; phase = 'starting baseline transfer worker' }
    if (Test-Path -LiteralPath $trainingPath -PathType Leaf) {
        $training = Read-StatusFile $trainingPath
    }
    if ($training.state -in @('starting','running') -and !(Get-Process -Id $trainingLaunch.worker_pid -ErrorAction SilentlyContinue)) {
        $training.state = 'failed'
        $training.phase = 'local baseline worker exited, check the training logs and server status'
    }
    $result.training = $training
}
$updateFolder = Join-Path $folder 'updates'
$updateLaunch = Join-Path $updateFolder 'LAUNCH.json'
$updateStatus = Join-Path $updateFolder 'TRAIN_STATUS.json'
if ($Action -eq 'Update') {
    if ($launch.mode -ne 'AssetSurvey' -or $capture.state -ne 'passed' -or $training.state -ne 'passed' -or
        $training.completed_scenes.Count -ne $training.survey_scenes) {
        throw 'Updates require a completed official asset survey and all reference models.'
    }
    if (Test-Path -LiteralPath $updateFolder) { throw 'A survey update execution is already recorded. Check Status.' }
    $python = (py -3 -c 'import sys; print(sys.executable)').Trim()
    if ($LASTEXITCODE) { throw 'Cannot find Python 3.' }
    New-Item -ItemType Directory -Path $updateFolder | Out-Null
    $options = @{
        FilePath = $python
        ArgumentList = '-u "' + "$PSScriptRoot/multi_scene_updates.py" + '" --session "' + $folder + '"'
        WorkingDirectory = $root; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$updateFolder/update.out.log"; RedirectStandardError = "$updateFolder/update.err.log"
    }
    $process = Start-Process @options
    [IO.File]::WriteAllText($updateLaunch, (@{ worker_pid = $process.Id } | ConvertTo-Json))
    [pscustomobject]@{ run_id = $RunId; session = $updateFolder; update_worker_pid = $process.Id }
    return
}
if (Test-Path -LiteralPath $updateLaunch -PathType Leaf) {
    $updateWorker = Read-StatusFile $updateLaunch
    $update = @{ state = 'starting'; phase = 'starting the asset survey update worker' }
    if (Test-Path -LiteralPath $updateStatus -PathType Leaf) { $update = Read-StatusFile $updateStatus }
    if ($update.state -in @('starting','running') -and !(Get-Process -Id $updateWorker.worker_pid -ErrorAction SilentlyContinue)) {
        $update.state = 'failed'
        $update.phase = 'local update worker exited, check the update logs and server status'
    }
    $result.update = $update
}
$result | ConvertTo-Json -Depth 8
