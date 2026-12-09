[CmdletBinding()]
param(
    [ValidateSet('Start','Status')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [string]$Catalog,
    [string]$SettingsFile = (Join-Path $PSScriptRoot '.env.evaluation.psd1')
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/inspection_evaluation'
if ($Action -eq 'Start') {
    if (Get-Process kit,component_container_isolated -ErrorAction SilentlyContinue) {
        throw 'A warehouse session is already running'
    }
    $settings = Import-PowerShellDataFile -LiteralPath $SettingsFile
    if ($settings.Server -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?\z') {
        throw 'Set Server to an OpenSSH host alias or user@host.'
    }
    foreach ($field in @('ProjectRoot', 'BaseManifest', 'SemanticMemory', 'SurveyCapture')) {
        $value = ([string]$settings[$field]).TrimEnd('/')
        if ($value -notmatch '^/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*\z' -or
            ($value -split '/') -contains '.' -or ($value -split '/') -contains '..') {
            throw "Set $field to an absolute server path without spaces or dot segments."
        }
        $settings[$field] = $value
    }
    if (!$Catalog) {
        $Catalog = Get-ChildItem -LiteralPath $runs -Directory -Filter 'catalog_*' |
            Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName 'oracle_catalog.json' } |
            Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    }
    if (!$Catalog) { throw 'No USD catalog found. Run probe_scene.py in the project Pixi environment first.' }
    $Catalog = (Resolve-Path -LiteralPath $Catalog).Path
    if (!$RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $session = Join-Path $runs $RunId
    New-Item -ItemType Directory -Path $session | Out-Null
    $parent = Split-Path $root -Parent
    if (!$env:VRI_ROS_WORKSPACE) { $env:VRI_ROS_WORKSPACE = Join-Path $parent 'isrws/jazzy_ws' }
    if (!$env:VRI_ISAAC_SIM_BAT) { $env:VRI_ISAAC_SIM_BAT = Join-Path $parent 'IsaacSim/isaac-sim.bat' }
    $env:PYTHONPATH = "$root/ros2_ws/src/rgbd_capture;$root/ros2_ws/src/inspection_navigation"
    $serverArgs = "--server $($settings.Server) --project-root $($settings.ProjectRoot) " +
        "--base-manifest $($settings.BaseManifest) --semantic-memory $($settings.SemanticMemory) " +
        "--survey-capture $($settings.SurveyCapture)"
    $options = @{
        FilePath = "$env:LOCALAPPDATA/pixi/bin/pixi.exe"
        ArgumentList = 'run python -u "' + "$PSScriptRoot/run_benchmark.py" + '" "' + $session + '" --catalog "' + $Catalog + '" ' + $serverArgs
        WorkingDirectory = $env:VRI_ROS_WORKSPACE; WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = "$session/job.out.log"; RedirectStandardError = "$session/job.err.log"
    }
    $process = Start-Process @options
    [pscustomobject]@{ state = 'starting'; session = $session; launcher_pid = $process.Id }
    return
}
if (!$RunId) {
    $latest = Get-ChildItem -LiteralPath $runs -Directory -Filter 'run_*' |
        Sort-Object Name -Descending | Select-Object -First 1
    if (!$latest) { throw 'No evaluation runs found' }
    $RunId = $latest.Name
}
$session = Join-Path $runs $RunId
$file = Join-Path $session 'STATUS.json'
if (!(Test-Path -LiteralPath $file)) {
    if (!(Test-Path -LiteralPath $session)) { throw "No such evaluation run: $RunId" }
    $process = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*run_benchmark.py*$RunId*" -and $_.Name -in ('pixi.exe','python.exe') }
    $state = if ($process) { 'starting' } else { 'failed' }
    [pscustomobject]@{ state = $state; session = $session; detail = "See $session/job.err.log" }
    return
}
$status = Get-Content -Encoding UTF8 -Raw -LiteralPath $file | ConvertFrom-Json
if ($status.state -eq 'running') {
    $worker = Get-CimInstance Win32_Process -Filter "ProcessId=$($status.worker_pid)"
    if (!$worker -or $worker.CommandLine -notlike "*run_benchmark.py*$RunId*") { $status.state = 'interrupted' }
}
if ($status.current.attempt) {
    foreach ($item in @('STATUS','episode_progress')) {
        $path = Join-Path $status.current.attempt "$item.json"
        if (Test-Path -LiteralPath $path) {
            $status | Add-Member -NotePropertyName "trial_$item" -NotePropertyValue (Get-Content -Encoding UTF8 -Raw -LiteralPath $path | ConvertFrom-Json)
        }
    }
}
$status | ConvertTo-Json -Depth 7
