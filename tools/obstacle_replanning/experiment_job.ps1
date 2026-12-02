param(
    [ValidateSet('Start', 'Status', 'Analyze', 'Worker', 'AnalysisWorker')]
    [string]$Action = 'Status',
    [string]$Session
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$runs = Join-Path $root 'local_runs/obstacle_replanning'
$installRoot = Split-Path -Parent $root
$workspace = if ($env:VRI_ROS_WORKSPACE) {
    $env:VRI_ROS_WORKSPACE
} else {
    Join-Path $installRoot 'isrws/jazzy_ws'
}
$pixi = "$env:LOCALAPPDATA/pixi/bin/pixi.exe"
$isaac = if ($env:VRI_ISAAC_SIM_BAT) {
    $env:VRI_ISAAC_SIM_BAT
} else {
    Join-Path $installRoot 'IsaacSim/isaac-sim.bat'
}
$utf8 = [Text.UTF8Encoding]::new($false)

function Read-RunStatus {
    param([string]$Folder)
    $file = Join-Path $Folder 'STATUS.json'
    $summary = Join-Path $Folder 'trials/summary.json'
    $state = if (Test-Path -LiteralPath $file) { Get-Content -Raw -LiteralPath $file | ConvertFrom-Json }
    $completed = @(Get-ChildItem (Join-Path $Folder 'trials/*/trial.json') -ErrorAction SilentlyContinue |
        Where-Object {
            try {
                $trial = Get-Content -Raw -LiteralPath $_.FullName | ConvertFrom-Json
                $trial.action -and $trial.physics_video
            } catch {
                $false
            }
        }).Count
    if (!$state) {
        $result = if (Test-Path -LiteralPath $summary) { Get-Content -Raw -LiteralPath $summary | ConvertFrom-Json }
        $status = if (!$result) { 'incomplete' } elseif ($result.passed) { 'passed' } else { 'needs_review' }
        $state = [pscustomobject]@{ state = $status; phase = 'existing run'; detail = '' }
    }
    if ($state.state -eq 'running') {
        $process = Get-Process -Id $state.worker_pid -ErrorAction SilentlyContinue
        if (!$process -or $process.StartTime.ToUniversalTime().Ticks.ToString() -ne $state.worker_started_ticks) {
            $state.state = 'interrupted'
            $state.detail = 'Worker exited before recording an outcome. See job.err.log.'
        }
    }
    $state | Add-Member -NotePropertyMembers @{
        session = $Folder
        recorded_trials = "$completed/9"
        summary = if (Test-Path -LiteralPath $summary) { $summary } else { $null }
    } -PassThru
}

function Write-RunStatus {
    param([string]$State, [string]$Phase, [string]$Detail = '')
    $path = Join-Path $Session 'STATUS.json'
    $tmp = "$path.tmp"
    $payload = [ordered]@{
        state = $State
        phase = $Phase
        detail = $Detail
        worker_pid = $PID
        worker_started_ticks = (Get-Process -Id $PID).StartTime.ToUniversalTime().Ticks.ToString()
        updated_at = (Get-Date).ToString('o')
    } | ConvertTo-Json
    [IO.File]::WriteAllText($tmp, $payload, $utf8)
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        try {
            if ([IO.File]::Exists($path)) {
                [IO.File]::Replace($tmp, $path, "$path.previous")
            } else {
                [IO.File]::Move($tmp, $path)
            }
            return
        } catch [IO.IOException], [UnauthorizedAccessException] {
            if ($attempt -eq 19) { throw }
            Start-Sleep -Milliseconds 100
        }
    }
}

function Start-PixiCommand {
    param([string]$Name, [string[]]$Arguments)
    $invocation = @{
        FilePath = $pixi
        ArgumentList = ($Arguments | ForEach-Object { '"' + $_ + '"' }) -join ' '
        WorkingDirectory = $workspace
        WindowStyle = 'Hidden'
        RedirectStandardOutput = "$Session/$Name.out.log"
        RedirectStandardError = "$Session/$Name.err.log"
        PassThru = $true
    }
    $process = Start-Process @invocation
    # Windows PowerShell can lose the exit status when it reopens an exited PID.
    $null = $process.Handle
    return $process
}

function Receive-ExitCode {
    param($Process, [int]$TimeoutSeconds, [string]$Name)
    if (!$Process.WaitForExit($TimeoutSeconds * 1000)) {
        throw "$Name timed out. See $Session/$Name.err.log."
    }
    $code = $Process.ExitCode
    if ($null -eq $code) {
        throw "$Name exited without a readable exit code. See $Session/$Name.err.log."
    }
    return $code
}

function Stop-JobProcessTree {
    param($Process)
    if ($Process -and !$Process.HasExited) {
        & "$env:SystemRoot/System32/taskkill.exe" /T /F /PID $Process.Id | Out-Null
        $null = $Process.WaitForExit(5000)
    }
}

if ($Action -eq 'Status') {
    if (!$Session) {
        $latest = Get-ChildItem -LiteralPath $runs -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -First 1
        if (!$latest) { throw 'No obstacle-replanning run found. Use -Session to inspect an existing run.' }
        $Session = $latest.FullName
    }
    Read-RunStatus (Resolve-Path -LiteralPath $Session).Path
    return
}

if ($Action -in 'Start', 'Analyze') {
    if ($Action -eq 'Start' -and (Get-Process kit, component_container_isolated -ErrorAction SilentlyContinue)) {
        throw 'An Isaac Sim or Nav2 process is already running. Close it before starting a new suite.'
    }
    foreach ($file in @($pixi, "$workspace/pixi.toml")) {
        if (!(Test-Path -LiteralPath $file)) { throw "Missing dependency $file" }
    }
    $null = Get-Command ffprobe, ffmpeg
    if ($Action -eq 'Start') {
        if (!(Test-Path -LiteralPath $isaac)) { throw "Missing dependency $isaac" }
        $null = New-Item -ItemType Directory -Path $runs -Force
        $name = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
        $Session = Join-Path $runs $name
        $null = New-Item -ItemType Directory -Path $Session
        $workerAction = 'Worker'
        $log = 'job'
    } else {
        if (!$Session) { throw 'Analyze requires -Session pointing to a completed collection.' }
        $Session = (Resolve-Path -LiteralPath $Session).Path
        if ((Split-Path -Parent $Session) -ne (Resolve-Path -LiteralPath $runs).Path) {
            throw 'The session must be directly under local_runs/obstacle_replanning.'
        }
        $previous = Read-RunStatus $Session
        if ($previous.state -eq 'running' -or $previous.recorded_trials -ne '9/9') {
            throw 'Analyze requires nine recorded trials and an idle session.'
        }
        $workerAction = 'AnalysisWorker'
        $log = 'verify_job'
    }
    $invocation = @{
        FilePath = 'powershell.exe'
        ArgumentList = '-NoProfile -ExecutionPolicy Bypass -File "' + $PSCommandPath + '" -Action ' + $workerAction + ' -Session "' + $Session + '"'
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = "$Session/$log.out.log"
        RedirectStandardError = "$Session/$log.err.log"
    }
    $job = Start-Process @invocation
    [pscustomobject]@{ session = $Session; worker_pid = $job.Id; status_file = "$Session/STATUS.json" }
    return
}

$Session = (Resolve-Path -LiteralPath $Session).Path
if ((Split-Path -Parent $Session) -ne (Resolve-Path -LiteralPath $runs).Path) {
    throw 'The session must be directly under local_runs/obstacle_replanning.'
}
if ($Action -eq 'Worker' -and (Test-Path -LiteralPath "$Session/STATUS.json")) {
    throw 'Collection requires a new session.'
}

$mutex = [Threading.Mutex]::new($false, 'VriObstacleReplanningWarehouse')
$ownsRun = $false
$router = $null
$sim = $null
$nav = $null
$child = $null
$phase = 'startup'
$state = 'failed'
$detail = ''
try {
    try {
        $ownsRun = $mutex.WaitOne(0)
    } catch [Threading.AbandonedMutexException] {
        $ownsRun = $true
    }
    if (!$ownsRun) { throw 'Another obstacle-replanning worker is running.' }
    $env:PYTHONUNBUFFERED = '1'
    $scripts = $PSScriptRoot.Replace([char]92, [char]47)
    if ($Action -eq 'Worker') {
        Write-RunStatus 'running' $phase
        $env:VRI_REPLANNING_SESSION = $Session
        $env:ROS_LOG_DIR = "$Session/ros_logs"
        $env:RMW_IMPLEMENTATION = 'rmw_zenoh_cpp'
        $env:ROS_DOMAIN_ID = '0'
        $env:PYTHONPATH = "$root/ros2_ws/src/inspection_navigation"
        $null = New-Item -ItemType Directory -Path $env:ROS_LOG_DIR
        if (!(Get-Process rmw_zenohd -ErrorAction SilentlyContinue)) {
            $router = Start-PixiCommand 'zenoh' @('run', 'zenoh')
            $until = (Get-Date).AddSeconds(45)
            while (!(Get-Process rmw_zenohd -ErrorAction SilentlyContinue)) {
                if ($router.HasExited -or (Get-Date) -ge $until) { throw 'Zenoh failed to start. See zenoh.err.log.' }
                Start-Sleep -Seconds 1
            }
        }
        if (Get-Process kit, component_container_isolated -ErrorAction SilentlyContinue) {
            throw 'An Isaac Sim or Nav2 process is already running.'
        }
        $phase = 'opening warehouse'
        Write-RunStatus 'running' $phase
        $sim = Start-PixiCommand 'isaac' @('run', 'cmd', '/d', '/c', $isaac,
            '--/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge', '--exec', "$scripts/warehouse_scene.py")
        $until = (Get-Date).AddMinutes(8)
        while (!(Test-Path -LiteralPath "$Session/scene_ready.json")) {
            if ($sim.HasExited -or (Test-Path -LiteralPath "$Session/scene_error.txt") -or (Get-Date) -ge $until) {
                throw 'Warehouse did not become ready. See isaac.out.log and scene_error.txt.'
            }
            Start-Sleep -Seconds 2
        }
        $phase = 'collecting nine trials'
        Write-RunStatus 'running' $phase
        $params = $root.Replace([char]92, [char]47) + '/configs/nav2/carter_replanning.yaml'
        $nav = Start-PixiCommand 'nav2' @('run', 'ros2', 'launch', 'carter_navigation', 'carter_navigation.launch.py',
            "params_file:=$params")
        $child = Start-PixiCommand 'trials' @('run', 'python', '-u', "$scripts/run_experiment.py", '--session', $Session)
        $code = Receive-ExitCode $child 3600 'trials'
        if ($code -ne 0) { throw "Collection exited with code $code. See trials.err.log." }
    }
    $phase = 'verifying evidence'
    Write-RunStatus 'running' $phase
    $child = Start-PixiCommand 'analysis' @('run', 'python', '-u', "$scripts/analyze_experiment.py", "$Session/trials")
    $analysis = Receive-ExitCode $child 900 'analysis'
    if ($analysis -notin 0, 1 -or !(Test-Path -LiteralPath "$Session/trials/summary.json")) {
        throw "Analysis exited with code $analysis. See analysis.err.log."
    }
    $summary = Get-Content -Raw -LiteralPath "$Session/trials/summary.json" | ConvertFrom-Json
    $child = Start-PixiCommand 'plot' @('run', 'python', "$scripts/plot_evidence.py", "$Session/trials")
    $plot = Receive-ExitCode $child 120 'plot'
    $state = if ($analysis -eq 0 -and $summary.passed -and $plot -eq 0) { 'passed' } else { 'needs_review' }
    $phase = 'complete'
    $failedChecks = @($summary.checks.PSObject.Properties | Where-Object { !$_.Value } | Select-Object -ExpandProperty Name)
    $detail = if ($failedChecks) { 'Failed checks: ' + ($failedChecks -join ', ') } else { 'See trials/summary.json.' }
    if ($plot -ne 0) { $detail += ' Plot generation failed. See plot.err.log.' }
} catch {
    $detail = $_.Exception.Message
    Write-Warning $detail
} finally {
    try {
        Stop-JobProcessTree $child
        if ($sim -and !$sim.HasExited -and (Test-Path -LiteralPath "$Session/scene_commands")) {
            $id = [guid]::NewGuid().ToString('N')
            $command = Join-Path "$Session/scene_commands" $id
            [IO.File]::WriteAllText("$command.tmp", (@{ id = $id; op = 'quit' } | ConvertTo-Json), $utf8)
            [IO.File]::Move("$command.tmp", "$command.request.json")
            $null = $sim.WaitForExit(25000)
        }
        Stop-JobProcessTree $sim
        Stop-JobProcessTree $nav
        Stop-JobProcessTree $router
    } catch {
        Write-Warning $_.Exception.Message
    } finally {
        if ($ownsRun -or $Action -eq 'Worker') {
            Write-RunStatus $state $phase $detail
        }
        if ($ownsRun) { $mutex.ReleaseMutex() }
        $mutex.Dispose()
    }
}
