[CmdletBinding()]
param(
    [ValidateSet('Start', 'Status')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [string]$Server,
    [string]$ProjectRoot,
    [string]$Capture,
    [string]$GsManifest,
    [string]$EvaluationFile
)

$ErrorActionPreference = 'Stop'
$localSettings = Join-Path $PSScriptRoot '.env.perception.psd1'
if (Test-Path -LiteralPath $localSettings -PathType Leaf) {
    $settings = Import-PowerShellDataFile -LiteralPath $localSettings
    if (-not $Server) { $Server = $settings.Server }
    if (-not $ProjectRoot) { $ProjectRoot = $settings.ProjectRoot }
    if (-not $Capture) { $Capture = $settings.Capture }
    if (-not $GsManifest) { $GsManifest = $settings.GsManifest }
    if (-not $EvaluationFile) { $EvaluationFile = $settings.EvaluationFile }
}
$ProjectRoot = $ProjectRoot.TrimEnd('/')
if ($Server -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$') {
    throw 'Set -Server to an OpenSSH host alias or user@host.'
}
$remotePath = '^/[A-Za-z0-9._/-]+$'
if ($ProjectRoot -notmatch $remotePath) {
    throw 'Set -ProjectRoot to an absolute server path without spaces.'
}
$jobs = "$ProjectRoot/runs/semantic_memory"
$sessionPrefix = 'vri-semantic-memory'
$sshOptions = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes')

function Invoke-PerceptionSsh {
    param([string]$Command)
    & ssh @sshOptions $Server $Command
    if ($LASTEXITCODE -ne 0) { throw "SSH command failed with exit code $LASTEXITCODE" }
}

if ($Action -eq 'Start') {
    if ($Capture -notmatch $remotePath -or $GsManifest -notmatch $remotePath) {
        throw 'Start requires -Capture and -GsManifest as absolute server paths without spaces.'
    }
    if (-not $RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $run = "$jobs/$RunId"
    $code = "$run/code"
    $package = "$code/server/feature_extraction"
    $repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $moduleFiles = @('associate.py', 'rgbd.py', 'segment_image.py', 'gaussian_memory.py',
        'evaluate_semantic_memory.py', 'build_semantic_memory.py', 'run_semantic_memory.py')
    $modulePaths = $moduleFiles | ForEach-Object { Join-Path $repo "server/feature_extraction/$_" }
    $config = Join-Path $repo 'configs/semantic_memory/open_vocab_small_v1.json'
    if (-not $EvaluationFile) {
        $EvaluationFile = Join-Path $repo 'configs/semantic_memory/evaluation_small_v1.json'
    }
    if (-not (Test-Path -LiteralPath $EvaluationFile -PathType Leaf)) {
        throw "Evaluation annotations not found: $EvaluationFile"
    }
    $evaluation = (Resolve-Path -LiteralPath $EvaluationFile).Path
    Invoke-PerceptionSsh "mkdir -p $jobs && mkdir $run && mkdir -p $package"
    & scp -q @sshOptions @modulePaths "${Server}:$package/"
    if ($LASTEXITCODE -ne 0) { throw 'Semantic memory source upload failed' }
    & scp -q @sshOptions $config "${Server}:$code/"
    if ($LASTEXITCODE -ne 0) { throw 'Semantic memory configuration upload failed' }
    & scp -q @sshOptions $evaluation "${Server}:$code/evaluation_small_v1.json"
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation annotations upload failed' }
    $session = "$sessionPrefix-$RunId"
    Invoke-PerceptionSsh "tmux new-session -d -s $session -c $run python3 -u $package/run_semantic_memory.py --run $run --project $ProjectRoot --capture $Capture --gs-manifest $GsManifest"
    Invoke-PerceptionSsh "tmux has-session -t =$session || test -f $run/STATUS.json"
    Write-Output "Server run $run"
    return
}

$run = if ($RunId) { "$jobs/$RunId" } else { (Invoke-PerceptionSsh "cat $jobs/LATEST").Trim() }
if ($run -notmatch ('^' + [regex]::Escape($jobs) + '/run_\d{8}_\d{6}_\d{3}$')) {
    throw 'Invalid semantic memory run directory'
}
$status = (Invoke-PerceptionSsh "cat $run/STATUS.json" | Out-String | ConvertFrom-Json)
$progressRaw = Invoke-PerceptionSsh "if test -f $run/result/progress.json; then cat $run/result/progress.json; fi"
if ($progressRaw) {
    $status | Add-Member -NotePropertyName progress -NotePropertyValue ($progressRaw | Out-String | ConvertFrom-Json)
}
if ($status.state -eq 'running') {
    $id = Split-Path $run -Leaf
    $session = Invoke-PerceptionSsh "if tmux has-session -t =$sessionPrefix-$id 2>/dev/null; then echo active; else echo stopped; fi"
    if ($session -eq 'stopped') {
        $final = (Invoke-PerceptionSsh "cat $run/STATUS.json" | Out-String | ConvertFrom-Json)
        if ($final.state -eq 'running') {
            $status.state = 'failed'
            $status.detail = "The tmux worker stopped before recording its exit state. See $run/run.log"
        } else {
            $status.state = $final.state
            $status.phase = $final.phase
            $status.detail = $final.detail
            $status.updated_at = $final.updated_at
        }
    }
}
$status | ConvertTo-Json -Depth 10
