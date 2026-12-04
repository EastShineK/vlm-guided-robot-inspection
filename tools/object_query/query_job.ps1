[CmdletBinding()]
param(
    [ValidateSet('Start', 'Status')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [string]$Server,
    [string]$ProjectRoot,
    [string]$SemanticMemory,
    [string]$BaseManifest
)

$ErrorActionPreference = 'Stop'
$localSettings = Join-Path $PSScriptRoot '.env.query.psd1'
if (Test-Path -LiteralPath $localSettings -PathType Leaf) {
    $settings = Import-PowerShellDataFile -LiteralPath $localSettings
    if (-not $Server) { $Server = $settings.Server }
    if (-not $ProjectRoot) { $ProjectRoot = $settings.ProjectRoot }
    if (-not $SemanticMemory) { $SemanticMemory = $settings.SemanticMemory }
    if (-not $BaseManifest) { $BaseManifest = $settings.BaseManifest }
}
$ProjectRoot = ([string]$ProjectRoot).TrimEnd('/')
if ($Server -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$') {
    throw 'Set -Server to an OpenSSH host alias or user@host.'
}
$remotePath = '^/[A-Za-z0-9._/-]+$'
if ($ProjectRoot -notmatch $remotePath) {
    throw 'Set -ProjectRoot to an absolute server path without spaces.'
}
$jobs = "$ProjectRoot/runs/object_query"
$sessionPrefix = 'vri-object-query'
$sshOptions = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes')

function Invoke-QuerySsh {
    param([string]$Command)
    & ssh @sshOptions $Server $Command
    if ($LASTEXITCODE -ne 0) { throw "SSH command failed with exit code $LASTEXITCODE" }
}

if ($Action -eq 'Start') {
    if ($SemanticMemory -notmatch $remotePath -or $BaseManifest -notmatch $remotePath) {
        throw 'Start requires -SemanticMemory and -BaseManifest as absolute server paths without spaces.'
    }
    if (-not $RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $run = "$jobs/$RunId"
    $code = "$run/code"
    $package = "$code/server/task_planning"
    $repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $sources = @('task_schema.py', 'query_parser.py', 'semantic_query.py', 'evaluate_parser.py', 'run_object_query.py') |
        ForEach-Object { Join-Path $repo "server/task_planning/$_" }
    $configs = @('qwen_parser.json', 'warehouse_query_context.json', 'warehouse_commands.jsonl') |
        ForEach-Object { Join-Path $repo "configs/object_query/$_" }
    Invoke-QuerySsh "mkdir -p $jobs && mkdir $run && mkdir -p $package"
    & scp -q @sshOptions @sources "${Server}:$package/"
    if ($LASTEXITCODE -ne 0) { throw 'Object query source upload failed' }
    & scp -q @sshOptions @configs "${Server}:$code/"
    if ($LASTEXITCODE -ne 0) { throw 'Object query configuration upload failed' }
    $session = "$sessionPrefix-$RunId"
    Invoke-QuerySsh "tmux new-session -d -s $session -c $run python3 -u $package/run_object_query.py --run $run --project $ProjectRoot --semantic-memory $SemanticMemory --base-manifest $BaseManifest"
    Invoke-QuerySsh "tmux has-session -t =$session || test -f $run/STATUS.json"
    Write-Output "Server run $run"
    return
}

$run = if ($RunId) { "$jobs/$RunId" } else { (Invoke-QuerySsh "cat $jobs/LATEST").Trim() }
if ($run -notmatch ('^' + [regex]::Escape($jobs) + '/run_\d{8}_\d{6}_\d{3}$')) { throw 'Invalid object query run directory' }
$status = (Invoke-QuerySsh "cat $run/STATUS.json" | Out-String | ConvertFrom-Json)
if ($status.state -eq 'running') {
    $id = Split-Path $run -Leaf
    $session = Invoke-QuerySsh "if tmux has-session -t =$sessionPrefix-$id 2>/dev/null; then echo active; else echo stopped; fi"
    if ($session -eq 'stopped') {
        $status = (Invoke-QuerySsh "cat $run/STATUS.json" | Out-String | ConvertFrom-Json)
        if ($status.state -eq 'running') {
            $status.state = 'failed'
            $status.detail = "The tmux worker exited without recording its outcome. See $run/run.log"
        }
    }
}
$progress = Invoke-QuerySsh "if test -f $run/result/progress.json; then cat $run/result/progress.json; fi"
if ($progress) {
    $status | Add-Member -NotePropertyName progress -NotePropertyValue ($progress | Out-String | ConvertFrom-Json)
}
$status | ConvertTo-Json -Depth 10
