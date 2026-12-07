[CmdletBinding()]
param(
    [ValidateSet('Start', 'Status', 'PublishEpisode')][string]$Action = 'Status',
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId,
    [ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$EpisodeRunId,
    [string]$Server,
    [string]$ProjectRoot,
    [string]$SemanticMemory,
    [string]$BaseManifest,
    [string]$Capture,
    [string]$QueryRequests,
    [ValidateRange(1024, 65535)][int]$ServerPort = 8010
)
$ErrorActionPreference = 'Stop'
$localSettings = Join-Path $PSScriptRoot '.env.verification.psd1'
if (Test-Path -LiteralPath $localSettings -PathType Leaf) {
    $settings = Import-PowerShellDataFile -LiteralPath $localSettings
    if (-not $Server) { $Server = $settings.Server }
    if (-not $ProjectRoot) { $ProjectRoot = $settings.ProjectRoot }
    if (-not $SemanticMemory) { $SemanticMemory = $settings.SemanticMemory }
    if (-not $BaseManifest) { $BaseManifest = $settings.BaseManifest }
    if (-not $Capture) { $Capture = $settings.Capture }
    if (-not $QueryRequests) { $QueryRequests = $settings.QueryRequests }
}
$ProjectRoot = ([string]$ProjectRoot).TrimEnd('/')
$remotePath = '^/[A-Za-z0-9._/-]+$'
if ($Server -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$') {
    throw 'Set -Server to an OpenSSH host alias or user@host.'
}
if ($ProjectRoot -notmatch $remotePath) {
    throw 'Set -ProjectRoot to an absolute server path without spaces.'
}
$jobs = "$ProjectRoot/runs/target_verification"
$sshOptions = @('-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes')

function Invoke-VerificationSsh {
    param([string]$Command)
    & ssh @sshOptions $Server $Command
    if ($LASTEXITCODE -ne 0) { throw "SSH command failed with exit code $LASTEXITCODE" }
}

if ($Action -eq 'Start') {
    foreach ($path in @($SemanticMemory, $BaseManifest, $Capture, $QueryRequests)) {
        if ($path -notmatch $remotePath) {
            throw 'Start requires absolute server paths without spaces for -SemanticMemory, -BaseManifest, -Capture, and -QueryRequests.'
        }
    }
    if (-not $RunId) { $RunId = 'run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff') }
    $run = "$jobs/$RunId"
    $code = "$run/code"
    $package = "$code/server/target_verification"
    $planner = "$code/server/task_planning"
    $repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $modules = @('protocol.py', 'serve.py', 'evaluate.py', 'run_verification.py') |
        ForEach-Object { Join-Path $repo "server/target_verification/$_" }
    $dependencies = @('task_schema.py', 'query_parser.py', 'semantic_query.py', 'run_object_query.py') |
        ForEach-Object { Join-Path $repo "server/task_planning/$_" }
    $configuration = @('qwen_verifier.json', 'warehouse_cases.jsonl') |
        ForEach-Object { Join-Path $repo "configs/target_verification/$_" }
    Invoke-VerificationSsh "mkdir -p $jobs && mkdir $run && mkdir -p $package $planner"
    & scp -q @sshOptions @modules "${Server}:$package/"
    if ($LASTEXITCODE) { throw 'Verification source upload failed' }
    & scp -q @sshOptions @dependencies "${Server}:$planner/"
    if ($LASTEXITCODE) { throw 'Verification dependency upload failed' }
    & scp -q @sshOptions @configuration "${Server}:$code/"
    if ($LASTEXITCODE) { throw 'Verification configuration upload failed' }
    $prefix = "$ProjectRoot/envs/rx-vlm/bin/python"
    $name = "vri-target-verification-$RunId"
    Invoke-VerificationSsh "tmux new-session -d -s $name -c $code $prefix -u -m server.target_verification.run_verification --run $run --project $ProjectRoot --semantic-memory $SemanticMemory --base-manifest $BaseManifest --capture $Capture --tasks $QueryRequests --port $ServerPort"
    Invoke-VerificationSsh "tmux has-session -t =$name || test -f $run/STATUS.json"
    Write-Output $run
    return
}

$run = if ($RunId) { "$jobs/$RunId" } else { (Invoke-VerificationSsh "cat $jobs/LATEST").Trim() }
if ($run -notmatch ('^' + [regex]::Escape($jobs) + '/run_\d{8}_\d{6}_\d{3}$')) { throw 'Invalid verification run directory' }
if ($Action -eq 'PublishEpisode') {
    if (-not $EpisodeRunId) { throw 'Specify the completed local episode ID' }
    $repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
    $session = Join-Path $repo "local_runs/target_verification/$EpisodeRunId"
    $result = Join-Path $session 'episode_result.json'
    $episode = Get-Content -Encoding utf8 -Raw -LiteralPath $result | ConvertFrom-Json
    $capture = Get-Content -Encoding utf8 -Raw -LiteralPath "$session/capture.json" | ConvertFrom-Json
    if ($episode.state -ne 'passed' -or $episode.navigation_status -ne 'succeeded' -or
        $episode.decision -ne 'verified' -or $capture.rgb_timestamp_ns -le $capture.request_timestamp_ns) {
        throw 'The local episode does not have verified navigation and a fresh image'
    }
    $staged = "$run/episode_receipt.incoming"
    Invoke-VerificationSsh "test -f $run/STATUS.json && test ! -e $run/episode_receipt.json"
    & scp -q @sshOptions $result "${Server}:$staged"
    if ($LASTEXITCODE) { throw 'Episode receipt upload failed' }
    Invoke-VerificationSsh "mv -n $staged $run/episode_receipt.json && test ! -e $staged"
    Write-Output "Published $EpisodeRunId to $run"
    return
}
$status = (Invoke-VerificationSsh "cat $run/STATUS.json" | Out-String | ConvertFrom-Json)
$progress = Invoke-VerificationSsh "if test -f $run/evaluation/progress.json; then cat $run/evaluation/progress.json; fi"
if ($progress) {
    $status | Add-Member -NotePropertyName progress -NotePropertyValue ($progress | Out-String | ConvertFrom-Json)
}
$status | ConvertTo-Json -Depth 12
