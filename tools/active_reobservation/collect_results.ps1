[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$session=Join-Path $root "local_runs/active_reobservation/$RunId"
$opts=@('-o','BatchMode=yes','-o','StrictHostKeyChecking=yes')
$utf8=[Text.UTF8Encoding]::new($false)
$audits=@{}
function Save-Collection($state, $detail) {
    $json=@{ state=$state; phase=$detail; audits=$audits; updated_at=(Get-Date).ToString('o') } | ConvertTo-Json -Depth 5
    [IO.File]::WriteAllText((Join-Path $session 'artifact_status.json'), $json, $utf8)
}
try {
    . "$PSScriptRoot/settings.ps1"
    $settings = Get-ReobservationSettings
    $server = $settings.Server
    $remote = "$($settings.ProjectRoot)/runs/active_reobservation/$RunId/virtual_views"
    Save-Collection 'running' 'Waiting for local scenarios to finish'
    $limit=(Get-Date).AddMinutes(36)
    do {
        $local=Get-Content -Encoding utf8 -Raw "$session/STATUS.json" -ErrorAction SilentlyContinue
        $status=if($local){ $local | ConvertFrom-Json }
        if ($status.state -in 'passed','failed','interrupted') { break }
        if ((Get-Date) -ge $limit) { throw 'Local scenario job did not finish' }
        Start-Sleep -Seconds 5
    } while ($true)
    & ssh @opts $server 'if tmux has-session -t =vri-active-reobservation-vlm 2>/dev/null; then tmux kill-session -t =vri-active-reobservation-vlm; fi'
    if ($LASTEXITCODE) { throw 'Could not release the project verification service' }
    $configuration=Get-Content -Encoding utf8 -Raw "$session/scenario_config.json" | ConvertFrom-Json
    $auditCases=@($configuration.scenarios.id | Where-Object {$_ -in @('partial_occlusion','distant_observation')})
    foreach ($case in $auditCases) {
        $localPlan="$session/cases/$case/candidate_goals.json"
        if (!(Test-Path -LiteralPath $localPlan)) { $audits[$case]='no_candidate_log'; continue }
        $plan=Get-Content -Encoding utf8 -Raw $localPlan | ConvertFrom-Json
        if (!$plan.selected) { $audits[$case]='no_reachable_camera'; continue }
        Save-Collection 'running' "Collecting $case virtual views"
        $dir="$remote/$case"
        & ssh @opts $server "test -d $dir/code"
        if ($LASTEXITCODE -ne 0) {
            powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot/audit_virtual_views.ps1" -Action Start -RunId $RunId -Case $case
            if ($LASTEXITCODE) { $audits[$case]='startup_failed'; continue }
        }
        $limit=(Get-Date).AddMinutes(12)
        while ((Get-Date) -lt $limit) {
            $remoteState=& ssh @opts $server "if test -f $dir/result/report.json; then echo ready; elif tmux has-session -t =vri-observation-audit-$RunId-$case 2>/dev/null; then echo running; else echo failed; fi"
            if ($LASTEXITCODE -or $remoteState -ne 'running') { break }
            Start-Sleep -Seconds 6
        }
        if ($remoteState -ne 'ready') { $audits[$case]='render_pending_or_failed'; continue }
        $destination="$session/cases/$case/virtual_views"
        New-Item -ItemType Directory -Path $destination -Force | Out-Null
        & scp -q -o BatchMode=yes -o StrictHostKeyChecking=yes "${server}:$dir/result/*" "$destination/"
        $audits[$case]=if ($LASTEXITCODE) { 'copy_failed' } else { 'saved' }
    }
    $complete=($status.state -eq 'passed' -and $audits.Count -eq $auditCases.Count -and !($audits.Values | Where-Object {$_ -ne 'saved'}))
    Save-Collection $(if($complete){'passed'}else{'review_required'}) "Local suite ended as $($status.state)"
} catch {
    Save-Collection 'failed' $_.Exception.Message
    exit 1
}
