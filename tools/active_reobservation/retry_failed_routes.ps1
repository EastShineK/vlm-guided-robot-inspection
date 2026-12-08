[CmdletBinding()]
param([Parameter(Mandatory)][ValidatePattern('^run_\d{8}_\d{6}_\d{3}$')][string]$RunId)

$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$runs=Join-Path $root 'local_runs/active_reobservation'
$parent=Join-Path $runs $RunId
$utf8=[Text.UTF8Encoding]::new($false)
$children=@{}
function Save-Retry($state,$detail) {
    $value=@{ state=$state; detail=$detail; source_runs=$children; updated_at=(Get-Date).ToString('o') } | ConvertTo-Json -Depth 6
    [IO.File]::WriteAllText("$parent/route_retry.json",$value,$utf8)
}
function Wait-Experiment($folder) {
    $until=(Get-Date).AddMinutes(24)
    do {
        if (Test-Path -LiteralPath "$folder/STATUS.json") {
            $status=Get-Content -Encoding utf8 -Raw "$folder/STATUS.json" | ConvertFrom-Json
            if ($status.state -in 'passed','failed') { return }
        }
        Start-Sleep -Seconds 6
    } while ((Get-Date) -lt $until)
    throw "Experiment did not finish within the wait window: $folder"
}
try {
    Save-Retry 'running' 'Waiting for the original warehouse to finish'
    Wait-Experiment $parent
    $original=Get-Content -Encoding utf8 -Raw "$parent/episode_result.json" | ConvertFrom-Json
    $config=Get-Content -Encoding utf8 -Raw "$parent/scenario_config.json" | ConvertFrom-Json
    $outcome=@{}
    foreach ($case in $original.cases) {
        $outcome[$case.id]=$case
        $children[$case.id]=$RunId
        if ($case.passed -or $case.error -notmatch '^Initial navigation (timeout_canceled|aborted)') { continue }
        . "$PSScriptRoot/settings.ps1"
        $settings = Get-ReobservationSettings -ForStart
        $until=(Get-Date).AddMinutes(2)
        do {
            $alive=& ssh -o BatchMode=yes -o StrictHostKeyChecking=yes $settings.Server 'if tmux has-session -t =vri-active-reobservation-vlm 2>/dev/null; then echo active; else echo stopped; fi'
            if ($LASTEXITCODE) { throw 'Could not check the previous verifier' }
            if ($alive -eq 'stopped') { break }
            Start-Sleep -Seconds 3
        } while ((Get-Date) -lt $until)
        if ($alive -ne 'stopped') { throw 'Previous verifier did not release its session' }
        $scenario=$config.scenarios | Where-Object id -eq $case.id
        if ($scenario.retry_initial_world_xy) {
            $scenario.initial_world_xy = $scenario.retry_initial_world_xy
        }
        $child='run_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
        $cfgPath=Join-Path $parent ("retry_" + $case.id + '.json')
        [IO.File]::WriteAllText($cfgPath, (@{policy=$config.policy;scenarios=@($scenario)} | ConvertTo-Json -Depth 30), $utf8)
        $children[$case.id]=$child
        Save-Retry 'running' "Retrying $($case.id) from a fresh Isaac Sim scene"
        powershell -NoProfile -ExecutionPolicy Bypass -File "$PSScriptRoot/reobservation_job.ps1" -Action Start -RunId $child -ScenarioConfig $cfgPath
        if ($LASTEXITCODE) { throw 'Retry startup failed' }
        $trial=Join-Path $runs $child
        Wait-Experiment $trial
        $latest=Get-Content -Encoding utf8 -Raw "$trial/episode_result.json" | ConvertFrom-Json
        $outcome[$case.id]=$latest.cases[0]
    }
    $rows=@($original.cases | ForEach-Object { $outcome[$_.id] })
    $attempted=@($rows | Where-Object reobservation_navigation)
    $complete=@($rows | Where-Object passed).Count -eq $rows.Count
    $summary=@{
        state=$(if($complete){'passed'}else{'failed'})
        source_runs=$children; cases=$rows; scenario_count=$rows.Count
        successful_reobservations=@($rows | Where-Object {$_.initial.decision -eq 'uncertain' -and $_.second.decision -eq 'verified'}).Count
        additional_feedback_path_length_m=($attempted.reobservation_navigation.feedback_path_length_m | Measure-Object -Sum).Sum
        additional_wall_time_sec=($attempted.reobservation_navigation.wall_time_sec | Measure-Object -Sum).Sum
        non_floor_contact_reports=($rows.non_floor_contact_reports | Measure-Object -Sum).Sum
        note='The initial run and each independent route retry are retained separately.'
    }
    [IO.File]::WriteAllText("$parent/combined_report.json", ($summary | ConvertTo-Json -Depth 40), $utf8)
    Save-Retry $summary.state 'Original and independent retry results assembled'
} catch {
    Save-Retry 'failed' $_.Exception.Message
    exit 1
}
