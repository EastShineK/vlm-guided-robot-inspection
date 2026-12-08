function Get-ReobservationSettings {
    param([switch]$ForStart)

    $file = Join-Path $PSScriptRoot '../target_verification/.env.verification.psd1'
    if (!(Test-Path -LiteralPath $file -PathType Leaf)) {
        throw 'Configure tools/target_verification/.env.verification.psd1 before running reobservation.'
    }
    $settings = Import-PowerShellDataFile -LiteralPath $file
    if ($settings.Server -notmatch '^[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$') {
        throw 'Set Server to an OpenSSH host alias or user@host.'
    }
    $settings.ProjectRoot = ([string]$settings.ProjectRoot).TrimEnd('/')
    $remoteFields = @('ProjectRoot', 'SemanticMemory', 'BaseManifest')
    if ($ForStart) { $remoteFields += 'VerificationCode' }
    foreach ($field in $remoteFields) {
        if ($settings[$field] -notmatch '^/[A-Za-z0-9._/-]+$') {
            throw "Set $field to an absolute server path without spaces."
        }
    }
    if ($ForStart) {
        if (!$settings.LocalQueryRequests -or !(Test-Path -LiteralPath $settings.LocalQueryRequests -PathType Container)) {
            throw 'Set LocalQueryRequests to the local directory containing saved object-query results.'
        }
        $settings.LocalQueryRequests = (Resolve-Path -LiteralPath $settings.LocalQueryRequests).Path
    }
    return $settings
}
