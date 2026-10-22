param(
    [string]$SourceRoot = 'D:/BuildTemp/dagr0906',
    [string]$AdbPath = 'adb',
    [Parameter(Mandatory = $true)][string]$DeviceSerial,
    [string]$Classes = 'com.example.handyevent.DagrLiveInputDeviceTest,com.example.handyevent.DagrImageNativeDeviceTest',
    [string]$Label = 'input-sampling',
    [ValidateRange(0,900)][int]$PhysicalDurationSeconds = 0,
    [ValidateSet('CPU','NNAPI','XNNPACK','QNN')][string]$RgbBackend = 'XNNPACK',
    [string]$FollowupCandidates = '',
    [switch]$DetailedProfile,
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
if ($Label -notmatch '^[a-z0-9-]+$') { throw 'Label must be a simple directory name' }
$evidence = Join-Path $repoRoot ('docs/experiments/assets/2026-09-06-device-acceptance/' + (Get-Date -Format 'HHmmss') + '-' + $Label)
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
function Invoke-Adb([string[]]$Arguments) {
    $result = & $AdbPath -s $DeviceSerial @Arguments 2>&1
    if ($LASTEXITCODE -ne 0) { throw "ADB failed: $($Arguments[0]): $result" }
    $result
}
$apk = Join-Path $SourceRoot 'app/build/outputs/apk/debug/app-debug.apk'
$testApk = Join-Path $SourceRoot 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk'
$metadata = [ordered]@{
    startedAt = (Get-Date).ToString('o'); device = $DeviceSerial; classes = $Classes
    physicalDurationSeconds = $PhysicalDurationSeconds
    rgbReferenceBackend = $RgbBackend
    followupCandidates = $FollowupCandidates
    detailedProfile = [bool]$DetailedProfile
    sourceCommit = (& git -c "safe.directory=$SourceRoot" -C $SourceRoot rev-parse HEAD)
    sourceChanges = @(& git -c "safe.directory=$SourceRoot" -C $SourceRoot status --short)
    appSha256 = (Get-FileHash -LiteralPath $apk -Algorithm SHA256).Hash.ToLowerInvariant()
    testSha256 = (Get-FileHash -LiteralPath $testApk -Algorithm SHA256).Hash.ToLowerInvariant()
    fingerprint = (Invoke-Adb @('shell','getprop','ro.build.fingerprint'))
}
$overlayPath = Join-Path $SourceRoot 'acceptance-source-overlay.json'
if (Test-Path -LiteralPath $overlayPath) {
    $overlay = Get-Content -LiteralPath $overlayPath -Raw | ConvertFrom-Json
    foreach ($file in $overlay.files) {
        $actual = & git hash-object --no-filters (Join-Path $SourceRoot $file.path)
        if ($LASTEXITCODE -ne 0 -or $actual -ne $file.sha) { throw "Source overlay mismatch: $($file.path)" }
    }
    $metadata.sourceOverlay = $overlay
}
$metadata | ConvertTo-Json -Depth 5 | Set-Content (Join-Path $evidence 'metadata.json') -Encoding utf8
if ($Install) {
    Invoke-Adb @('install','-r','-t',$apk)
    Invoke-Adb @('install','-r','-t',$testApk)
}
Invoke-Adb @('shell','dumpsys','thermalservice') | Set-Content (Join-Path $evidence 'thermal-before.txt') -Encoding utf8
$deviceStart = ((Invoke-Adb @('shell','date','+%m-%d_%H:%M:%S.000')) -join '').Replace('_',' ')
Write-Output "Evidence: $evidence"
$extraArgs=@()
if($FollowupCandidates) {
    if($FollowupCandidates -notmatch '^[a-z0-9_,]+$') { throw 'Invalid followup candidate names' }
    $extraArgs=@('-e','dagrFollowupCandidates',$FollowupCandidates)
}
if($DetailedProfile) { $extraArgs += @('-e','dagrDetailedProfile','true') }
$output = & $AdbPath -s $DeviceSerial shell am instrument -w -r -e class $Classes -e dagrEventFixture golden_event_dsec0 -e dagrRgbFixture golden_rgb_dsec0 -e dagrRgbBackend $RgbBackend -e dagrPhysicalDurationSeconds $PhysicalDurationSeconds @extraArgs com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner 2>&1
$instrumentExit = $LASTEXITCODE
$output | Tee-Object -FilePath (Join-Path $evidence 'instrumentation.log')
Invoke-Adb @('logcat','-d','-v','threadtime','-T',$deviceStart,'System.out:I','TestRunner:I','AndroidRuntime:E','DagrLive:I','*:S') |
    Set-Content (Join-Path $evidence 'logcat.txt') -Encoding utf8
Invoke-Adb @('shell','dumpsys','thermalservice') | Set-Content (Join-Path $evidence 'thermal-after.txt') -Encoding utf8
$body = $output -join "`n"
$passed = $instrumentExit -eq 0 -and $body -match 'OK \([1-9]\d* tests?\)' -and $body -match 'INSTRUMENTATION_CODE: -1' -and $body -notmatch 'FAILURES!!!|INSTRUMENTATION_FAILED'
$skipped = [regex]::Matches($body, '(?m)^INSTRUMENTATION_STATUS_CODE: -[34]\s*$').Count
$passed = $passed -and $skipped -eq 0
@{ passed = $passed; skipped = $skipped; instrumentExit = $instrumentExit; endedAt = (Get-Date).ToString('o') } |
    ConvertTo-Json | Set-Content (Join-Path $evidence 'result.json') -Encoding utf8
if (-not $passed) { throw "Device acceptance failed; evidence preserved at $evidence" }
Write-Output "Passed: $evidence"
