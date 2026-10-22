param(
    [Parameter(Mandatory=$true)][string]$DeviceSerial,
    [Parameter(Mandatory=$true)][string]$Label,
    [string]$SourceRoot='D:/BuildTemp/dagr0906',
    [string]$Classes='com.example.handyevent.DagrGpuOptimizationDeviceTest',
    [string]$Recordings='20260907_175621,20260907_175739',
    [string]$Candidates='',
    [ValidateSet('original','static')][string]$BasePreset='original',
    [string]$ReplayCandidate='',
    [long]$WindowOffsetUs=1000000,
    [long]$WindowStartUs=-1,
    [switch]$Install
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$adb='adb'
if($Label -notmatch '^[a-z0-9-]+$') { throw 'Invalid label' }
if($Classes -notmatch '^[A-Za-z0-9_.,#]+$') { throw 'Invalid test class' }
if($Candidates -and $Candidates -notmatch '^[a-z0-9_,]+$') { throw 'Invalid candidate names' }
if($ReplayCandidate -and $ReplayCandidate -notmatch '^([a-z0-9_]+)$') { throw 'Invalid replay candidate' }
if(($Recordings.Split(',') | Where-Object { $_ -notin @('20260907_175621','20260907_175739') }).Count) { throw 'Invalid recording' }
if($WindowOffsetUs -lt 0 -or $WindowStartUs -lt -1) { throw 'Invalid window position' }
$evidence=Join-Path $root ('docs/experiments/assets/'+(Get-Date -Format 'yyyy-MM-dd')+'-gpu-study/'+(Get-Date -Format 'HHmmss')+'-'+$Label)
New-Item -ItemType Directory -Path $evidence | Out-Null
function Invoke-Adb([string[]]$Arguments) {
    $result=& $adb -s $DeviceSerial @Arguments 2>&1
    if($LASTEXITCODE -ne 0) { throw "ADB failed: $($Arguments[0]): $result" }
    $result
}
$app=Join-Path $SourceRoot 'app/build/outputs/apk/debug/app-debug.apk'
$test=Join-Path $SourceRoot 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk'
$overlay=Get-Content (Join-Path $SourceRoot 'acceptance-source-overlay.json') -Raw | ConvertFrom-Json
foreach($file in $overlay.files) {
    $actual=& git hash-object --no-filters (Join-Path $SourceRoot $file.path)
    if($LASTEXITCODE -ne 0 -or $actual -ne $file.sha) { throw "Source overlay mismatch: $($file.path)" }
}
$metadata=[ordered]@{
    startedAt=(Get-Date).ToString('o'); device=$DeviceSerial; classes=$Classes
    recordings=$Recordings; candidates=$Candidates; basePreset=$BasePreset; replayCandidate=$ReplayCandidate; windowOffsetUs=$WindowOffsetUs; windowStartUs=$WindowStartUs
    appSha256=(Get-FileHash -LiteralPath $app -Algorithm SHA256).Hash.ToLowerInvariant()
    testSha256=(Get-FileHash -LiteralPath $test -Algorithm SHA256).Hash.ToLowerInvariant()
    sourceOverlay=$overlay; installRequested=[bool]$Install
    fingerprint=(Invoke-Adb @('shell','getprop','ro.build.fingerprint'))
}
$metadata | ConvertTo-Json -Depth 10 | Set-Content (Join-Path $evidence 'metadata.json') -Encoding utf8
if($Install) {
    Invoke-Adb @('install','-r','-t',$app) | Set-Content (Join-Path $evidence 'install-app.log') -Encoding utf8
    Invoke-Adb @('install','-r','-t',$test) | Set-Content (Join-Path $evidence 'install-test.log') -Encoding utf8
}
Invoke-Adb @('shell','dumpsys','thermalservice') | Set-Content (Join-Path $evidence 'thermal-before.txt') -Encoding utf8
$deviceStart=((Invoke-Adb @('shell','date','+%m-%d_%H:%M:%S.000')) -join '').Replace('_',' ')
$testArgs=@('-e','dagrGpuRecordings',$Recordings,'-e','dagrGpuWindowOffsetUs',$WindowOffsetUs.ToString(),'-e','dagrGpuBase',$BasePreset)
if($ReplayCandidate) { $testArgs+=@('-e','dagrReplayRecordings',$Recordings,'-e','dagrReplayCandidate',$ReplayCandidate) }
if($Candidates) { $testArgs+=@('-e','dagrGpuCandidates',$Candidates) }
if($WindowStartUs -ge 0) { $testArgs+=@('-e','dagrGpuWindowStartUs',$WindowStartUs.ToString()) }
Write-Output "Evidence: $evidence"
$output=& $adb -s $DeviceSerial shell am instrument -w -r -e class $Classes @testArgs com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner 2>&1
$instrumentExit=$LASTEXITCODE
$output | Tee-Object -FilePath (Join-Path $evidence 'instrumentation.log')
Invoke-Adb @('logcat','-d','-v','threadtime','-T',$deviceStart,'System.out:I','TestRunner:I','AndroidRuntime:E','DagrLive:I','*:S') | Set-Content (Join-Path $evidence 'logcat.txt') -Encoding utf8
Invoke-Adb @('shell','dumpsys','thermalservice') | Set-Content (Join-Path $evidence 'thermal-after.txt') -Encoding utf8
$body=$output -join "`n"
$skipped=[regex]::Matches($body,'(?m)^INSTRUMENTATION_STATUS_CODE: -[34]\s*$').Count
$passed=$instrumentExit -eq 0 -and $body -match 'OK \([1-9]\d* tests?\)' -and $body -match 'INSTRUMENTATION_CODE: -1' -and $body -notmatch 'FAILURES!!!|INSTRUMENTATION_FAILED' -and $skipped -eq 0
@{passed=$passed;skipped=$skipped;instrumentExit=$instrumentExit;endedAt=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content (Join-Path $evidence 'result.json') -Encoding utf8
if(-not $passed) { throw "Device study failed; evidence retained: $evidence" }
Write-Output "Passed: $evidence"
