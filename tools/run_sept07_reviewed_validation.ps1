<#
Runs the reviewed Sept 7 APKs, not whichever APK a later build left in the mirror.
The receipt pins both APK SHA256 values; a changed build needs its own reviewed receipt.

Examples (use the exact serial reported by adb devices):
  .\tools\run_sept07_reviewed_validation.ps1 -DeviceSerial '<adb-serial>'
  .\tools\run_sept07_reviewed_validation.ps1 -DeviceSerial '<adb-serial>' -Physical

Default: install both APKs, run all 3 PreviewChrome tests, then all 3 pool-region tests
and immediately retrieve the full ABBA JSON. No physical EVK recording is started.
With -Physical: also run the exact physical-source method for 600 seconds using QNN.
The phone must be unlocked, EVK attached and USB permission already granted. These
are assertions in requirePhysicalSources(), so absence fails rather than skips.
Real thermal >=3 may skip the UI tests; any skip fails this entry point. Cool the
phone before rerunning. This script does not override Android's thermal status.

The physical test polls results at 2 Hz and only asserts runtime phase != ERROR.
JUnit success therefore DOES NOT prove fresh results every 50 ms or sustained real
time. We retain a continuous logcat and the full observation JSON, but deliberately
leave sustainedRealtimeAccepted=false for separate cadence/gap/thermal analysis.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[^"\\\r\n]+$')][string]$DeviceSerial,
    [string]$SourceRoot = 'D:/BuildTemp/dagr0906',
    [string]$AdbPath = 'adb',
    [string]$ReceiptPath = '',
    [switch]$Physical,
    [ValidateRange(600,900)][int]$PhysicalDurationSeconds = 600
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $PSScriptRoot 'run_dagr_0906_acceptance.ps1'
if ([string]::IsNullOrWhiteSpace($ReceiptPath)) {
    $ReceiptPath = Join-Path $repoRoot 'docs/design/2026-09-07/staged-thermal-wall-build.json'
}
$evidence = Join-Path $repoRoot ('docs/experiments/assets/2026-09-07-reviewed-validation/' +
    (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$state = [ordered]@{
    startedAt = (Get-Date).ToString('o'); device = $DeviceSerial
    status = 'running'; currentStep = 'preflight'; receipt = $ReceiptPath
    softwareRegressionPassed = $false; poolReportComplete = $false
    poolTimingComparable = $false; physicalRequested = [bool]$Physical
    physicalObservationCollected = $false; sustainedRealtimeAccepted = $false
    realtimeNote = 'Not accepted by this script: inspect completion cadence, long gaps and thermal pauses separately.'
    steps = [System.Collections.Generic.List[object]]::new()
}

function Save-ReviewedState {
    $state | ConvertTo-Json -Depth 12 |
        Set-Content -LiteralPath (Join-Path $evidence 'reviewed-validation.json') -Encoding utf8
}

function Invoke-ReviewedAdb([string[]]$Arguments) {
    $output = & $AdbPath -s $DeviceSerial @Arguments 2>&1
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "ADB failed ($code), $($Arguments[0]): $($output -join ' ')" }
    $output
}

function Invoke-ReviewedStep([string]$Name, [string]$Classes, [int]$ExpectedTests,
    [bool]$InstallApks = $false, [int]$DurationSeconds = 0) {
    $state.currentStep = $Name
    $step = [ordered]@{ name = $Name; classes = $Classes; expectedTests = $ExpectedTests
        status = 'running'; evidencePath = $null }
    $state.steps.Add($step)
    Save-ReviewedState
    $arguments = @{ SourceRoot = $SourceRoot; AdbPath = $AdbPath; DeviceSerial = $DeviceSerial
        Classes = $Classes; Label = $Name; RgbBackend = 'QNN'; PhysicalDurationSeconds = $DurationSeconds }
    if ($InstallApks) { $arguments.Install = $true }
    try {
        & $runner @arguments | ForEach-Object {
            $line = [string]$_
            Write-Host $line
            if ($line -match '^Evidence: (.+)$') { $step.evidencePath = $Matches[1].Trim() }
        }
        if (-not $step.evidencePath) { throw 'Runner returned without an evidence directory' }
        $result = Get-Content -LiteralPath (Join-Path $step.evidencePath 'result.json') -Raw | ConvertFrom-Json
        $body = Get-Content -LiteralPath (Join-Path $step.evidencePath 'instrumentation.log') -Raw
        if ($result.passed -ne $true -or $result.skipped -ne 0 -or $result.instrumentExit -ne 0 -or
            $body -match '(?m)^INSTRUMENTATION_STATUS_CODE: -[34]\s*$') {
            throw 'Runner failed or skipped tests; cannot accept this step'
        }
        $count = [regex]::Match($body, 'OK \((\d+) tests?\)')
        if (-not $count.Success -or [int]$count.Groups[1].Value -ne $ExpectedTests) {
            throw "Expected exactly $ExpectedTests tests; test selection or APK contents changed"
        }
        $step.status = 'passed'
        Save-ReviewedState
        return [string]$step.evidencePath
    } catch {
        $step.status = 'failed'
        Save-ReviewedState
        throw
    }
}

function Get-DeviceJson([string]$Name) {
    if ($Name -notin @('dagr-pool-output-regions-abba.json', 'dagr-sustained.json')) {
        throw 'Unexpected report name'
    }
    # JSON is text. Do not use PowerShell redirection for PNG/RAW/APK or other binary data.
    $lines = Invoke-ReviewedAdb @('exec-out','run-as','com.example.handyevent','cat',"files/$Name")
    $text = ($lines | ForEach-Object { [string]$_ }) -join "`n"
    $destination = Join-Path $evidence $Name
    $text | Set-Content -LiteralPath $destination -Encoding utf8
    $parsed = $text | ConvertFrom-Json -ErrorAction Stop
    if ($null -eq $parsed) { throw "Empty device report: $Name" }
    return $parsed
}

try {
    foreach ($required in @($runner, $AdbPath, $ReceiptPath)) {
        if (-not (Test-Path -LiteralPath $required -PathType Leaf)) { throw "Missing required file: $required" }
    }
    $receipt = Get-Content -LiteralPath $ReceiptPath -Raw | ConvertFrom-Json
    if (@($receipt.mismatches).Count -ne 0 -or $receipt.checkedSourceFiles -lt 1) {
        throw 'Receipt does not establish source/mirror agreement'
    }
    $apk = Join-Path $SourceRoot 'app/build/outputs/apk/debug/app-debug.apk'
    $testApk = Join-Path $SourceRoot 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk'
    $appHash = (Get-FileHash -LiteralPath $apk -Algorithm SHA256).Hash.ToLowerInvariant()
    $testHash = (Get-FileHash -LiteralPath $testApk -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($receipt.finalAppSha256 -notmatch '^[a-fA-F0-9]{64}$' -or
        $receipt.finalTestSha256 -notmatch '^[a-fA-F0-9]{64}$' -or
        $appHash -ne $receipt.finalAppSha256 -or $testHash -ne $receipt.finalTestSha256) {
        throw 'APK identity differs from the reviewed receipt. Do not call a later mirror build this final version.'
    }
    $state.appSha256 = $appHash; $state.testSha256 = $testHash
    Copy-Item -LiteralPath $ReceiptPath -Destination (Join-Path $evidence 'build-receipt.json')
    $deviceState = (Invoke-ReviewedAdb @('get-state')) -join "`n"
    if ($deviceState.Trim() -ne 'device') { throw 'ADB target is absent, offline or unauthorized' }
    $state.fingerprint = (Invoke-ReviewedAdb @('shell','getprop','ro.build.fingerprint')) -join ''
    Save-ReviewedState

    $null = Invoke-ReviewedStep -Name 'sept07-reviewed-ui' -Classes 'com.example.handyevent.PreviewChromeDeviceTest' `
        -ExpectedTests 3 -InstallApks $true
    $state.softwareRegressionPassed = $true

    # Remove only this generated report, so an old complete ABBA file cannot mask a failed run.
    $null = Invoke-ReviewedAdb @('shell','run-as','com.example.handyevent','rm','-f','files/dagr-pool-output-regions-abba.json')
    $poolFailure = $null; $pullFailure = $null; $poolEvidence = $null; $pool = $null
    try {
        $poolEvidence = Invoke-ReviewedStep -Name 'sept07-reviewed-pool' `
            -Classes 'com.example.handyevent.DagrPoolOutputRegionDeviceTest' -ExpectedTests 3
    } catch { $poolFailure = $_ }
    # Fetch immediately after the test, including any partial file on a failed run.
    try { $pool = Get-DeviceJson 'dagr-pool-output-regions-abba.json' } catch { $pullFailure = $_ }
    if ($poolFailure) { throw $poolFailure }
    if ($pullFailure) { throw $pullFailure }
    $state.currentStep = 'validate-complete-abba'
    if ($pool.nodeCount -lt 1 -or @($pool.legs).Count -ne 4) { throw 'ABBA report is incomplete' }
    $modes = @($false, $true, $true, $false)
    for ($index = 0; $index -lt 4; $index++) {
        $leg = $pool.legs[$index]
        if ($leg.leg -ne $index -or $leg.poolOutputRegions -ne $modes[$index] -or
            @($leg.samples).Count -ne 5 -or $leg.summary.sampleCount -ne 5 -or
            $leg.summary.validation -ne 'raw-head-bits-and-pool-counts-match-reference' -or
            $leg.summary.fourPoolStagesPerSample -ne $true -or $leg.summary.gpuTimingsNonnegative -ne $true) {
            throw "ABBA leg $index has missing samples or invalid numerical validation"
        }
        foreach ($sample in $leg.samples) {
            $pools = @($sample.stages | Where-Object { $_.stage -in @('pool1','pool1_image','pool2','pool3','pool4') })
            if ($sample.wallNs -le 0 -or $sample.gpuNs -lt 0 -or $pools.Count -ne 4) {
                throw "ABBA leg $index has an incomplete stage array"
            }
            foreach ($stage in $sample.stages) {
                if ($stage.wallNs -lt 0 -or $stage.gpuNs -lt 0) { throw 'Negative stage timing in ABBA file' }
            }
        }
    }
    $poolLog = Get-Content -LiteralPath (Join-Path $poolEvidence 'logcat.txt') -Raw
    if ($poolLog -notmatch 'DAGR_POOL_OUTPUT_BITS_JSON\s+\{[^\r\n]*"allStageRawBitsPassed"\s*:\s*true') {
        throw 'Missing complete-stage raw-bit comparison evidence'
    }
    $state.poolReportComplete = $true
    $thermalLevels = @($pool.legs | ForEach-Object { $_.thermalBefore; $_.thermalAfter } | Select-Object -Unique)
    $unstable = @($pool.legs | Where-Object { $_.perfThermalStable -ne $true -or $_.thermalBefore -ne $_.thermalAfter })
    if ($unstable.Count -ne 0 -or $thermalLevels.Count -ne 1 -or $thermalLevels[0] -ge 3) {
        throw 'ABBA numerical evidence retained, but thermal conditions differ: performance comparison is not accepted'
    }
    $state.poolTimingComparable = $true
    Save-ReviewedState

    if ($Physical) {
        $state.currentStep = 'physical-observation'
        $null = Invoke-ReviewedAdb @('shell','run-as','com.example.handyevent','rm','-f','files/dagr-sustained.json')
        $streamLog = Join-Path $evidence 'physical-logcat-continuous.txt'
        $streamError = Join-Path $evidence 'physical-logcat-stderr.txt'
        # Serial validation excludes quotes/backslashes; quoting preserves mDNS serial spaces.
        # Continuous capture avoids losing the session/backend prefix to the logcat ring buffer.
        $logArguments = @('-s', ('"' + $DeviceSerial + '"'), 'logcat','-v','threadtime','-T','1','DagrLive:I','*:S')
        $logProcess = Start-Process -FilePath $AdbPath -ArgumentList $logArguments -PassThru -WindowStyle Hidden `
            -RedirectStandardOutput $streamLog -RedirectStandardError $streamError
        $physicalFailure = $null; $physicalPullFailure = $null; $sustained = $null
        try {
            if ($logProcess.HasExited) { throw 'Continuous logcat exited before the physical test' }
            $null = Invoke-ReviewedStep -Name 'sept07-reviewed-physical' `
                -Classes 'com.example.handyevent.DagrLiveDeviceTest#mainModeRunsFullDagrOnPhysicalSourcesAndRoiClearStopsFusion' `
                -ExpectedTests 1 -DurationSeconds $PhysicalDurationSeconds
        } catch { $physicalFailure = $_ }
        finally {
            try { $sustained = Get-DeviceJson 'dagr-sustained.json' } catch { $physicalPullFailure = $_ }
            $streamExitedEarly = $logProcess.HasExited
            if (-not $logProcess.HasExited) {
                $logProcess.Kill()
                $null = $logProcess.WaitForExit(5000)
            }
            $logProcess.Dispose()
        }
        if ($physicalFailure) { throw $physicalFailure }
        if ($physicalPullFailure) { throw $physicalPullFailure }
        if ($streamExitedEarly) { throw 'Continuous logcat ended before the test finished; evidence may be incomplete' }
        $samples = @($sustained.samples)
        if ($sustained.durationSeconds -ne $PhysicalDurationSeconds -or $samples.Count -lt 2) {
            throw 'Physical observation duration or sample array is missing'
        }
        for ($index = 1; $index -lt $samples.Count; $index++) {
            if ([long]$samples[$index].hostNs -le [long]$samples[$index - 1].hostNs) {
                throw 'Physical host timestamps are not strictly increasing'
            }
        }
        $observedSeconds = ([double]$samples[-1].hostNs - [double]$samples[0].hostNs) / 1e9
        if ($observedSeconds -lt $PhysicalDurationSeconds - 2) { throw 'Incomplete physical observation coverage' }
        $backendRows = @(Get-Content -LiteralPath $streamLog | ForEach-Object {
            if ($_ -match 'DAGR_RGB_BACKEND_JSON (\{.*\})\s*$') { $Matches[1] | ConvertFrom-Json }
        })
        if ($backendRows.Count -eq 0 -or @($backendRows | Where-Object {
            $_.actual -ne 'QNN' -or $_.strictHtp -ne $true
        }).Count -ne 0) { throw 'The physical session did not establish strict QNN execution; the -e argument alone is insufficient' }
        $state.physicalObservationCollected = $true
        $state.physicalObservation = [ordered]@{
            requestedSeconds = $PhysicalDurationSeconds; coveredSeconds = $observedSeconds
            sampleCount = $samples.Count; confirmedStrictQnn = $true
            note = 'Samples are observations every 500 ms, not every completed inference. No accuracy or real-time verdict.'
        }
    }
    $state.status = 'completed'
    $state.currentStep = 'finished'
    Write-Host "Reviewed validation evidence: $evidence"
    Write-Host 'Software/transport checks complete. Sustained real-time performance remains a separate, unaccepted claim.'
} catch {
    $state.status = 'failed'
    $state.error = $_.Exception.Message
    Write-Warning "Validation stopped; evidence preserved at $evidence"
    throw
} finally {
    $state.endedAt = (Get-Date).ToString('o')
    Save-ReviewedState
}
