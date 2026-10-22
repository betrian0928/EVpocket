param(
    [Parameter(Mandatory = $true)][string]$AssetRoot,
    [string]$SourceRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$AdbPath = 'adb',
    [string]$DeviceSerial,
    [string]$EventFixture = 'golden_event_dsec0',
    [ValidateSet('CPU', 'NNAPI', 'XNNPACK')][string]$RgbBackend = 'CPU',
    [string]$Classes = 'com.example.handyevent.DagrMultimodalDeviceTest,com.example.handyevent.DagrImageNativeDeviceTest,com.example.handyevent.DagrImagePreprocessorDeviceTest,com.example.handyevent.DagrRgbDeviceTest',
    [string]$LogDirectory,
    [switch]$SkipInstall,
    [switch]$SkipPayloadPush
)
$ErrorActionPreference = 'Stop'
$SourceRoot = (Resolve-Path -LiteralPath $SourceRoot).Path
$AssetRoot = (Resolve-Path -LiteralPath $AssetRoot).Path
if (-not $LogDirectory) {
    $LogDirectory = Join-Path $SourceRoot ('.dagr-runs/device-integration-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null
$adbTarget = if ($DeviceSerial) { @('-s', $DeviceSerial) } else { @() }

function Invoke-DagrAdb([string[]]$Arguments) {
    & $AdbPath @adbTarget @Arguments
    if ($LASTEXITCODE -ne 0) { throw "adb failed (exit $LASTEXITCODE): $($Arguments[0])" }
}

if (-not $SkipInstall) {
    Invoke-DagrAdb @('install', '-r', '-t', (Join-Path $SourceRoot 'app/build/outputs/apk/debug/app-debug.apk'))
    Invoke-DagrAdb @('install', '-r', '-t', (Join-Path $SourceRoot 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk'))
}
if (-not $SkipPayloadPush) {
    Invoke-DagrAdb @('shell', 'mkdir', '-p', '/data/local/tmp/dagr-rgb')
    Invoke-DagrAdb @('push', (Join-Path $AssetRoot 'dagr_rgb.onnx'), '/data/local/tmp/dagr-rgb/dagr_rgb.onnx')
    $fixtures = @($EventFixture, 'golden_event_dsec0', 'golden_event_singleton', 'dsec_replay_0', 'golden_rgb_dsec0') | Select-Object -Unique
    foreach ($fixture in $fixtures) {
        # Fixture names are local bundle names, not arbitrary remote shell paths.
        if ($fixture -notmatch '^[A-Za-z0-9_]+$') { throw "Invalid fixture name: $fixture" }
        if (-not (Test-Path -LiteralPath (Join-Path $AssetRoot "$fixture/manifest.json"))) {
            throw "Missing complete fixture: $fixture"
        }
        Invoke-DagrAdb @('push', (Join-Path $AssetRoot $fixture), '/data/local/tmp/dagr-rgb/')
    }
    Invoke-DagrAdb @('shell', 'run-as', 'com.example.handyevent', 'mkdir', '-p', 'files/dagr-rgb')
    Invoke-DagrAdb @('shell', 'run-as', 'com.example.handyevent', 'cp', '-R', '/data/local/tmp/dagr-rgb/.', 'files/dagr-rgb/')
}
Invoke-DagrAdb @('logcat', '-c')
$arguments = @('shell', 'am', 'instrument', '-w', '-r', '-e', 'class', $Classes,
    '-e', 'dagrEventFixture', $EventFixture, '-e', 'dagrRgbFixture', 'golden_rgb_dsec0',
    '-e', 'dagrRgbBackend', $RgbBackend,
    'com.example.handyevent.test/androidx.test.runner.AndroidJUnitRunner')
$output = & $AdbPath @adbTarget @arguments 2>&1
$instrumentExit = $LASTEXITCODE
$output | Tee-Object -FilePath (Join-Path $LogDirectory 'instrumentation.log')
& $AdbPath @adbTarget logcat -d -v threadtime 'System.out:I' 'TestRunner:I' 'AndroidRuntime:E' '*:S' |
    Set-Content -LiteralPath (Join-Path $LogDirectory 'logcat.txt') -Encoding utf8
$text = $output -join "`n"
if ($instrumentExit -ne 0 -or $text -notmatch 'OK \([1-9]\d* tests?\)' -or
    $text -notmatch 'INSTRUMENTATION_CODE: -1' -or $text -match 'FAILURES!!!|INSTRUMENTATION_FAILED') {
    throw "Android integration tests failed; inspect $LogDirectory"
}
Write-Output "Android integration tests passed. Evidence: $LogDirectory"
