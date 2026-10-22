param(
    [Parameter(Mandatory = $true)][string]$FixtureRoot,
    [string]$SourceRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$AdbPath = 'adb',
    [string]$LogDirectory
)
$ErrorActionPreference = 'Stop'
$SourceRoot = (Resolve-Path -LiteralPath $SourceRoot).Path
$FixtureRoot = (Resolve-Path -LiteralPath $FixtureRoot).Path
if (-not (Test-Path -LiteralPath (Join-Path $FixtureRoot 'manifest.json'))) {
    throw 'Generate the complete event-person reference fixture first'
}
function Invoke-PersonAdb([string[]]$Arguments) {
    & $AdbPath @Arguments
    if ($LASTEXITCODE -ne 0) { throw "adb $($Arguments[0]) failed" }
}
Invoke-PersonAdb @('install', '-r', '-t', (Join-Path $SourceRoot 'app/build/outputs/apk/debug/app-debug.apk'))
Invoke-PersonAdb @('install', '-r', '-t', (Join-Path $SourceRoot 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk'))
Invoke-PersonAdb @('shell', 'mkdir', '-p', '/data/local/tmp/event-person-fixture')
Invoke-PersonAdb @('push', (Join-Path $FixtureRoot '.'), '/data/local/tmp/event-person-fixture/')
Invoke-PersonAdb @('shell', 'run-as', 'com.example.handyevent', 'mkdir', '-p', 'files/event-person')
Invoke-PersonAdb @('shell', 'run-as', 'com.example.handyevent', 'cp', '-R',
    '/data/local/tmp/event-person-fixture/.', 'files/event-person/')
& (Join-Path $PSScriptRoot 'run_dagr_integration_device.ps1') -AssetRoot $FixtureRoot `
    -SourceRoot $SourceRoot -AdbPath $AdbPath -SkipInstall -SkipPayloadPush `
    -Classes 'com.example.handyevent.EventPersonDeviceTest' -LogDirectory $LogDirectory
if (-not $?) { throw 'Event-person instrumentation failed' }
