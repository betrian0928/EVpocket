param(
    [string]$BuildRoot = 'D:/BuildTemp/dagr0906'
)
$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path $PSScriptRoot -Parent
$source = Join-Path $repositoryRoot 'tools/npu_event_gate0/DagrEventNpuGate0DeviceTest.kt'
$relative = 'app/src/androidTest/java/com/example/handyevent/DagrEventNpuGate0DeviceTest.kt'
$destination = Join-Path $BuildRoot $relative
if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing Gate0 test: $source" }
Copy-Item -LiteralPath $source -Destination $destination
if ((Get-FileHash -LiteralPath $source).Hash -ne (Get-FileHash -LiteralPath $destination).Hash) {
    throw 'Gate0 test mirror mismatch'
}
$workRoot = Join-Path (Split-Path $repositoryRoot -Parent) 'work'
$env:JAVA_HOME = Join-Path $workRoot 'jdk21/jdk-21.0.10+7'
$env:GRADLE_USER_HOME = Join-Path $workRoot 'gradle-home'
$env:TEMP = 'D:/BuildTemp/ec07403-tmp'
$env:TMP = $env:TEMP
$env:JAVA_TOOL_OPTIONS = '-Djava.io.tmpdir=D:/BuildTemp/ec07403-tmp'
$gradle = Join-Path $env:GRADLE_USER_HOME 'wrapper/dists/gradle-9.4.1-bin/56ikwqv17gxd4lrtrdwx0msdb/gradle-9.4.1/bin/gradle.bat'
$evidence = Join-Path $repositoryRoot 'docs/experiments/assets/2026-09-08-npu-event-gate0/build'
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$log = Join-Path $evidence 'gradle.log'
Push-Location $BuildRoot
try {
    & $gradle :app:assembleDebugAndroidTest --offline --console=plain *> $log
    $resultCode = $LASTEXITCODE
} finally { Pop-Location }
Get-Content -LiteralPath $log -Tail 45
if ($resultCode -ne 0) { exit $resultCode }
$testApk = Join-Path $BuildRoot 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk'
[ordered]@{
    createdAt = (Get-Date).ToString('o')
    buildRoot = $BuildRoot
    testSourceSha256 = (Get-FileHash -LiteralPath $source).Hash.ToLowerInvariant()
    testApk = $testApk
    testApkSha256 = (Get-FileHash -LiteralPath $testApk).Hash.ToLowerInvariant()
    applicationInstalled = $false
    note = 'New instrumentation test only; production source and installed APK unchanged.'
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $evidence 'receipt.json') -Encoding utf8
