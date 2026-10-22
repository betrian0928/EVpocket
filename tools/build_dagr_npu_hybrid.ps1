param(
    [string]$BuildRoot = 'D:/BuildTemp/dagr0906',
    [string]$EvidenceSubdirectory = '.dagr-runs/npu-event-followup/build'
)
$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path $PSScriptRoot -Parent
$source = Join-Path $repositoryRoot 'tools/npu_event_gate0/DagrEventNpuHybridDeviceTest.kt'
$relative = 'app/src/androidTest/java/com/example/handyevent/DagrEventNpuHybridDeviceTest.kt'
$destination = Join-Path $BuildRoot $relative
if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing hybrid test: $source" }
Copy-Item -LiteralPath $source -Destination $destination
if ((Get-FileHash -LiteralPath $source).Hash -ne (Get-FileHash -LiteralPath $destination).Hash) {
    throw 'Hybrid test mirror mismatch'
}
$workRoot = Join-Path (Split-Path $repositoryRoot -Parent) 'work'
$env:JAVA_HOME = Join-Path $workRoot 'jdk21/jdk-21.0.10+7'
$env:GRADLE_USER_HOME = Join-Path $workRoot 'gradle-home'
$env:TEMP = 'D:/BuildTemp/ec07403-tmp'
$env:TMP = $env:TEMP
$env:JAVA_TOOL_OPTIONS = '-Djava.io.tmpdir=D:/BuildTemp/ec07403-tmp'
$gradle = Join-Path $env:GRADLE_USER_HOME 'wrapper/dists/gradle-9.4.1-bin/56ikwqv17gxd4lrtrdwx0msdb/gradle-9.4.1/bin/gradle.bat'
$evidence = Join-Path $repositoryRoot $EvidenceSubdirectory
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$log = Join-Path $evidence 'hybrid-gradle.log'
Push-Location $BuildRoot
try {
    & $gradle :app:assembleDebugAndroidTest --offline --console=plain *> $log
    $resultCode = $LASTEXITCODE
} finally { Pop-Location }
Get-Content -LiteralPath $log -Tail 50
if ($resultCode -ne 0) { exit $resultCode }
$builtApk = Join-Path $BuildRoot 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk'
$savedApk = Join-Path $evidence 'app-debug-androidTest-hybrid.apk'
Copy-Item -LiteralPath $builtApk -Destination $savedApk
Copy-Item -LiteralPath $source -Destination (Join-Path $evidence 'DagrEventNpuHybridDeviceTest.kt')
[ordered]@{
    createdAt = (Get-Date).ToString('o')
    buildRoot = $BuildRoot
    testSourceSha256 = (Get-FileHash -LiteralPath $source).Hash.ToLowerInvariant()
    testApk = $savedApk
    testApkSha256 = (Get-FileHash -LiteralPath $savedApk).Hash.ToLowerInvariant()
    applicationInstalled = $false
    instrumentationInstalled = $false
    methods = @('actualPool1ToStrictHtpLayer2AgainstVulkan', 'validateRawCase', 'vulkanTailReference')
    note = 'New instrumentation source only; no device action. Select an explicit test method.'
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $evidence 'hybrid-receipt.json') -Encoding utf8
