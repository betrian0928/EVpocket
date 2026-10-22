param([ValidatePattern('^[a-z0-9-]+$')][string]$Revision = 'v1')
$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path $PSScriptRoot -Parent
$buildRoot = 'D:/BuildTemp/dagr-pool-ahead-0909'
$workRoot = Join-Path (Split-Path $repositoryRoot -Parent) 'work'
$env:JAVA_HOME = Join-Path $workRoot 'jdk21/jdk-21.0.10+7'
$env:GRADLE_USER_HOME = Join-Path $workRoot 'gradle-home'
$env:TEMP = 'D:/BuildTemp/ec07403-tmp'
$env:TMP = $env:TEMP
$env:JAVA_TOOL_OPTIONS = '-Djava.io.tmpdir=D:/BuildTemp/ec07403-tmp'
$gradle = Join-Path $env:GRADLE_USER_HOME 'wrapper/dists/gradle-9.4.1-bin/56ikwqv17gxd4lrtrdwx0msdb/gradle-9.4.1/bin/gradle.bat'
$evidence = Join-Path $repositoryRoot ".dagr-runs/pool-ahead-study/builds/$Revision"
if (Test-Path -LiteralPath (Join-Path $evidence 'receipt.json')) { throw 'Preserve sealed build' }
if (-not (Test-Path -LiteralPath "$buildRoot/app/src/main/cpp/dagr_engine.cpp")) { throw 'Run prepare_build.py first' }
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$log = Join-Path $evidence 'build.log'
$sources = [ordered]@{}
foreach ($name in @('dagr_engine.cpp','dagr_pool_prepare_ahead.h','DagrEventPipeline.kt','DagrGraphNative.kt','DagrPoolPrepareAheadDeviceTest.kt','DagrPoolPrepareComboDeviceTest.kt','DagrAheadRawDeviceTest.kt')) {
    $sourcePath = Join-Path $repositoryRoot "tools/cpu_prepare_overlap/source/$name"
    $destination = if ($name.EndsWith('.cpp') -or $name.EndsWith('.h')) { "$buildRoot/app/src/main/cpp/$name" } elseif ($name.EndsWith('DeviceTest.kt')) { "$buildRoot/app/src/androidTest/java/com/example/handyevent/$name" } else { "$buildRoot/app/src/main/java/com/example/handyevent/$name" }
    Copy-Item -LiteralPath $sourcePath -Destination $destination
    $sources[$name] = (Get-FileHash -LiteralPath $sourcePath).Hash.ToLowerInvariant()
}
Push-Location $buildRoot
try {
    & $gradle ':app:assembleDebug' ':app:assembleDebugAndroidTest' '-PdagrRuntimeDebuggable=false' '--console=plain' '--offline' *> $log
    $resultCode = $LASTEXITCODE
} finally { Pop-Location }
Get-Content -LiteralPath $log -Tail 35
if ($resultCode -ne 0) { exit $resultCode }
$artifacts = [ordered]@{}
foreach ($kind in @('app','test')) {
    $relative = if ($kind -eq 'app') { 'app/build/outputs/apk/debug/app-debug.apk' } else { 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk' }
    $saved = Join-Path $evidence "$kind.apk"
    Copy-Item -LiteralPath (Join-Path $buildRoot $relative) -Destination $saved
    $artifacts[$kind] = [ordered]@{path=$saved;sha256=(Get-FileHash -LiteralPath $saved).Hash.ToLowerInvariant();bytes=(Get-Item -LiteralPath $saved).Length}
}
$receipt = [ordered]@{createdAt=(Get-Date).ToString('o');buildRoot=$buildRoot;debuggableRequested='false';nativeOptimization='O3';sources=$sources;artifacts=$artifacts;productionPerformanceAccepted=$false}
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $evidence 'receipt.json') -Encoding utf8
$receipt | ConvertTo-Json -Depth 6
