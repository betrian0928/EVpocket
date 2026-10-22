param([ValidateSet('true','false')][string]$Debuggable = 'true', [ValidatePattern('^[a-z0-9-]+$')][string]$Revision = 'v2', [switch]$AllowNetwork)
$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path $PSScriptRoot -Parent
$buildRoot = 'D:/BuildTemp/dagr-runtime-0908'
$workRoot = Join-Path (Split-Path $repositoryRoot -Parent) 'work'
$env:JAVA_HOME = Join-Path $workRoot 'jdk21/jdk-21.0.10+7'
$env:GRADLE_USER_HOME = Join-Path $workRoot 'gradle-home'
$env:TEMP = 'D:/BuildTemp/ec07403-tmp'
$env:TMP = $env:TEMP
$env:JAVA_TOOL_OPTIONS = '-Djava.io.tmpdir=D:/BuildTemp/ec07403-tmp'
$gradle = Join-Path $env:GRADLE_USER_HOME 'wrapper/dists/gradle-9.4.1-bin/56ikwqv17gxd4lrtrdwx0msdb/gradle-9.4.1/bin/gradle.bat'
$label = if ($Debuggable -eq 'true') { 'debuggable' } else { 'nondebuggable' }
$evidence = Join-Path $repositoryRoot ".dagr-runs/runtime-mode-study/builds/$label-$Revision"
if (Test-Path -LiteralPath (Join-Path $evidence 'receipt.json')) { throw 'Preserve the already sealed build' }
New-Item -ItemType Directory -Path $evidence -Force | Out-Null
$log = Join-Path $evidence 'build.log'
$testSource = Join-Path $repositoryRoot 'tools/runtime_benchmark/DagrRuntimeModeDeviceTest.kt'
Copy-Item -LiteralPath $testSource -Destination (Join-Path $buildRoot 'app/src/androidTest/java/com/example/handyevent/DagrRuntimeModeDeviceTest.kt')
Push-Location $buildRoot
try {
    $buildArguments = @(':app:assembleDebug', ':app:assembleDebugAndroidTest', "-PdagrRuntimeDebuggable=$Debuggable", '--console=plain')
    if (-not $AllowNetwork) { $buildArguments += '--offline' }
    & $gradle @buildArguments *> $log
    $resultCode = $LASTEXITCODE
} finally { Pop-Location }
Get-Content -LiteralPath $log -Tail 40
if ($resultCode -ne 0) { exit $resultCode }
$artifacts = [ordered]@{}
foreach ($kind in @('app','test')) {
    $relative = if ($kind -eq 'app') { 'app/build/outputs/apk/debug/app-debug.apk' } else { 'app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk' }
    $saved = Join-Path $evidence "$kind.apk"
    Copy-Item -LiteralPath (Join-Path $buildRoot $relative) -Destination $saved
    $artifacts[$kind] = [ordered]@{ path = $saved; sha256 = (Get-FileHash -LiteralPath $saved).Hash.ToLowerInvariant(); bytes=(Get-Item -LiteralPath $saved).Length }
}
$receipt = [ordered]@{ createdAt=(Get-Date).ToString('o'); buildRoot=$buildRoot; debuggableRequested=$Debuggable; nativeOptimization='O3'; minifyEnabled=$false; testSourceSha256=(Get-FileHash -LiteralPath $testSource).Hash.ToLowerInvariant(); artifacts=$artifacts; deviceInstalled=$false }
$receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $evidence 'receipt.json') -Encoding utf8
$receipt | ConvertTo-Json -Depth 6
