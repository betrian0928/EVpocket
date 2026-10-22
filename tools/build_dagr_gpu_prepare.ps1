param([ValidatePattern('^[a-z0-9-]+$')][string]$Label = 'sept08-gpu-block1-prepare-v1')
$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path $PSScriptRoot -Parent
$buildRoot = 'D:/BuildTemp/dagr0906'
$source = Join-Path $repositoryRoot '.dagr-runs/cpu-gpu-0906/app/src'
Copy-Item -Path (Join-Path $source '*') -Destination (Join-Path $buildRoot 'app/src') -Recurse -Force
$workRoot = Join-Path (Split-Path $repositoryRoot -Parent) 'work'
$env:JAVA_HOME = Join-Path $workRoot 'jdk21/jdk-21.0.10+7'
$env:GRADLE_USER_HOME = Join-Path $workRoot 'gradle-home'
$env:TEMP = 'D:/BuildTemp/ec07403-tmp'
$env:TMP = $env:TEMP
$env:JAVA_TOOL_OPTIONS = '-Djava.io.tmpdir=D:/BuildTemp/ec07403-tmp'
$gradle = Join-Path $env:GRADLE_USER_HOME 'wrapper/dists/gradle-9.4.1-bin/56ikwqv17gxd4lrtrdwx0msdb/gradle-9.4.1/bin/gradle.bat'
$relativeLog = ".dagr-runs/gpu-prepare-study/$Label-build.log"
$log = Join-Path $repositoryRoot $relativeLog
New-Item -ItemType Directory -Path (Split-Path $log -Parent) -Force | Out-Null
Push-Location $buildRoot
try {
    & $gradle :app:assembleDebug :app:assembleDebugAndroidTest --offline --console=plain *> $log
    $resultCode = $LASTEXITCODE
} finally { Pop-Location }
Get-Content -LiteralPath $log -Tail 30
if ($resultCode -ne 0) { exit $resultCode }
& 'python' (Join-Path $repositoryRoot 'tools/seal_dagr_gpu_study.py') --label $Label --build-log $relativeLog
exit $LASTEXITCODE
