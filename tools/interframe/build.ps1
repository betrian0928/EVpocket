param([string]$BuildRoot='E:/BuildTemp/handyevent-interframe-0909-01a07ea2', [switch]$UnitTests)
$ErrorActionPreference='Stop'
if (!(Test-Path -LiteralPath (Join-Path $BuildRoot 'interframe-source-manifest.json'))) { throw 'Not an isolated interframe build' }
$repositoryRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$workRoot=Join-Path (Split-Path $repositoryRoot -Parent) 'work'
$env:JAVA_HOME=Join-Path $workRoot 'jdk21/jdk-21.0.10+7'
$env:GRADLE_USER_HOME=Join-Path $workRoot 'gradle-home'
$env:TEMP=Join-Path $BuildRoot 'tmp'
$env:TMP=$env:TEMP
New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
$env:JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=$($env:TEMP)"
$gradle=Join-Path $env:GRADLE_USER_HOME 'wrapper/dists/gradle-9.4.1-bin/56ikwqv17gxd4lrtrdwx0msdb/gradle-9.4.1/bin/gradle.bat'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'DagrInterframeSession.kt') -Destination (Join-Path $BuildRoot 'app/src/main/java/com/example/handyevent/DagrInterframeSession.kt')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'DagrInterframeDeviceTest.kt') -Destination (Join-Path $BuildRoot 'app/src/androidTest/java/com/example/handyevent/DagrInterframeDeviceTest.kt')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'DagrInterframeLiveDeviceTest.kt') -Destination (Join-Path $BuildRoot 'app/src/androidTest/java/com/example/handyevent/DagrInterframeLiveDeviceTest.kt')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'DagrLiveInterframeTest.kt') -Destination (Join-Path $BuildRoot 'app/src/test/java/com/example/handyevent/DagrLiveInterframeTest.kt')
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'DagrLiveRgbPrefetchTest.kt') -Destination (Join-Path $BuildRoot 'app/src/test/java/com/example/handyevent/DagrLiveRgbPrefetchTest.kt')
$log=Join-Path $BuildRoot 'interframe-build.log'
Push-Location $BuildRoot
try {
    if ($UnitTests) {
        & $gradle :app:testDebugUnitTest --tests 'com.example.handyevent.DagrLive*' --offline --no-daemon --max-workers=2 --console=plain *> $log
    } else {
        & $gradle :app:assembleDebug :app:assembleDebugAndroidTest --offline --no-daemon --max-workers=2 --console=plain *> $log
    }
    $result=$LASTEXITCODE
} finally { Pop-Location }
Get-Content -LiteralPath $log -Tail 50
exit $result
