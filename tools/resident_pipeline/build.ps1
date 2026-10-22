param([Parameter(Mandatory=$true)][string]$BuildRoot, [switch]$NativeOnly)
$ErrorActionPreference='Stop'
$residentRoot=(Resolve-Path -LiteralPath $BuildRoot).Path
if (!(Test-Path -LiteralPath (Join-Path $residentRoot 'resident-source.json'))) { throw 'Not an applied resident build' }
$repositoryRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$workRoot=Join-Path (Split-Path $repositoryRoot -Parent) 'work'
$env:JAVA_HOME=Join-Path $workRoot 'jdk21/jdk-21.0.10+7'
$env:GRADLE_USER_HOME=Join-Path $workRoot 'gradle-home'
$gradle=Join-Path $env:GRADLE_USER_HOME 'wrapper/dists/gradle-9.4.1-bin/56ikwqv17gxd4lrtrdwx0msdb/gradle-9.4.1/bin/gradle.bat'
# ndk-build requires a short path without whitespace. Own one unused temporary
# drive mapping to this verified build root; never replace a preexisting drive.
$residentDrive='R:'
if (Test-Path ($residentDrive+'/')) { throw 'R: already exists; refusing to replace it' }
& subst $residentDrive $residentRoot
if ($LASTEXITCODE -ne 0) { throw 'Could not create build-only path alias' }
$log=Join-Path $residentRoot 'resident-build.log'
try {
    $env:TEMP='R:/tmp';$env:TMP=$env:TEMP
    New-Item -ItemType Directory -Path $env:TEMP -Force | Out-Null
    $env:JAVA_TOOL_OPTIONS='-Djava.io.tmpdir=R:/tmp'
    Push-Location 'R:/'
    try {
        if($NativeOnly) {
            & $gradle :app:externalNativeBuildDebug :app:compileDebugShaders --offline --no-daemon --max-workers=2 --console=plain *> $log
        } else {
            & $gradle :app:assembleDebug :app:assembleDebugAndroidTest --offline --no-daemon --max-workers=2 --console=plain *> $log
        }
        $residentExit=$LASTEXITCODE
    } finally { Pop-Location }
} finally { & subst $residentDrive /D }
Get-Content -LiteralPath $log -Tail 65
exit $residentExit
