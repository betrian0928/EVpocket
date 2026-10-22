<#
.SYNOPSIS
Prints or runs the explicit SSLA-lite S24 benchmark matrix.

.DESCRIPTION
Without -ConfirmRun this script is a dry preview: it prints every build, ADB,
instrumentation, and pull command and performs no device mutation. Re-run the
same command with -ConfirmRun only after reviewing the exact matrix.

This v4 runner separates stream-start, settling, and formal measurement phases.
The removed v3 parameters -DurationSeconds and -QueueCapacity are intentionally
not accepted. Use -MeasurementSeconds and the time-normalized -QueueBufferUs.

.EXAMPLE
.\tools\run_ssla_lite_benchmark.ps1 -DeviceSerial R3XXXXXXXXX

.EXAMPLE
.\tools\run_ssla_lite_benchmark.ps1 -DeviceSerial R3XXXXXXXXX `
    -RawPath .\recordings\events.raw -StreamStartSeconds 1 `
    -SettlingSeconds 9 -MeasurementSeconds 60 -QueueBufferUs 160000 `
    -OutputDirectory .\benchmark-results -RunSmokeFirst -ConfirmRun
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$DeviceSerial,

    [string]$RawPath,

    # Bounds mirror SslaLiteBenchmarkProtocol exactly. A looser range here only moves the
    # rejection from this script to an already-installed APK on the device.
    [ValidateRange(1, 60)]
    [int]$StreamStartSeconds = 1,

    [ValidateRange(0, 300)]
    [int]$SettlingSeconds = 9,

    [ValidateRange(1, 1800)]
    [int]$MeasurementSeconds = 60,

    [ValidateRange(30, 900)]
    [int]$InstrumentationGraceSeconds = 180,

    [ValidateRange(1, 3600)]
    [int]$TopK = 64,

    [ValidateRange(1, 20480000)]
    [long]$QueueBufferUs = 160000,

    # Zero resolves independently to each selected cell's micro-batch period.
    [int]$DeadlineUs = 0,

    [ValidateSet("stream-start", "steady-state", "both")]
    [string]$RequiredGate = "both",

    [ValidateSet(0, 500, 1000, 2000, 5000)]
    [int]$OnlyMicroBatchUs = 0,

    [string]$OnlyRateMev,

    [ValidateRange(0, 3600)]
    [int]$SyntheticOracleActiveTiles = 0,

    [string[]]$SkipCell = @(),

    [string]$OutputDirectory = (Join-Path (Get-Location) "ssla-lite-results-v4"),

    [string]$JavaHome,

    [switch]$RunSmokeFirst,

    [switch]$SkipBuild,

    [switch]$StabilizeDevice,

    [switch]$ContinueAfterCellFailure,

    [switch]$ConfirmRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if ($DeadlineUs -ne 0 -and ($DeadlineUs -lt 100 -or $DeadlineUs -gt 100000)) {
    throw "-DeadlineUs must be 0 (resolve per cell) or in 100..100000 us"
}
if (($StreamStartSeconds + $SettlingSeconds + $MeasurementSeconds) -gt 1800) {
    throw ("-StreamStartSeconds + -SettlingSeconds + -MeasurementSeconds must not exceed " +
        "1800 s; got $StreamStartSeconds + $SettlingSeconds + $MeasurementSeconds")
}

$packageName = "com.example.handyevent"
$testPackageName = "$packageName.test"
$testComponent = "$testPackageName/androidx.test.runner.AndroidJUnitRunner"
$testMethod = "$packageName.SslaLiteDeviceBenchmarkTest#sustainedBenchmark"
$smokeMethod = "$packageName.SslaLiteDeviceBenchmarkTest#vulkanSmoke"
$microBatchValuesUs = @(500, 1000, 2000, 5000)
$rateValuesMev = @("0.225", "0.27", "0.5", "1", "2")
$knownCellKeys = @(
    foreach ($knownMicroBatchUs in $microBatchValuesUs) {
        foreach ($knownRateMev in $rateValuesMev) {
            "${knownMicroBatchUs}:${knownRateMev}"
        }
    }
)
foreach ($skipCellKey in $SkipCell) {
    if ($knownCellKeys -notcontains $skipCellKey) {
        throw "Unknown -SkipCell '$skipCellKey'. Expected one of: $($knownCellKeys -join ', ')"
    }
}
if ($OnlyRateMev -and $rateValuesMev -notcontains $OnlyRateMev) {
    throw "Unknown -OnlyRateMev '$OnlyRateMev'. Expected one of: $($rateValuesMev -join ', ')"
}
# SslaLiteBenchmarkProtocol.MAX_QUEUE_CAPACITY_PACKETS. Defined once: two literals here
# would drift apart the moment the protocol changes.
$maxQueueCapacityPackets = 4096
$selectedMicroBatchValuesUs = @(
    $microBatchValuesUs | Where-Object { $OnlyMicroBatchUs -eq 0 -or $_ -eq $OnlyMicroBatchUs }
)
foreach ($candidateMicroBatchUs in $selectedMicroBatchValuesUs) {
    # queueCapacityPackets = ceil(queueBufferUs / microBatchUs); the protocol caps it at 4096.
    # The smallest selected period is the worst case, so every cell is checked here.
    $candidateQueuePackets = [math]::Ceiling($QueueBufferUs / $candidateMicroBatchUs)
    if ($candidateQueuePackets -gt $maxQueueCapacityPackets) {
        throw ("-QueueBufferUs $QueueBufferUs resolves to $candidateQueuePackets packets at " +
            "microBatchUs=$candidateMicroBatchUs; the protocol allows at most " +
            "$maxQueueCapacityPackets")
    }
}
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$gradleWrapper = Join-Path $repositoryRoot "gradlew.bat"
$resolvedOutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
$remoteFilesDirectory = "/sdcard/Android/data/$packageName/files"
$remoteBenchmarkDirectory = "$remoteFilesDirectory/benchmarks"
$remoteRawPath = $null
$localRawPath = $null
$resolvedJavaHome = $null
$adbCommand = $null
$protocolDurationSeconds = $StreamStartSeconds + $SettlingSeconds + $MeasurementSeconds
$instrumentationTimeoutSeconds = $protocolDurationSeconds + $InstrumentationGraceSeconds
$cellFailures = @()

if (-not (Test-Path -LiteralPath $gradleWrapper -PathType Leaf)) {
    throw "Gradle wrapper was not found at $gradleWrapper"
}
if ($RawPath) {
    if ($SyntheticOracleActiveTiles -gt 0) {
        throw "-RawPath and -SyntheticOracleActiveTiles are mutually exclusive"
    }
    $localRawPath = (Resolve-Path -LiteralPath $RawPath -ErrorAction Stop).Path
    $remoteRawPath = "$remoteFilesDirectory/bench-input/events.raw"
}

$adbLookup = Get-Command adb -ErrorAction SilentlyContinue
if ($adbLookup) {
    $adbCommand = $adbLookup.Source
} else {
    $sdkCandidates = @($env:ANDROID_SDK_ROOT, $env:ANDROID_HOME)
    if ($env:LOCALAPPDATA) {
        $sdkCandidates += (Join-Path $env:LOCALAPPDATA "Android\Sdk")
    }
    $localProperties = Join-Path $repositoryRoot "local.properties"
    if (Test-Path -LiteralPath $localProperties -PathType Leaf) {
        $sdkLine = Get-Content -LiteralPath $localProperties |
            Where-Object { $_ -match '^sdk\.dir=' } |
            Select-Object -First 1
        if ($sdkLine) {
            $encodedSdk = $sdkLine.Substring($sdkLine.IndexOf('=') + 1).Trim()
            $sdkCandidates += $encodedSdk.Replace('\:', ':').Replace('\\', '\')
        }
    }
    foreach ($sdkCandidate in $sdkCandidates) {
        if (-not $sdkCandidate) { continue }
        $candidateAdb = Join-Path $sdkCandidate "platform-tools\adb.exe"
        if (Test-Path -LiteralPath $candidateAdb -PathType Leaf) {
            $adbCommand = $candidateAdb
            break
        }
    }
}
if (-not $adbCommand) {
    throw "adb was not found in PATH, ANDROID_SDK_ROOT, ANDROID_HOME, or local.properties"
}

if (-not $SkipBuild) {
    $javaCandidates = @($JavaHome, $env:JAVA_HOME, $env:STUDIO_JDK)
    if ($env:USERPROFILE) {
        $userJdks = Join-Path $env:USERPROFILE ".jdks"
        if (Test-Path -LiteralPath $userJdks -PathType Container) {
            $javaCandidates += Get-ChildItem -LiteralPath $userJdks -Directory |
                Sort-Object LastWriteTime -Descending |
                Select-Object -ExpandProperty FullName
        }
    }
    foreach ($javaCandidate in $javaCandidates) {
        if (-not $javaCandidate) { continue }
        if (Test-Path -LiteralPath (Join-Path $javaCandidate "bin\java.exe") -PathType Leaf) {
            $resolvedJavaHome = [System.IO.Path]::GetFullPath($javaCandidate)
            break
        }
    }
    if (-not $resolvedJavaHome) {
        throw "A JDK was not found. Pass -JavaHome or set JAVA_HOME/STUDIO_JDK."
    }
}

function Format-Argument {
    param([string]$Value)
    if ($Value -match '[\s"]') {
        return '"' + ($Value -replace '"', '\"') + '"'
    }
    return $Value
}

function Format-CommandLine {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    $parts = @((Format-Argument $Executable))
    $parts += $Arguments | ForEach-Object { Format-Argument $_ }
    return ($parts -join " ")
}

function Show-Command {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    Write-Host ("COMMAND> " + (Format-CommandLine $Executable $Arguments)) -ForegroundColor Cyan
}

function Invoke-NativeCommand {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )

    # Windows PowerShell 5.1 can leave $LASTEXITCODE undefined for adb.exe when
    # StrictMode is enabled. Process.ExitCode is stable across Windows PowerShell
    # and PowerShell 7, and asynchronous reads avoid blocking on a full pipe.
    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $extension = [System.IO.Path]::GetExtension($Executable)
    if ($extension -ieq ".bat" -or $extension -ieq ".cmd") {
        if ([string]::IsNullOrWhiteSpace($env:ComSpec)) {
            throw "ComSpec is not set, so the batch command cannot be launched: $Executable"
        }
        $startInfo.FileName = $env:ComSpec
        $startInfo.Arguments = '/d /s /c "' + (Format-CommandLine $Executable $Arguments) + '"'
    } else {
        $startInfo.FileName = $Executable
        $startInfo.Arguments = (($Arguments | ForEach-Object { Format-Argument $_ }) -join " ")
    }
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $startInfo
    try {
        $process.Start() | Out-Null
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $stdout = $stdoutTask.GetAwaiter().GetResult()
        $stderr = $stderrTask.GetAwaiter().GetResult()
        if ($stdout) {
            ($stdout -split "`r?`n") | Where-Object { $_ -ne "" } | ForEach-Object { Write-Host $_ }
        }
        if ($stderr) {
            ($stderr -split "`r?`n") | Where-Object { $_ -ne "" } | ForEach-Object { Write-Host $_ }
        }
        return $process.ExitCode
    } finally {
        $process.Dispose()
    }
}

function Invoke-NativeCapture {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )

    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $Executable
    $startInfo.Arguments = (($Arguments | ForEach-Object { Format-Argument $_ }) -join " ")
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $startInfo
    try {
        $process.Start() | Out-Null
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        return [PSCustomObject]@{
            ExitCode = $process.ExitCode
            Output = $stdoutTask.GetAwaiter().GetResult()
            Error = $stderrTask.GetAwaiter().GetResult()
        }
    } finally {
        $process.Dispose()
    }
}

function Invoke-CheckedCommand {
    param(
        [string]$Executable,
        [string[]]$Arguments
    )
    Show-Command $Executable $Arguments
    if (-not $ConfirmRun) {
        return
    }
    $exitCode = Invoke-NativeCommand $Executable $Arguments
    if ($exitCode -ne 0) {
        throw "Command failed with exit code $exitCode"
    }
}

function Stop-BenchmarkProcesses {
    foreach ($processPackage in @($testPackageName, $packageName)) {
        $stopArguments = @("-s", $DeviceSerial, "shell", "am", "force-stop", $processPackage)
        Show-Command $adbCommand $stopArguments
        $exitCode = Invoke-NativeCommand $adbCommand $stopArguments
        if ($exitCode -ne 0) {
            Write-Warning "Could not force-stop $processPackage after instrumentation failure."
        }
    }
}

function Invoke-InstrumentationWithTimeout {
    param(
        [string[]]$Arguments,
        [int]$TimeoutSeconds
    )

    Show-Command $adbCommand $Arguments
    Write-Host "HOST TIMEOUT> $TimeoutSeconds seconds, then force-stop $testPackageName and $packageName" -ForegroundColor Yellow
    if (-not $ConfirmRun) {
        return $null
    }

    $startInfo = New-Object System.Diagnostics.ProcessStartInfo
    $startInfo.FileName = $adbCommand
    $startInfo.Arguments = (($Arguments | ForEach-Object { Format-Argument $_ }) -join " ")
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true

    $process = New-Object System.Diagnostics.Process
    $process.StartInfo = $startInfo
    try {
        $process.Start() | Out-Null
        # Read both streams asynchronously so a verbose instrumentation run cannot deadlock on a
        # full host pipe while the timeout clock is running.
        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $completed = $process.WaitForExit($TimeoutSeconds * 1000)
        if (-not $completed) {
            try { $process.Kill() } catch { Write-Warning "Could not terminate the timed-out adb host process." }
            try { $process.WaitForExit() } catch { }
            Stop-BenchmarkProcesses
            throw "Instrumentation exceeded host timeout of $TimeoutSeconds seconds; test and app packages were force-stopped."
        }
        $process.WaitForExit()
        $stdout = $stdoutTask.GetAwaiter().GetResult()
        $stderr = $stderrTask.GetAwaiter().GetResult()
        $output = @()
        if ($stdout) { $output += ($stdout -split "`r?`n") | Where-Object { $_ -ne "" } }
        if ($stderr) { $output += ($stderr -split "`r?`n") | Where-Object { $_ -ne "" } }
        $output | ForEach-Object { Write-Host $_ }
        return [PSCustomObject]@{
            ExitCode = $process.ExitCode
            Output = $output
        }
    } finally {
        $process.Dispose()
    }
}

Write-Host "SSLA-lite benchmark matrix:" -ForegroundColor Yellow
Write-Host "  device serial: $DeviceSerial"
Write-Host "  micro-batches (us): $($microBatchValuesUs -join ', ')"
Write-Host "  rates (MEv/s): $($rateValuesMev -join ', ')"
Write-Host "  stream-start phase: $StreamStartSeconds seconds"
Write-Host "  settling phase: $SettlingSeconds seconds"
Write-Host "  formal measurement phase: $MeasurementSeconds seconds"
Write-Host "  protocol duration: $protocolDurationSeconds seconds"
Write-Host "  required gate: $RequiredGate"
Write-Host "  deadline: $(if ($DeadlineUs -eq 0) { 'resolve to each micro-batch period' } else { "$DeadlineUs us" })"
Write-Host "  formal instrumentation timeout: $protocolDurationSeconds + $InstrumentationGraceSeconds grace = $instrumentationTimeoutSeconds seconds"
Write-Host "  top-K: $TopK"
Write-Host "  queue buffer: $QueueBufferUs us"
Write-Host "  micro-batch filter: $(if ($OnlyMicroBatchUs -eq 0) { 'all' } else { "$OnlyMicroBatchUs us only" })"
Write-Host "  rate filter: $(if ($OnlyRateMev) { "$OnlyRateMev MEv/s only" } else { 'all' })"
Write-Host "  synthetic oracle active tiles: $(if ($SyntheticOracleActiveTiles -gt 0) { $SyntheticOracleActiveTiles } else { 'disabled' })"
Write-Host "  skipped cells: $(if ($SkipCell.Count -gt 0) { $SkipCell -join ', ' } else { 'none' })"
Write-Host "  continue after cell failure: $ContinueAfterCellFailure"
Write-Host "  reversible device stabilization: $StabilizeDevice"
Write-Host "  RAW spatial source: $(if ($localRawPath) { $localRawPath } else { 'deterministic synthetic' })"
Write-Host "  local output: $resolvedOutputDirectory"
if ($resolvedJavaHome) { Write-Host "  JAVA_HOME for Gradle: $resolvedJavaHome" }
Write-Host "  adb: $adbCommand"
Write-Host "  mode: $(if ($ConfirmRun) { 'EXECUTE' } else { 'PREVIEW ONLY' })" -ForegroundColor Yellow
if ($localRawPath) {
    Write-Host "WARNING: RAW mode uses spatial samples only and applies uniform retiming." -ForegroundColor Red
    Write-Host "It does not preserve or benchmark original RAW burst/gap timing." -ForegroundColor Red
}

Push-Location $repositoryRoot
$previousAndroidSerial = $env:ANDROID_SERIAL
$previousJavaHome = $env:JAVA_HOME
$previousStayOnSetting = $null
$mainWasIdleWhitelisted = $false
$testWasIdleWhitelisted = $false
$mainIdleWhitelistAdded = $false
$testIdleWhitelistAdded = $false
$deviceStabilizationActive = $false
try {
    $env:ANDROID_SERIAL = $DeviceSerial
    if ($resolvedJavaHome) { $env:JAVA_HOME = $resolvedJavaHome }

    if (-not $SkipBuild) {
        Invoke-CheckedCommand $gradleWrapper @(
            ":app:installDebug",
            ":app:installDebugAndroidTest",
            "--console=plain"
        )
    }

    if ($StabilizeDevice) {
        if (-not $ConfirmRun) {
            Show-Command $adbCommand @("-s", $DeviceSerial, "shell", "settings", "get", "global", "stay_on_while_plugged_in")
            Show-Command $adbCommand @("-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist")
            Show-Command $adbCommand @("-s", $DeviceSerial, "shell", "svc", "power", "stayon", "usb")
            Show-Command $adbCommand @("-s", $DeviceSerial, "shell", "input", "keyevent", "224")
            Show-Command $adbCommand @("-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist", "+$packageName")
            Show-Command $adbCommand @("-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist", "+$testPackageName")
        } else {
            $stayOnResult = Invoke-NativeCapture $adbCommand @(
                "-s", $DeviceSerial, "shell", "settings", "get", "global", "stay_on_while_plugged_in"
            )
            if ($stayOnResult.ExitCode -ne 0) {
                throw "Could not read stay_on_while_plugged_in: $($stayOnResult.Error)"
            }
            $previousStayOnSetting = $stayOnResult.Output.Trim()
            $whitelistResult = Invoke-NativeCapture $adbCommand @(
                "-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist"
            )
            if ($whitelistResult.ExitCode -ne 0) {
                throw "Could not read the device-idle whitelist: $($whitelistResult.Error)"
            }
            $mainWasIdleWhitelisted = $whitelistResult.Output -match `
                "(?m)^user,$([regex]::Escape($packageName)),"
            $testWasIdleWhitelisted = $whitelistResult.Output -match `
                "(?m)^user,$([regex]::Escape($testPackageName)),"
            $deviceStabilizationActive = $true

            Invoke-CheckedCommand $adbCommand @(
                "-s", $DeviceSerial, "shell", "svc", "power", "stayon", "usb"
            )
            Invoke-CheckedCommand $adbCommand @(
                "-s", $DeviceSerial, "shell", "input", "keyevent", "224"
            )
            if (-not $mainWasIdleWhitelisted) {
                # Mark before the command so finally still attempts restoration if adb reports
                # an error after the package was already added.
                $mainIdleWhitelistAdded = $true
                Invoke-CheckedCommand $adbCommand @(
                    "-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist", "+$packageName"
                )
            }
            if (-not $testWasIdleWhitelisted) {
                $testIdleWhitelistAdded = $true
                Invoke-CheckedCommand $adbCommand @(
                    "-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist", "+$testPackageName"
                )
            }
            $verifiedWhitelist = Invoke-NativeCapture $adbCommand @(
                "-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist"
            )
            if ($verifiedWhitelist.ExitCode -ne 0) {
                throw "Could not verify the device-idle whitelist: $($verifiedWhitelist.Error)"
            }
            if ($verifiedWhitelist.Output -notmatch "(?m)^user,$([regex]::Escape($packageName)),") {
                throw "The main package was not present in the device-idle whitelist after setup."
            }
            if ($verifiedWhitelist.Output -notmatch "(?m)^user,$([regex]::Escape($testPackageName)),") {
                throw "The test package was not present in the device-idle whitelist after setup."
            }
        }
    }

    if ($localRawPath) {
        Invoke-CheckedCommand $adbCommand @(
            "-s", $DeviceSerial,
            "shell", "mkdir", "-p", "$remoteFilesDirectory/bench-input"
        )
        Invoke-CheckedCommand $adbCommand @(
            "-s", $DeviceSerial,
            "push", $localRawPath, $remoteRawPath
        )
    }

    if ($RunSmokeFirst) {
        $smokeArguments = @(
            "-s", $DeviceSerial,
            "shell", "am", "instrument", "-w", "-r",
            "-e", "class", $smokeMethod,
            "-e", "runSslaVulkanSmoke", "true",
            $testComponent
        )
        $smokeResult = Invoke-InstrumentationWithTimeout `
            -Arguments $smokeArguments `
            -TimeoutSeconds 60
        if ($ConfirmRun) {
            $smokeFailedText = ($smokeResult.Output -join "`n") -match `
                'FAILURES!!!|INSTRUMENTATION_FAILED|Process crashed|shortMsg=Process crashed'
            if ($smokeResult.ExitCode -ne 0 -or $smokeFailedText) {
                Stop-BenchmarkProcesses
                throw "SSLA-lite Vulkan smoke test failed. The formal matrix was not started."
            }
        }
    }

    $matrixStamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ")
    foreach ($microBatchUs in $microBatchValuesUs) {
        if ($OnlyMicroBatchUs -ne 0 -and $microBatchUs -ne $OnlyMicroBatchUs) {
            continue
        }
        foreach ($rateMev in $rateValuesMev) {
            if ($OnlyRateMev -and $rateMev -ne $OnlyRateMev) {
                continue
            }
            $cellKey = "${microBatchUs}:${rateMev}"
            if ($SkipCell -contains $cellKey) {
                Write-Host "SKIP> microBatchUs=$microBatchUs rateMev=$rateMev" -ForegroundColor Yellow
                continue
            }
            $resolvedDeadlineUs = if ($DeadlineUs -eq 0) { $microBatchUs } else { $DeadlineUs }
            $effectiveQueueCapacity = [long][Math]::Ceiling(
                $QueueBufferUs / [double]$microBatchUs
            )
            if ($effectiveQueueCapacity -gt $maxQueueCapacityPackets) {
                # Unparenthesised `throw "a" + "b"` is fragile; every other throw here wraps.
                throw ("Queue buffer resolves to $effectiveQueueCapacity packets for " +
                    "microBatchUs=$microBatchUs; the supported maximum is " +
                    "$maxQueueCapacityPackets")
            }
            Write-Host (
                "CELL> microBatchUs=$microBatchUs deadlineUs=$resolvedDeadlineUs " +
                "rateMev=$rateMev queueCapacityPackets=$effectiveQueueCapacity"
            ) -ForegroundColor Yellow
            $rateSlug = $rateMev.Replace(".", "p")
            $sourceSlug = if ($SyntheticOracleActiveTiles -gt 0) {
                "oa$SyntheticOracleActiveTiles"
            } elseif ($remoteRawPath) {
                "raw"
            } else {
                "syn"
            }
            $outputName = "ssla_v4_mb${microBatchUs}_dl${resolvedDeadlineUs}_" +
                "r${rateSlug}_k${TopK}_q${QueueBufferUs}_s${StreamStartSeconds}_" +
                "t${SettlingSeconds}_m${MeasurementSeconds}_g${RequiredGate}_" +
                "${sourceSlug}_${matrixStamp}"
            if ($outputName.Length -gt 120) {
                throw "Generated output name exceeds the instrumentation limit: $outputName"
            }
            $instrumentArguments = @(
                "-s", $DeviceSerial,
                "shell", "am", "instrument", "-w", "-r",
                "-e", "class", $testMethod,
                "-e", "runSslaBenchmark", "true",
                "-e", "microBatchUs", "$microBatchUs",
                "-e", "deadlineUs", "$resolvedDeadlineUs",
                "-e", "topK", "$TopK",
                "-e", "rateMev", $rateMev,
                "-e", "streamStartSeconds", "$StreamStartSeconds",
                "-e", "settlingSeconds", "$SettlingSeconds",
                "-e", "measurementSeconds", "$MeasurementSeconds",
                "-e", "queueBufferUs", "$QueueBufferUs",
                "-e", "requiredGate", $RequiredGate,
                "-e", "syntheticOracleActiveTiles", "$SyntheticOracleActiveTiles",
                "-e", "outputName", $outputName
            )
            if ($remoteRawPath) {
                $instrumentArguments += @("-e", "rawPath", $remoteRawPath)
            }
            $instrumentArguments += $testComponent

            $previewOrResult = Invoke-InstrumentationWithTimeout `
                -Arguments $instrumentArguments `
                -TimeoutSeconds $instrumentationTimeoutSeconds
            if (-not $ConfirmRun) {
                Show-Command $adbCommand @(
                    "-s", $DeviceSerial,
                    "pull", "$remoteBenchmarkDirectory/$outputName.jsonl",
                    (Join-Path $resolvedOutputDirectory "$outputName.jsonl")
                )
                continue
            }

            if (-not (Test-Path -LiteralPath $resolvedOutputDirectory -PathType Container)) {
                New-Item -ItemType Directory -Path $resolvedOutputDirectory | Out-Null
            }
            $instrumentResult = $previewOrResult
            $instrumentOutput = $instrumentResult.Output
            $instrumentExitCode = $instrumentResult.ExitCode

            $localResult = Join-Path $resolvedOutputDirectory "$outputName.jsonl"
            $pullArguments = @(
                "-s", $DeviceSerial,
                "pull", "$remoteBenchmarkDirectory/$outputName.jsonl", $localResult
            )
            Show-Command $adbCommand $pullArguments
            $pullExitCode = Invoke-NativeCommand $adbCommand $pullArguments

            $failedText = ($instrumentOutput -join "`n") -match 'FAILURES!!!|INSTRUMENTATION_FAILED|Process crashed|shortMsg=Process crashed'
            if ($instrumentExitCode -ne 0 -or $failedText) {
                Stop-BenchmarkProcesses
                $failureMessage = "Instrumentation failed for microBatchUs=$microBatchUs " +
                    "deadlineUs=$resolvedDeadlineUs rateMev=$rateMev requiredGate=$RequiredGate"
                if ($pullExitCode -ne 0) {
                    $failureMessage += "; JSONL pull also failed"
                }
                $cellFailures += $failureMessage
                if (-not $ContinueAfterCellFailure) {
                    throw $failureMessage
                }
                Write-Warning "$failureMessage; preserving the failure and continuing to the next independent cell."
                continue
            }
            if ($pullExitCode -ne 0) {
                throw "Benchmark passed but its JSONL result could not be pulled: $outputName"
            }
        }
    }
    if ($ConfirmRun -and $cellFailures.Count -gt 0) {
        throw "Matrix completed with $($cellFailures.Count) failed cell(s): $($cellFailures -join '; ')"
    }
} finally {
    if ($ConfirmRun -and $deviceStabilizationActive) {
        if ($mainIdleWhitelistAdded) {
            $exitCode = Invoke-NativeCommand $adbCommand @(
                "-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist", "-$packageName"
            )
            if ($exitCode -ne 0) { Write-Warning "Could not restore the main package idle whitelist." }
        }
        if ($testIdleWhitelistAdded) {
            $exitCode = Invoke-NativeCommand $adbCommand @(
                "-s", $DeviceSerial, "shell", "cmd", "deviceidle", "whitelist", "-$testPackageName"
            )
            if ($exitCode -ne 0) { Write-Warning "Could not restore the test package idle whitelist." }
        }
        $restoreStayOnArguments = if (
            [string]::IsNullOrWhiteSpace($previousStayOnSetting) -or
            $previousStayOnSetting -eq "null"
        ) {
            @("-s", $DeviceSerial, "shell", "settings", "delete", "global", "stay_on_while_plugged_in")
        } else {
            @(
                "-s", $DeviceSerial, "shell", "settings", "put", "global",
                "stay_on_while_plugged_in", $previousStayOnSetting
            )
        }
        $exitCode = Invoke-NativeCommand $adbCommand $restoreStayOnArguments
        if ($exitCode -ne 0) { Write-Warning "Could not restore stay_on_while_plugged_in." }
    }
    if ($null -eq $previousAndroidSerial) {
        Remove-Item Env:ANDROID_SERIAL -ErrorAction SilentlyContinue
    } else {
        $env:ANDROID_SERIAL = $previousAndroidSerial
    }
    if ($null -eq $previousJavaHome) {
        Remove-Item Env:JAVA_HOME -ErrorAction SilentlyContinue
    } else {
        $env:JAVA_HOME = $previousJavaHome
    }
    Pop-Location
}

if (-not $ConfirmRun) {
    Write-Host "Preview complete. Review the commands, then add -ConfirmRun to execute." -ForegroundColor Yellow
} else {
    Write-Host "Execution completed. Inspect each JSONL kernelGatePassed field; completion alone is not a scientific pass. Results: $resolvedOutputDirectory" -ForegroundColor Green
}
