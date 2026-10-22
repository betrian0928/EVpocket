#!/usr/bin/env bash
# Full device verification for the MOS_S path, in the order that localises a failure fastest.
#
# Run from WSL with the phone attached. adb is a Windows binary, so any host path handed to
# `adb push` has to be a Windows path -- that is why the weight pack below is D:\ and not
# /mnt/d/.
set -uo pipefail

ADB=${ADB:-adb}
PKG=com.example.handyevent
RUNNER="$PKG.test/androidx.test.runner.AndroidJUnitRunner"
cd "$(dirname "$0")/.."

serial=$("$ADB" devices | awk 'NR==2 {print $1}')
if [ -z "${serial:-}" ]; then echo "no device attached"; exit 1; fi
echo "device: $serial"

echo "== build and install =="
cmd.exe /c "set JAVA_HOME=D:\Android\jbr&& gradlew.bat installDebug installDebugAndroidTest --console=plain" \
  2>&1 | tr -d '\r' | grep -aE "^e:|error|Installed|BUILD FAILED" || true

echo "== weight pack =="
"$ADB" -s "$serial" push 'D:\ssla\checkpoints\mos_s_pedro.mosw' \
  /sdcard/Android/data/$PKG/files/ 2>&1 | tail -1

run() {
  echo "== $1 =="
  "$ADB" -s "$serial" logcat -c
  "$ADB" -s "$serial" shell am instrument -w -r ${3:-} -e class "com.example.handyevent.$1" "$RUNNER" \
    2>&1 | tr -d '\r' | grep -aE "^OK \(|FAILURES|stack=java" | head -4
  [ -n "${2:-}" ] && "$ADB" -s "$serial" logcat -d -s "$2" 2>&1 | tr -d '\r' | tail -12
  echo
}

# Cheapest and most localising first: one layer, then the assembled window, then the CPU
# reference, then geometry, then the live path, then the selector.
run MosGpuLayerParityTest MosGpu
run MosGpuPipelineTest    MosGpuPipe
run MosEngineParityTest
run MosResolutionMappingTest MosCrop
run MosLiveEngineTest     MosLive
run AlgorithmModeControllerTest AlgoMode

echo "== sustained probe (20 s) =="
"$ADB" -s "$serial" logcat -c
"$ADB" -s "$serial" shell am instrument -w -r -e runMosLiveSustained true -e rawMevPerSec 5 \
  -e seconds 20 -e class com.example.handyevent.MosLiveSustainedTest "$RUNNER" \
  2>&1 | tr -d '\r' | grep -aE "^OK \(|FAILURES|stack=java" | head -3
"$ADB" -s "$serial" logcat -d -s MosSustained 2>&1 | tr -d '\r' | tail -24
