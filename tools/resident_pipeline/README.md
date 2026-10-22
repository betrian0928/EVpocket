# Resident pipeline, phase 1

Experimental full recomputation of the original DAGr event network in two Vulkan
submissions. Device checks passed for 46 state/path calls and 104 paired service
calls. Small inputs improved; full-window paired results do not establish a stable
speedup. This is not the stable-slot incremental phase.
The original exact v4 source and production application remain separate.

The frozen build is `.dagr-runs/resident-v1-0910`, application ID
`io.github.betrian0928.evpocket`. `apply.py` accepts only a snapshot of the tested
exact-v4 engine and retains originals for repeatable application.

## Execution

1. JNI locks the engine and the private event/RGB store for the entire request.
2. A records the original event graph plus all four geometry-only pools. Retained
   member lists, bases, counts, positions and sorted COO belong to separate buffers.
3. After A, all geometry is validated and read at one boundary. The original CPU
   image sampler produces four RGB64 tables at the pool INPUT positions. Original
   slot graph packing and uploads remain in this measured bridge.
4. B records original static128 Block1, mode6 layer2, deep128 layers3–5, feature
   pools, and both heads. Pool outputs include RGB and XY in the original order.
   No intermediate activation is read by the CPU. GPU finite checks preserve the
   failure boundary when later max/ReLU could otherwise hide nonfinite values.
5. Six prediction-node tensors and an error word are read. Bias and dense scatter
   retain their original CPU order. Existing RGB-head fusion and decode stay outside
   this native method, inside the service benchmark.

`ResidentRgbSampling.cpp` deliberately isolates the original sampling header's
floating-point pragmas from `dagr_engine.cpp`. The old pool-image wrapper rejects
zero event channels, so this separate image-only wrapper uses the underlying
original `transposeChannelLast` and `sampleInto` functions directly.

## Build the published research branch

The phase-1 research branch (not part of this repository) already contains the applied native,
Kotlin and shader code plus the standard Android asset directories. Build it
directly with JDK 21, Android SDK 36.1 and NDK 28.2.13676358:

```powershell
./gradlew.bat :app:assembleDebug :app:assembleDebugAndroidTest
```

Configure your SDK in an ignored `local.properties`. On Windows, ndk-build needs a
checkout path without spaces. Do not run `apply.py` on an already-applied source
snapshot: it requires the original exact-v4 engine, not the resident engine.

## Rebuild an original local exact-v4 snapshot

PowerShell, from the HandyEvent workspace:

```powershell
$residentPython='python'
& $residentPython tools/resident_pipeline/apply.py --build .dagr-runs/resident-v1-0910
& tools/resident_pipeline/build.ps1 -BuildRoot .dagr-runs/resident-v1-0910
```

This historical build helper requires the research workstation's sibling
`work/jdk21` and `work/gradle-home` installation. Other machines should use the
published-branch Gradle command above. The helper uses an unused temporary R: mapping to this workspace build to
avoid ndk-build whitespace/path limitations; it refuses an existing R: drive and
removes its mapping after the build. It does not overwrite the historical source
templates or install any APK. Gradle/SDK access may require the normal tool sandbox
escalation. Model and golden assets are the existing shared read-only inputs.

## Device validation

With the test phone connected, the exclusive runner checks device ownership and
APK/fixture identities. Install only the resident package, then correctness before
benchmark:

```powershell
$residentSerial='YOUR_ADB_DEVICE_SERIAL'
& $residentPython tools/resident_pipeline/run_resident.py preflight --build .dagr-runs/resident-v1-0910 --serial $residentSerial
& $residentPython tools/resident_pipeline/run_resident.py install --build .dagr-runs/resident-v1-0910 --serial $residentSerial
& $residentPython tools/resident_pipeline/run_resident.py correctness --build .dagr-runs/resident-v1-0910 --serial $residentSerial
& $residentPython tools/resident_pipeline/run_resident.py benchmark --build .dagr-runs/resident-v1-0910 --serial $residentSerial
```

Use `--fixtures PATH` when the two golden directories and `dagr_rgb.onnx` are
outside `.dagr-runs/integration-assets`. `ANDROID_SERIAL` may replace `--serial`;
ADB is discovered on PATH, with a Windows SDK fallback, or set using `--adb`.

Correctness compares all six heads against independent full execution, includes a
separate exported-golden check, and covers recorded timestamps, growth, RGB changes,
expiry, queue overflow, empty recovery and no-op requests. Independent pool scatter
orders can differ: any failure requires geometry/member/next-voxel diagnosis, not
automatically relaxed thresholds.

The benchmark uses no observer or detailed kernel instrumentation. Same-mode full
input warmups are reported separately, then both AB and BA orders execute the same
history transitions. Every timed result is checked afterwards. It includes event
store updates, changed RGB inputs, all A/bridge/B work, output reads, head fusion and
decode. It excludes camera/USB, RGB CNN, arrival pacing and preconstructed arrays;
it cannot establish live throughput or first-target detection latency.

## Native ledger ABI

`residentPipelineStats` is a 16-element LongArray. Empty input returns version 1
with zero submissions and no fallback. A failed request throws and is not a
successful sample.

| Index | Meaning |
| --- | --- |
| 0 | ABI version, 1 |
| 1 | Successful A and B submits, 2 for nonempty input |
| 2, 3 | A GPU ns, B GPU ns |
| 4 | Input/state validation and A preparation thread CPU ns |
| 5 | A recording/submission/wait wall ns |
| 6 | Geometry read/CPU sampling/B preparation thread CPU ns |
| 7 | B recording/submission/wait wall ns |
| 8 | B output read/CPU bias/scatter thread CPU ns |
| 9, 10 | JNI native wall ns and calling-thread CPU ns |
| 11 | Geometry bytes copied into host arrays, including metadata |
| 12 | Logical feature-stage input/graph upload bytes |
| 13 | Six prediction-node arrays plus error word read bytes |
| 14, 15 | Fallback count and successful error status, both 0 |

Byte counts describe logical CPU writes/reads, not measured physical bus traffic.
Index 12 does not include the A graph queue/metadata uploads. The two GPU times
must not be added to thread CPU to infer latency: those intervals can overlap.
Original `ownedSpatialStats` length 29 is retained for the existing result adapter;
only total GPU, input N, four pool N/E counts and total CPU are populated in this
new mode. No incremental reuse claim may be derived from its zero placeholders.

## Local checks

```powershell
& $residentPython -m unittest discover -s tools/resident_pipeline -p 'test_*.py' -v
```

These host tests check runner failure/evidence handling and package isolation;
they are not neural-network correctness tests. Shader compilation and the Android
app/test build are separate checks. Device execution remains required.

## Reproduce the sealed device analysis

```powershell
$residentEvidence='docs/experiments/assets/2026-09-10-resident-phase1-device'
& $residentPython tools/resident_pipeline/summarize_device.py --correctness "$residentEvidence/resident-v1-correctness" --benchmark "$residentEvidence/resident-v1-benchmark" --benchmark "$residentEvidence/resident-v1-benchmark-confirm" --output "$residentEvidence"
```

The analyzer checks common APK identities, successful device reports, all expected
steps, matching pairs, and submission/fallback counters. Empty and warmup rows
remain separate. Saving percentages summarize per-pair ratios, not a ratio of
independent medians; GPU and CPU stage medians are not additive wall-time parts.
