# Pool1 preparation during block1 GPU execution

This isolated overlay is based on `D:/BuildTemp/dagr-runtime-0908`; the exact three original source hashes are in `baseline-sources.json`. `implementation.patch` contains the modifications to existing files; also add `source/dagr_pool_prepare_ahead.h`. Do not replace another checkout's entire engine with this overlay without checking its intervening changes.

`poolPrepareAheadMode` defaults to 0. Mode 1 prepares the same private CPU snapshots after block1's fence (serial control); mode 2 prepares them between the original queue submission and fence wait. Allocation and JNI snapshot copies happen before submission. The in-flight preparation is noexcept and operates only on owned CPU vectors. All original fences, barriers, graph kernels, sampling arithmetic, event/feature/position validation and numerical fallback remain in place.

Pool1 checks the private snapshot against the active mapped feature and position bytes before consuming it. A mismatch consumes/revokes the result and recomputes by the original path. Results never survive a slot selection, new run or run completion. The preparation counters verify actual computation/consumption, not only requested flags. The exact original `prepareTaps` and `classifyArithmetic` implementations are reused; no quantization or arithmetic reassociation is introduced.

The four-mode combination test adds existing native event validation, NEON full block-output finite validation, checked resident pool handoff and resident pool event storage. It does not skip producer validation. Both event arms retain static block1 channels, layer2 mode 6 and deep 128 lanes. No ADPF, affinity, frequency, power-setting or thermal overrides are used.

Build and run with explicit device identity:

```powershell
python tools/cpu_prepare_overlap/prepare_build.py # once; refuses an existing mirror
./tools/build_dagr_pool_ahead.ps1 -Revision <new-revision>
python tools/cpu_prepare_overlap/audit_build.py --build <sealed-build>
python tools/run_dagr_pool_ahead.py --adb <adb> --serial <serial> --build <sealed-build> --output <new-folder> --label <label> --correctness
python tools/run_dagr_pool_ahead.py --adb <adb> --serial <serial> --build <sealed-build> --output <new-folder> --label <label> --round 0 --reuse-installed
# Three-mode test: rounds 0..5, all six permutations. Four-mode combination: rounds 0..3.
python tools/run_dagr_pool_combo.py --adb <adb> --serial <serial> --build <sealed-build> --output <new-folder> --label <label> --correctness
python tools/run_dagr_pool_combo.py --adb <adb> --serial <serial> --build <sealed-build> --output <new-folder> --label <label> --round 0 --reuse-installed
python tools/run_dagr_ahead_raw.py --adb <adb> --serial <serial> --build <sealed-build> --output <new-folder> --session 20260907_175621 --reuse-installed
python tools/restore_dagr_research_baseline.py --adb <adb> --serial <serial> --output <new-restoration-folder>
```

The APK pair is nondebuggable. A source audit permits exactly three changed main files plus the new header. Model/shader/fixture assets are unchanged; ART's generated `assets/dexopt/baseline.prof` changes with added DEX methods. Main APK bytes are the same across the scheduling, combination and RAW test builds.

`analyze.py` / `analyze_combo.py` reject incomplete runs, changed output identity, missing samples, inactive candidates, missing reuse counts, lifecycle changes, severe thermal state, and GPU double counting. `summarize_dagr_ahead_replay.py` extends the existing full RAW validator with an exact candidate/reference mask and actual per-pair preparation usage. RAW decode, saved ROI, complete-window capacity, overflow handling, RGB pairing, head comparison and detection postprocessing are retained from the original full-replay harness. RAW replay is a serial numerical regression, not a sustained live APP performance test.

Keep separate blocks and thermal states visible. Counter snapshots and head checking occur outside model clocks. No per-window IID confidence interval or live FPS can be inferred from this harness. Promotion to a live default is a separate decision after representative workload and sustained behavior checks.
