# Reproduce the official DAGr RGB export and independent event reference

## Live full DAGr on the main screen

The `DAGr 双路` button now selects `DagrLiveRuntime`, not the independent RGB/event-person
baseline. It requires the existing verified `files/dagr-rgb/dagr_rgb.onnx` payload and the
production APK's parameter-only pack. To reproduce that pack before building:

```powershell
./tools/prepare_dagr_live_weights.ps1 -SourceRoot . -OutputRoot "$PWD/app/src/main/assets/dagr-weights"
```

Only the 131 parameters/LUT streams used by the live network are copied from the frozen
export bundles; all source hashes must pass. The pack contains no golden activations.
The model installation part of `run_dagr_integration_device.ps1` is still required on a
clean phone. `-SkipPayloadPush` is valid only when its checked model/fixtures already exist.

With both cameras active, set and apply the two common-view rectangles. They become an
explicit coarse spatial approximation. Both overlays display projections of one fused
DAGr prediction, not two independently recognized identities. Camera timestamp skew is
unknown: arrival-time pairing is labeled approximate, and is not the measured-clock API.
Clear ROI to stop fusion; disconnect/rebind invalidates it. Capturing RAW/video is unchanged.

`DagrLiveDeviceTest#productionProcessorMatchesPreparedReplayWithActualRgbAndPackagedParameters`
checks the same production processor against the aligned replay. The physical test in that
class requires an unlocked phone, authorized event camera and live RGB; its default test
rectangles check execution/lifecycle only and do not establish calibration or accuracy.
`DagrMultimodalDeviceTest` now uses the production pack for its layerwise reference checks.

Run from the HandyEvent repository root. All downloads, dependencies and outputs
are under `.dagr-runs`; they are not part of the APK. Python 3.12, CPU execution
only. Scripts never call Android/JNI/Vulkan or consume device-produced outputs.

The existing desktop graph goldens remain the numerical validation source. The
examples below use the checked-out Android assets in `D:\BuildTemp\ec07403-src`.
The final export must complete its 31 reference checks before producing event
fixtures. No desktop PyG/CUDA environment is required.

## Dependencies

The prepared isolated directories currently contain Torch 2.5.1+cpu,
torchvision 0.20.1+cpu, ONNX 1.17.0, ONNX Runtime 1.20.1, OpenCV headless 4.10.0.84,
h5py and hdf5plugin 5.0.0. Install into explicit local target directories if
recreating them; do not modify the bundled Python installation. Torch and
torchvision CPU wheels come from `https://download.pytorch.org/whl/cpu`; other
packages come from the public Python package index. NumPy 2.5.2 is the version
used by the validated Torch/ONNX exports. HDF5 plugin binaries are necessary for
the official compressed event file. Windows may require elevated read access to
the target directories installed by elevated pip; this is a local ACL issue.

## Sources and immutable assets

Official URLs and checkpoint/archive hashes were recorded with the exported assets, which are not
part of this repository. The saved `upstream_commit.txt` pins DAGr. Python source snapshots are
retrieved from these commits, without executing their import-time code:

- DAGr `0b1d3170bb47827d02036fb1e05a19f9d7dd3241`: RGB hooks, model/head,
  feature sampler, postprocess, data preparation, and network configuration.
- Its YOLOX dependency `618fd8c08b2bc5fac9ffbb19a3b7e039ea0d5b9a`: head and
  convolution modules.
- Its DSEC-DET dependency `81e381dc0fc1b1a540a604a970a37de038abb83b`: loader,
  millisecond-index event extraction, and `readme.md` image-remapping provenance.

`export_dagr_rgb.py` extracts original class/function definitions by AST, loads
every image-module parameter strictly, verifies 196 available active graph
weight/BN blobs against the checkpoint, and exports eleven outputs. Checkpoint
loading stays in Torch `weights_only=True` with narrowly bounded inert metadata
constructors and a mandatory SHA-256 check. No unrestricted pickle load runs.

## Commands

```powershell
$dagrPython = 'python'
$dagrTools = 'tools'
$dagrAssets = '.dagr-runs\integration-assets'
$dagrGolden = 'D:\BuildTemp\ec07403-src\app\src\androidTest\assets'

& $dagrPython "$dagrTools\prepare_dsec_replay.py" --assets $dagrAssets --index 0 --deps '.dagr-runs\data-deps' --deps '.dagr-runs\hdf5-deps'
& $dagrPython "$dagrTools\export_dagr_rgb.py" --assets $dagrAssets --golden-root $dagrGolden --deps '.dagr-runs\python-deps' --deps '.dagr-runs\onnx-deps'
& $dagrPython "$dagrTools\export_dagr_rgb.py" --assets $dagrAssets --golden-root $dagrGolden --deps '.dagr-runs\python-deps' --deps '.dagr-runs\onnx-deps' --image-npy "$dagrAssets\dsec_replay_0\image.npy" --fixture-name golden_rgb_dsec0 --reuse-onnx
& $dagrPython "$dagrTools\dagr_cpu_reference.py" --assets $dagrAssets --golden-root $dagrGolden --deps '.dagr-runs\python-deps' --generate-fixtures
& $dagrPython "$dagrTools\verify_dagr_assets.py" --assets $dagrAssets --tools $dagrTools
```

The first RGB export creates the model and synthetic oracle. `--reuse-onnx`
preserves the existing ONNX bytes while verifying a new input. Both exports run
33 Torch/ORT comparisons (fixture, zeros, constant × eleven outputs). Reference
fixtures write `manifest.json` last, as a completion marker. `asset_index.json`
records model/checkpoint/archive hashes, each manifest hash and an ordered digest
of all stream names and full payload hashes. Per-stream shapes, dtypes, lengths
and full hashes are also verified, including zero-sized tensors.

## Reference independence and scope

`dagr_cpu_reference.py` independently implements graph construction, continuous
open degree-one spline basis, destination aggregation, BN/residual layers, and
voxel clustering/reduction; it uses original Torch image-feature sampling and
postprocess. It uses checkpoint weights, image-only CPU maps and raw events as
inputs. Existing desktop activations are used solely by validation, never as
new full-chain intermediate activations.

The 31 checks cover small exact graph sequence, full graph count/first-conv,
small complete block1, all pools, deeper layers and both prediction heads. The
full raw edge blob was trimmed from existing Android assets, so its full exact
sequence is not claimed; full first-conv math and pooled edge sequence pass.
Pool position/mean sums use float64, then fp32 rounding before official pixel
snapping; this is a stable CPU oracle with tolerances, not a CUDA bitwise claim.

Fixtures `golden_event_singleton` and `golden_event_dsec0` each contain all 21
stage feature/position/edge streams, pool counts/inverse maps, event/fused raw
head maps, decoded predictions and filtered/unfiltered final detections.
`golden_event_empty` contains zero event maps and RGB-only final predictions.
Real DSEC0 has 70,773 events, pool sizes [1482,434,130,35], and pool edge counts
[7491,1984,544,136]. It has one dense-cell collision at each head. The fixture
contract chooses the last canonical pooled node, shared across cls/reg/obj;
upstream CUDA collision writes do not guarantee a unique winner.

Singleton positions retain one self-edge in block1, then no edges after pool1;
this exercises root/skip/BN paths and is not equivalent to setting all spline
messages to zero. Normalized event timestamps are de-normalized by upstream
`int(float32(t*1e6)+1e-3)`, which can differ by one microsecond from original
integer timestamps after float32 normalization; both original replay and final
model-input integer streams remain identifiable.

No calibration/rectification is executed during these scripts. The official
DSEC-DET README documents that its `images/left/distorted` folder holds images
remapped into the event-camera view. This fragment uses that folder; original
raw-camera image byte provenance was not independently reconstructed. Treat
these as prealigned benchmark fixtures. They do not establish calibration-free
pairing between the physical RGB and event cameras, nor benchmark mAP, accuracy
improvement, real-time performance or sustained thermal behavior.

## Android integration tests

Build `:app:assembleDebug :app:assembleDebugAndroidTest` in the configured Android
checkout first, then run `tools/run_dagr_integration_device.ps1 -AssetRoot <assets>`.
Use `-AdbPath <platform-tools/adb.exe>` if adb is not on PATH. The script installs
with `-r`, pushes the separately exported model/fixtures into app-private storage,
runs complete numerical, sampling and image-preprocessing tests, and checks the
JUnit result in addition to adb's process exit code. `-RgbBackend` is explicit;
CPU remains the reference default. A requested provider is not evidence of
hardware execution. `-SkipInstall -SkipPayloadPush` is for a known current install.

The ordinary Gradle connected-test harness may uninstall the app after a run,
removing its private model fixtures. Repush after such a run; missing references
must fail rather than silently turn an integration check into a skipped test.

### Opt-in live RGB check

`DagrLiveRgbDeviceTest` opens the actual rear camera through `PreviewFragment`,
keeps one pending owned frame, and runs the verified RGB model twice on the test
worker. It checks stable pixels, advancing timestamps, stop/rebind and cancelled
start. It does not save photos/video or evaluate detection accuracy/association.
Run explicitly on an available phone (not part of the default replay suite):

```powershell
./tools/run_dagr_integration_device.ps1 -AssetRoot <assets> -Classes com.example.handyevent.DagrLiveRgbDeviceTest
```

`RgbAnalyzerLifecycleDeviceTest` separately verifies that idle/cancelled analyzers
close their ImageProxy without accessing planes. Live frames preserve original
buffer coordinates, crop/rotation, the actual camera's timestamp domain and a
fresh binding generation. Production preview publishes frames; the test worker
is the inference consumer in this test; the independent application mode is
described below. Physical USB clock pairing is still required. The CameraX 1.3
fallback on cameras that cannot bind preview,
video and analysis preserves video and reports missing algorithm frames.

### Temporal selection contract

`EventRgbTimePairing` accepts owned REALTIME frames for one explicit camera
generation. Its owner supplies an `EventRgbClockRelation` with event/RGB
generations, measured anchors, a rational clock rate, full-window validity,
measurement error and evidence identifier. There is no arrival-time estimate or
implicit fallback. The selected frame must satisfy age and worst-case skew
limits; count and bytes are bounded. After inference, use `canPublish` to check
both clock/generation revision and the result-age deadline. A temporal match
does not establish geometric correspondence or same-object identity.

The real DSEC test maps its recorded shared clock to a synthetic phone epoch,
selects the image at the explicit window-start reference, preprocesses its PNG,
and feeds that image into the complete reference-checked network. It also offers
a decoy at the next image timestamp to catch a mistaken window-end reference.
No physical sensor synchronization is measured by this replay. Run the class
`DagrMultimodalDeviceTest`; the clock, queue and wrap tests are JVM classes
`EventRgbTimePairingTest` and `EventTimestampUnwrapperTest`.

These components do not yet own a USB subscription/window assembler. The caller
must establish event generations on reconnect/re-init and reset both unwrapping
and the relation. The unwrapper rejects backward or ambiguous steps and requires
successive observations less than 2^31 microseconds apart. Existing manual
SyncManager precision constants are not accepted as measured uncertainty.

### Independent two-model session check

`IndependentCameraSessionDeviceTest` connects physical rear-camera frames and
synthetic event batches to a shared lifecycle owner with two separate model
workers. It checks native coordinates, source metadata, camera stop/rebind and
old-generation rejection. It deliberately establishes neither same-scene input
nor clock alignment nor instance association. It is opt-in and saves no video.

Push the event-person fixture with `run_event_person_device.ps1` first, and the
RGB payload with the integration runner. With both private payloads present:

```powershell
./tools/run_dagr_integration_device.ps1 -AssetRoot <assets> -SkipPayloadPush -Classes 'com.example.handyevent.IndependentCameraSessionDeviceTest,com.example.handyevent.EventPersonDeviceTest'
```

The caller must stop the session on source loss, reset using actual source
generations after rebind, and remove listeners before closing. Model workers
never run on the camera listener. RGB keeps one pending frame; event offers
copy borrowed arrays into a two-slot mailbox and reject oversized input rather
than silently truncate it. Pending replacement counts are exposed. An event
processor must consume/copy a batch before `processEvents` returns. This owner
is connected to real sources by `IndependentCameraRuntime` for the application
mode described below. JVM concurrency checks are in `IndependentCameraSessionTest`.

The session device test also sends synthetic EVT3 words through the production
`LiveEventDecoder` and source/request generation components. Request requeue
failure and reset are simulated: this does not exercise an attached USB event
camera or prove that its firmware empties its FIFO during initialization.
`EventSourceEpochTest` covers those host-side identity/decoder boundaries on JVM.

Production consumers can subscribe with `EventStreamRepository.SourceEventListener`
and inspect `sourceState`. Each batch keeps the identity captured when its USB
request was submitted; copy borrowed arrays and verify that identity after async
processing. A failed requeue keeps the old request identity. Source `active`
means its initialization generation is valid, not that frames are arriving or
that event microseconds share the RGB REALTIME clock. Legacy listeners have no
source identity. The application runtime uses the source-aware subscription.

### Application dual detection mode

Install the app and validated RGB model using the integration runner, then
select **双路检测** on the preview page and turn on RGB. This mode requires an
active supported event camera (1280 x 720). It waits without constructing the
models or subscribing to RGB color pixels while either source is absent.
Selecting another mode closes its listeners and owned session. The app's
consumer-pause signal also clears results and removes the color subscription.

This is DAGr RGB-only plus the bundled event-person model with independent
outputs. It does not use the aligned DAGr multimodal forward pass, map boxes
between cameras, or assign shared target IDs. Counts are separate; event boxes
stay in the event display. RGB boxes map through the shared CameraX ViewPort to
their own preview. This mapping preserves crop offsets and uses the current
PreviewView output transform for rotation and layout. Old source generations
and missing preview transforms produce no boxes.
One-second display expiry uses host inference completion, not sensor alignment.
Missing model payload is reported at selection; the exact RGB export hash is
checked when both sources are present and model loading begins.

Run the actual-selector check on a phone with the event camera detached:

```powershell
./tools/run_dagr_integration_device.ps1 -AssetRoot <assets> -SkipPayloadPush -Classes 'com.example.handyevent.IndependentCameraModeDeviceTest'
```

It checks waiting, no idle color copies, the consumer-pause signal, recreation,
mode exclusivity and cancellation. `files/dual-mode-controls.png` in the app is
a rendered controls/status image without camera pixels. The independent session
test exercises the ready binding with synthetic EVT3 and physical RGB; real USB
sensor initialization, time synchronization and same-object accuracy still need
an attached event camera and appropriate ground truth.

For an attached physical event camera, pair Android wireless debugging first,
verify the wireless device using `adb devices -l`, then move the USB cable from
the computer to the event camera. Pass the actual wireless serial through
`-DeviceSerial` if more than one ADB transport exists. Pairing and connection
ports are distinct; do not use the pairing port as the connection target.

`IndependentPhysicalCameraDeviceTest` is an opt-in physical check of USB
initialization, the actual dual-mode selector and five advancing observations
from both sensors. It does not inject fixtures, record images/video, establish
a clock relationship or assess cross-camera identity. Zero detections can pass
this execution test. `RgbPreviewTransformDeviceTest` exercises synthetic
coordinate landmarks, while `DagrLiveRgbDeviceTest` checks the shared ViewPort
against the actual preview across camera rebinds. `PreviewCallbackLifecycleDeviceTest`
regresses a saved settings callback accessing an already destroyed preview.
Keep the missing-event-camera selector test in a separate detached-camera run.

## Foreground camera checks

Unlock the phone before running `IndependentPhysicalCameraDeviceTest` or
`PreviewCallbackLifecycleDeviceTest`. A secure lock screen can prevent the RGB
camera and resumed Fragment UI from being available. These checks now report
the prerequisite directly and keep the test window awake. The physical check
also exercises dual-mode RGB auto-start/reopen and common-view ROI
edit/cancel/apply/clear/source invalidation. It does not record images or establish
cross-camera identity correspondence.

USB connection is now automatic for a recognized, compatible camera at application
launch, physical attachment and permission completion. The Android permission
prompt still requires the user; no app Scan/Connect tap is needed. Manual
disconnect or permission denial does not trigger an automatic retry loop.
Descriptor diagnostics do not allocate a reader or claim measured USB link speed.

The physical check now starts without calling Scan/Connect, merges duplicate
connection requests without replacing the reader/generation, cancels a queued
connection and verifies automatic recovery after Activity recreation. A real
unplug/replug cycle is a separate hardware check; a synthetic broadcast does not
prove hot-plug behavior. Keep raw failures caused by missing camera or keyguard
distinct from completed functional regressions.

The experimental trajectory estimator/session have 14 synthetic JVM checks and
are not connected to this live screen.

## Full-window event GPU budget

`DagrDeepGpuTest#fullWindowEventBranchPairedProfile` requires the official
`golden_pool1_full` bundle from d51d9d7 in the test APK. It runs raw-bit gates
against unpacked LUT block1, an untouched 80-channel official max-pool gate,
then a chained layerwise golden check before alternating packed128/fused128
for three warmups and ten samples per variant. It asserts all ten fused totals
are below 50 ms. Twenty-one GPU stages include the full 80-channel pool1.

The chained path forwards actual event outputs and takes only RGB columns from
the fixture; the isolated strict pool check uses the whole official input
without replacing its first sixteen channels. GPU timestamps exclude RGB
inference/sampling, host work, CPU bias/dense, fusion and decoding. This is not
a whole-application latency assertion. Run the other Graph/Pool/Deep semantic
checks too; retain `DAGR_EVENT_BRANCH_GATE_JSON`, every warmup/sample JSON and
`DAGR_EVENT_BRANCH_PAIRED_JSON`.
