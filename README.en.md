# EVpocket (HandyEvent)

English · [简体中文](README.md) · [日本語](README.ja.md)

**Record, process and edit event data, all in your pocket.**

EVpocket turns an Android phone into a complete host for an event camera, with no laptop needed. It records events together with the phone's own video and motion sensors, runs models on the phone, and lets you edit the event stream itself, layer by layer.

<p align="center">
  <img src="docs/media/edit_select_cut_compare.gif" width="760" alt="The EVpocket PC app on a SeAct stream: a box is dragged around one person, one click cuts that person into a layer, and the view switches between A (original) and B (edited)">
  <br>
  <sub>Select, cut, compare: one person becomes a layer, saved as one rule, and the RAW file never changes. Stream: SeAct (<a href="https://vlislab22.github.io/ExACT">Zhou et al., CVPR 2024</a>).</sub>
</p>

> This repository holds the application source and measurement tools for the paper **EVpocket: Portable Multimodal Event Capture and On-Phone Processing** (AECV 2026, ACCV 2026 Workshop). All phone measurements in the paper were taken on a Samsung Galaxy S24 Ultra (Snapdragon 8 Gen 3). The code keeps its development name, HandyEvent.

## News

- **December 2026:** the event-layer editor is now in this repository's `main` (after `v1.0.0`): event layers, the phone's edit mode, the PC app and suppliers. See the [editor guide](docs/EVENT_LAYER_EDITOR.md) (in Chinese).
- **December 2026:** EVpocket was presented at AECV 2026 in Osaka (talk and poster). The talk introduced **editable event streams**: event layers, an edit mode on the phone and a PC app.
- **October 2026:** the paper was accepted at [AECV 2026](https://keio-univ.notion.site/Call-for-Papers-AECV-2026-0d7ccea98d4d4b18947048d81ba46937), the ACCV 2026 Workshop on Advances in Event-based Computer Vision (15 December 2026, Osaka, Japan), and will appear in the ACCV 2026 workshop proceedings.

## Capture · Compute · Edit

Phones have run event cameras before. [FROG](https://arxiv.org/abs/2205.06836) (Lenz et al., 2022) connects an ATIS sensor to a phone through an FPGA and runs vision apps on the phone: capture and compute. [EvHandy](https://github.com/HYLZ-2019/EvHandy) (Lou et al., 2026) connects HD event cameras directly over USB and puts recording first: capture. EVpocket builds on that recording-first design and brings all three together:

| | What EVpocket does |
|---|---|
| **Capture** | Hosts a 1280×720 IMX636 event camera over USB; records events with the phone's video and IMU; calibrates on the phone; checks every recording on the sensor's own timeline |
| **Compute** | Runs dense and sparse event models on the phone, and measures where their time really goes |
| **Edit** | Gives every event a layer; every edit is a rule; the RAW never changes ([editor guide](docs/EVENT_LAYER_EDITOR.md)) |

As far as we know, EVpocket is the first system that does capture, compute and editing together on one phone, and the first non-destructive, layer-based editor for raw event streams.

### Capture: never lose the stream

- **Recording gets its own lane.** When things move fast, the event rate jumps while the phone is busy with other work. As in EvHandy, the RAW writer has its own path: if the phone cannot keep up, only the preview and the models drop data, never the recording.
- **Check the sensor's own timeline.** A file can look complete and still miss events: we found recordings where every block was written, yet the sensor timeline had gaps. EVpocket accounts for every accepted block and checks the EVT3 timeline of every recording for gaps.

### Compute: models on the phone

Events are sparse, so many expect a sparse model to do less work and run faster. Is that true on a phone? Not automatically. A frame-based detector (RVT) turns events into a tensor; on the phone's NPU it spends almost all its time computing. A sparse graph detector (DAGr) does fewer operations, but more than half of its time goes to building the graph, moving data and waiting. On a phone, fewer operations do not mean lower latency: how the data moves matters as much as how much you compute. The paper has the full analysis, including a sparse linear-attention detector (SSLA).

### Edit: editable event streams

Photos and video have had editors for decades; raw event streams have not. EVpocket edits a recording with layers:

- **Every event gets a layer,** for example a moving object, the background or noise. An ordered list of rules decides which layer.
- **Every edit is a rule.** A rule can be a box over time, a tracked object or a noise model. Selecting, cutting and following all write rules.
- **The RAW never changes.** The rules live in a small `layers.json` beside the recording, so every edit can be undone, changed and replayed exactly.
- **One engine on the phone and the PC.** The phone's edit mode and the PC app share the same code, so an edit gives the same events on both.

**Any algorithm can supply layers.** We call an algorithm that writes rules a *supplier*: a noise model, a tracker, the phone's denoising network (MLPF), a motion field, or your own Python script. Because a supplier only writes rules, nothing it does is hidden: you can check its output, fix it by hand and replay it. Algorithms and people edit the same stream, with the same rules.

<p align="center">
  <img src="docs/media/edit_suppliers_evimo2.gif" width="480" alt="An EVIMO2 scene recorded with a moving camera, coloured by layer: the background events explained by the camera's own motion, and the moving object in orange">
  <br>
  <sub>A motion field fitted from the gyro and the events explains the camera's own motion (background layer); what it cannot explain is the moving object (orange). Stream: EVIMO2 (<a href="https://arxiv.org/abs/2205.03467">Burner et al., 2022</a>), moving camera.</sub>
</p>

**Select, cut, compare.** In the PC app, tap a cluster of events or drag a box around an object to select it. One click cuts it into its own layer, saved as one rule. Then switch between view A, the original, and view B, the edited stream (top of this page). The phone has the same edit mode.

**One tap, and the cut follows.** Objects move, so one keyframe is not enough. In the PC app, Follow tracks the selected object over time and adds keyframes; if it misses, one more tap adds one. Editing events becomes as direct as editing a video.

<p align="center">
  <img src="docs/media/edit_follow_hand.gif" width="760" alt="The EVpocket PC app on a phone recording of a moving hand: one tap selects the hand, one click cuts it, Follow adds keyframes, and during playback the cut stays on the hand">
  <br>
  <sub>Tap, cut, follow, play: the cut stays on a moving hand. Stream: our own phone recording.</sub>
</p>

**Status.** The editor (layers, suppliers, the phone's edit mode and the PC app) is in this repository's `main`, after `v1.0.0`. The [editor guide](docs/EVENT_LAYER_EDITOR.md) (in Chinese) covers both apps, the `layers.json` file and the supplier protocol. The phone's keyframe and Follow controls have not yet been verified on a device.

## Capabilities in v1.0.0

The current implementation is validated with the **CenturyArks SilkyEvCam HD / EvC4A**
(Sony IMX636, 1280×720). The first public release is `v1.0.0`, matching the paper.

| Area | Current capability |
|---|---|
| Capture | Android USB Host, USB 3.x OTG, asynchronous event-stream ingestion |
| EVT3 | RAW persistence, timestamp expansion, and live decoding |
| Preview | Canvas/OpenGL rendering, rotation, time-window and display controls |
| Recording | EVT3 RAW, optional RGB/IMU, session metadata, and integrity status |
| Field algorithms | Event-based dominant-frequency estimation; initial fan tests covered about 40–170 Hz |
| Calibration | Event intrinsics, RGB intrinsics, event/RGB stereo, and flickering ChArUco tools |
| Data workflow | Local playback, session gallery, Android sharing, and LAN export |
| Research | Event-assisted interpolation prototype and a mobile algorithm runtime boundary |

## Validated hardware

- CenturyArks SilkyEvCam HD / EvC4A
- Sony IMX636, 1280×720, EVT3
- Samsung Galaxy S24 Ultra for the current performance and integrity tests
- Android 7.0 or newer with USB Host/OTG support

A powered USB 3.x OTG Y-cable or hub is recommended. A shared sensor model does not imply a shared
camera-board protocol; unverified devices remain outside vendor-specific initialization paths. See
[Device compatibility](docs/DEVICE_COMPATIBILITY.md).

## Architecture

```text
Event camera
    |
    v
USB capture ----------------> RAW session writer
    |
    +--> bounded preview queue --> EVT3 decoder --> renderer
                                      |
                                      +--> algorithm coordinator
                                               +--> frequency analysis
                                               +--> experimental algorithms
```

RAW recording and interactive processing use separate boundaries. Preview and algorithms keep
bounded work under load, while session metadata reports recording-integrity status. See
[Architecture](docs/ARCHITECTURE.md) for module ownership and extension points.

## Build

Recommended environment: JDK 21, Android Studio, Android SDK 36.1.

```bash
git clone https://github.com/betrian0928/EVpocket.git
cd EVpocket
./gradlew testDebugUnitTest assembleDebug
```

The debug APK is written to `app/build/outputs/apk/debug/app-debug.apk`. The build needs NDK
28.2.13676358 and its bundled `glslc` (set `glslc.dir` in `local.properties`), and targets `arm64-v8a` only.

**PC app.** `./gradlew :desktop:run` starts the editor on the PC (Compose Multiplatform Desktop, JDK 17 or newer);
`./gradlew :core:test :desktop:test` runs its tests.

**Release and signing.** `./gradlew assembleRelease` enables R8. It signs the APK when the repository
root has a git-ignored `keystore.properties` (`storeFile`, `storePassword`, `keyAlias`, `keyPassword`)
or when `EVPOCKET_KEYSTORE`, `EVPOCKET_KEYSTORE_PASSWORD`, `EVPOCKET_KEY_ALIAS` and
`EVPOCKET_KEY_PASSWORD` are set; otherwise it produces `app-release-unsigned.apk`.

**NPU (optional).** The default build does not include Qualcomm QNN, so the DAGr RGB branch runs on
XNNPACK or the CPU. The paper's NPU timings for that branch come from a `-Pevpocket.qnn=true` build,
which pulls in Qualcomm's proprietary QNN runtime and is for your own builds only; see
[Third-party notices](THIRD_PARTY_NOTICES.md).

Main dependencies include AndroidX/CameraX, OpenCV 4.10, and ONNX Runtime Android 1.20 (without QNN by default).

## Paper and experiment notes

`tools/` contains the research scripts behind the paper's measurements. Raw device logs, per-run data
and experiment notes are not part of the public repository; output paths under `docs/experiments/`
in these scripts are created locally when they run. The scripts target the debug builds of that time;
set `ANDROID_SERIAL` (and `ANDROID_HOME` where needed) before running them.

## Quick use

1. Connect external power and the event camera.
2. Open HandyEvent and grant the Android USB permission.
3. Wait for the connected state and confirm the live event preview.
4. Use the centered record control to start or stop a session.
5. Review the integrity status in Gallery and export the session.

See [Getting started](docs/GETTING_STARTED.md) for details.

## Performance

With the current S24 Ultra and SilkyEvCam HD test pair, two preview-enabled RAW sessions sustained
144.2 MB/s and **156.3 MB/s**. Their session metadata reported no application-side block loss and
no detected EVT3 source-timeline gap. RAW byte throughput is not decoded event rate; definitions are
documented in [Performance](docs/PERFORMANCE.md).

## Project status

- **Stable boundary:** USB connection, EVT3 preview, RAW recording, playback, export, integrity metadata.
- **Experimental boundary:** frequency estimation, calibration, event/RGB fusion, and interpolation.
- **In development:** the event-layer editor described above (in `main` since `v1.0.0`; the phone's keyframe and Follow controls are not yet verified on a device).
- **Device boundary:** only the documented hardware profile is currently supported.

HandyEvent is a research and field-validation tool, not a calibrated measurement or safety-critical
instrument.

## Documentation

The documents below are in Chinese.

- [Getting started](docs/GETTING_STARTED.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Event-layer editor](docs/EVENT_LAYER_EDITOR.md)
- [Device compatibility](docs/DEVICE_COMPATIBILITY.md)
- [Performance](docs/PERFORMANCE.md)
- [Contributing](CONTRIBUTING.md)
- [Privacy](PRIVACY.md)
- [Security](SECURITY.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## Citation

```bibtex
@inproceedings{wang2026evpocket,
  title     = {{EVpocket}: Portable Multimodal Event Capture and On-Phone Processing},
  author    = {Wang, Qingyu and Song, Xingzhen and Zhang, Kaihang and Chen, Kaixu and Xie, Zihang and Tsukada, Masato},
  booktitle = {Asian Conference on Computer Vision (ACCV) Workshops},
  year      = {2026}
}
```

## License and names

Original HandyEvent code is released under [GPL-3.0-only](LICENSE). Third-party libraries, models,
data, vendor material, and trademarks remain subject to their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

HandyEvent is not affiliated with or certified by CenturyArks or Prophesee. Product names identify
compatibility and test scope only.
