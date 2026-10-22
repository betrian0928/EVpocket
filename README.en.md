# EVpocket (HandyEvent)

[简体中文](README.md) · English

> This repository holds the application source and measurement tools for the paper **EVpocket: Portable Multimodal Event Capture and On-Phone Processing** (AECV 2026, ACCV 2026 Workshop). All phone measurements in the paper were taken on a Samsung Galaxy S24 Ultra (Snapdragon 8 Gen 3). The code keeps its development name, HandyEvent.

> **News (October 2026):** the paper has been accepted at [AECV 2026](https://keio-univ.notion.site/Call-for-Papers-AECV-2026-0d7ccea98d4d4b18947048d81ba46937), the ACCV 2026 Workshop on Advances in Event-based Computer Vision (15 December 2026, Osaka, Japan), and will appear in the ACCV 2026 workshop proceedings.

**HandyEvent** is an Android field toolkit for event cameras. A phone connects directly to an
event camera over USB 3.x and provides preview, RAW recording, playback, export, sensor controls,
and on-device algorithm experiments without a laptop.

The current implementation is validated with the **CenturyArks SilkyEvCam HD / EvC4A**
(Sony IMX636, 1280×720). The first public release is `v1.0.0`, matching the paper.

## Capabilities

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
- **Device boundary:** only the documented hardware profile is currently supported.

HandyEvent is a research and field-validation tool, not a calibrated measurement or safety-critical
instrument.

## Documentation

- [Getting started](docs/GETTING_STARTED.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Device compatibility](docs/DEVICE_COMPATIBILITY.md)
- [Performance](docs/PERFORMANCE.md)
- [Contributing](CONTRIBUTING.md)
- [Privacy](PRIVACY.md)
- [Security](SECURITY.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## License and names

Original HandyEvent code is released under [GPL-3.0-only](LICENSE). Third-party libraries, models,
data, vendor material, and trademarks remain subject to their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

HandyEvent is not affiliated with or certified by CenturyArks or Prophesee. Product names identify
compatibility and test scope only.
