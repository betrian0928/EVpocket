# Changelog

All notable changes will be documented here.

## [Unreleased] - event-layer editor

### Added

- Event-layer editor: rules assign every event to a layer, and layers can be shown or hidden. Edits
  are rules stored in `layers.json` next to the RAW, which is never rewritten. See
  `docs/EVENT_LAYER_EDITOR.md`.
- `:core`, a pure-JVM module shared by the phone and the PC: layers, rules, edit commands, tap
  selection, keyframes and Follow, seekable playback, EVT3 decoding (also span-parallel), MLPF
  denoising with a per-recording verdict cache, automatic layering, the IMU motion field, and the
  `evlayers` command line.
- `:desktop`, a PC app (Compose Multiplatform Desktop) on the same core: open a RAW, play it,
  colour it by layer, edit it (tap, box, cut, isolate, label), add keyframes and Follow an object,
  edit rule spans on a lane timeline, and run suppliers.
- Phone playback edit mode: tap and box selection, time windows, cut / isolate / label, the A/B
  view, colour by layer, undo / redo, automatic layering and the IMU motion field. Its keyframe and
  Follow controls have not yet been verified on a device.
- Python suppliers listed in `tools/suppliers.json`: the contrast-maximisation motion field
  (`tools/motion_field_fit.py`), with `tools/evt3_layers.py`.
- JetBrains Mono (OFL-1.1) for the updated phone UI.

### Changed

- The phone UI uses a new HUD-style theme.
- `PlaybackEngine`, `Evt3Decoder`, `MlpfEventDenoiser` and the algorithm contracts moved from `app`
  to `core`.
- CI also runs `:core:test` and `:desktop:test`.

## [1.0.0] - accompanying the AECV 2026 paper

### Changed

- Public application ID `io.github.betrian0928.evpocket` and display name EVpocket; version 1.0.0.
- Qualcomm QNN is an opt-in build (`-Pevpocket.qnn=true`); the default APK runs the DAGr RGB
  branch on XNNPACK or the CPU and contains no proprietary Qualcomm libraries.
- Release builds are signed from `keystore.properties` or `EVPOCKET_*` environment variables.
- Android backup is disabled (`allowBackup="false"`) so recordings and device settings stay local.
- Third-party notices cover the DAGr port and weights (GPL-3.0; DSEC, CC BY-SA 4.0), the RVT export
  scripts (MIT) and the optional QNN runtime.

### Removed

- Raw device logs, per-run experiment evidence, internal experiment and design notes, and the
  exported RVT-T ONNX files.

## [Unreleased before 1.0.0]

### Added

- Android USB 3.x capture path for a verified CenturyArks SilkyEvCam HD / EvC4A profile.
- EVT3 preview, RAW/MP4 recording, integrity metadata, playback, gallery, and local WiFi export.
- Device compatibility diagnostics and a fail-closed transport adapter boundary.
- P0 vibration-frequency measurement with bounded algorithm isolation from the USB/RAW path.
- Event/RGB calibration tools, ROI, bias, ERC controls, and experimental event-assisted interpolation.
- Open-source release documentation, issue templates, and CI workflow.

### Known limitations

- Only one CenturyArks hardware profile is verified for connection.
- Prophesee EVK4 is recognized but its Treuzell transport is not implemented.
- P0 frequency results are experimental and are not a calibrated industrial measurement.
- The bundled project-trained YOLOv8 model remains subject to the applicable Ultralytics license.
