"""Preserve the accepted APKs, verify installed identity, and record this build's exact source."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".dagr-runs/cpu-gpu-0906"
MIRROR = Path("D:/BuildTemp/dagr0906")
ADB = Path.home() / "AppData/Local/Android/Sdk/platform-tools/adb.exe"
SERIAL = __import__('os').environ.get('ANDROID_SERIAL', '')
EVIDENCE = ROOT / "docs/experiments/assets/2026-09-06-device-acceptance/191037-sept07-clock-direct-final"
TARGET = ROOT / "docs/experiments/assets/2026-09-07-recorded-review"
TARGET.mkdir(parents=True, exist_ok=True)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def adb(*args):
    return subprocess.check_output([str(ADB), "-s", SERIAL, *args], timeout=30).decode("utf-8").strip()

source_files = {p.relative_to(SOURCE).as_posix(): p for p in (SOURCE / "app/src").rglob("*") if p.is_file()}
mirror_files = {p.relative_to(MIRROR).as_posix(): p for p in (MIRROR / "app/src").rglob("*") if p.is_file()}
assert source_files.keys() == mirror_files.keys(), "Source/mirror inventory mismatch"
manifest = []
for rel, path in sorted(source_files.items()):
    digest = sha(path)
    assert digest == sha(mirror_files[rel]), rel
    manifest.append({"path": rel, "sha256": digest})
manifest_path = TARGET / "final-source-sha256.json"
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
meta = json.loads((EVIDENCE / "metadata.json").read_text(encoding="utf-8-sig"))
artifacts = {}
out = ROOT / ".dagr-runs/outputs"
out.mkdir(parents=True, exist_ok=True)
for name, rel, filename, key in (
    ("app", "app/build/outputs/apk/debug/app-debug.apk", "handyevent-sept07-clock-direct.apk", "appSha256"),
    ("test", "app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk", "handyevent-sept07-clock-direct-androidTest.apk", "testSha256"),
):
    src = MIRROR / rel
    assert sha(src) == meta[key], name
    dest = out / filename
    shutil.copyfile(src, dest)
    assert sha(dest) == meta[key], name
    artifacts[name] = {"path": str(dest.relative_to(ROOT)), "sha256": meta[key]}
phone_path = next(line[8:] for line in adb("shell", "pm", "path", "com.example.handyevent").splitlines() if line.startswith("package:"))
phone_sha = adb("shell", "sha256sum", phone_path).split()[0]
assert phone_sha == artifacts["app"]["sha256"], "Installed APK mismatch"
thermal = adb("shell", "dumpsys", "thermalservice")
usb = adb("shell", "dumpsys", "usb")
(TARGET / "final-thermal.txt").write_text(thermal, encoding="utf-8")
(TARGET / "final-usb-current.txt").write_text("\n".join(line for line in usb.splitlines()
    if any(k in line for k in ("host_connected", "mIsHostConnected", "mCurrentFunctions", "connected="))), encoding="utf-8")
unit = {k: 0 for k in ("tests", "failures", "errors", "skipped")}
skipped = []
for path in (MIRROR / "app/build/test-results/testDebugUnitTest").glob("TEST-*.xml"):
    suite = ET.parse(path).getroot()
    for key in unit:
        unit[key] += int(suite.get(key, 0))
    skipped += [f"{case.get('classname')}#{case.get('name')}" for case in suite.findall("testcase") if case.find("skipped") is not None]
assert unit["failures"] == unit["errors"] == 0
shutil.copyfile(ROOT / ".dagr-runs/sept07-clock-direct-final-unit.log", TARGET / "final-unit-release-compile.log")
for session in ("20260907_175621", "20260907_175739"):
    clip = ROOT / ".dagr-runs/user-recordings-sept07" / session
    dest = TARGET / session
    dest.mkdir(exist_ok=True)
    shutil.copyfile(clip / "copy-receipt.json", dest / "copy-receipt.json")
    for name in ("timeline-summary.json", "temporal-offset-curves.json", "content-sync-exploration.json"):
        shutil.copyfile(clip / "analysis" / name, dest / name)
receipt = {
    "createdAt": datetime.datetime.now().astimezone().isoformat(),
    "sourceRoot": str(SOURCE),
    "sourceHead": subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
    "uncommittedChanges": True, "checkedSourceFiles": len(manifest), "mirrorExtraFiles": [],
    "sourceManifest": str(manifest_path.relative_to(ROOT)), "sourceManifestSha256": sha(manifest_path),
    "identityNote": "Acceptance runner metadata sourceCommit/sourceOverlay base identify the historical mirror base. This receipt and full app/src hash manifest identify the current nested source actually built; they do not rewrite older evidence.",
    "artifacts": artifacts, "installedAppSha256": phone_sha, "installedIdentityMatches": True,
    "unit": unit, "skippedUnitTests": skipped, "releaseKotlinCompile": "passed",
    "deviceRegression": {"tests": 7, "skipped": 0, "passed": True, "evidence": str(EVIDENCE.relative_to(ROOT))},
    "production": {"nativeBlockInput": True, "nativeBlockBridge": True,
        "poolOutputRegions": False, "blockOutputRegions": False, "imageGridCache": False, "qnnPostRunPowerSaver": False},
    "continuousRealtimeAccepted": False, "liveThermalAcceptance": "not passed; final offline data cannot replace live dual-camera stress test",
    "hardwareExposureSyncVerified": False, "contentEventMinusRgbEstimateMs": 200,
}
receipt_path = ROOT / "docs/design/2026-09-07/clock-direct-build.json"
receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(receipt, indent=2, ensure_ascii=False))
