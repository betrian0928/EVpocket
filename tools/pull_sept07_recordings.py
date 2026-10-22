"""Preserve the two user-authorized recordings with byte-safe ADB transport."""
import hashlib
import json
import pathlib
import subprocess
import time

ADB = "adb"
ROOT = pathlib.Path(__file__).resolve().parents[1] / ".dagr-runs/user-recordings-sept07"
ROOT.mkdir(parents=True, exist_ok=True)
for session in ("20260907_175621", "20260907_175739"):
    dest = ROOT / session
    dest.mkdir(exist_ok=True)
    receipt = {"session": session, "files": [], "copied_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for name in ("meta.json", "rgb.mp4", "imu.bin", "events.raw"):
        remote = f"files/recordings/{session}/{name}"
        expected = subprocess.check_output([ADB, "-s", __import__("os").environ["ANDROID_SERIAL"], "shell", "run-as", "com.example.handyevent", "sha256sum", remote], text=True).split()[0]
        target = dest / name
        if not target.exists() or hashlib.file_digest(target.open("rb"), "sha256").hexdigest() != expected:
            temporary = target.with_suffix(target.suffix + ".partial")
            with temporary.open("wb") as out:
                subprocess.run([ADB, "-s", __import__("os").environ["ANDROID_SERIAL"], "exec-out", "run-as", "com.example.handyevent", "cat", remote], stdout=out, check=True)
            actual = hashlib.file_digest(temporary.open("rb"), "sha256").hexdigest()
            if actual != expected:
                raise RuntimeError(f"Copy hash mismatch: {remote}")
            temporary.replace(target)
        receipt["files"].append({"name": name, "bytes": target.stat().st_size, "sha256": expected})
        print(json.dumps(receipt["files"][-1]), flush=True)
    (dest / "copy-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
