"""Isolated resident-pipeline runner; never installs or stops another package.

All writes are limited to the selected build, this task's evidence folder and the
io.github.betrian0928.evpocket package. `preflight` performs device reads only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "io.github.betrian0928.evpocket"
TEST_PACKAGE = PACKAGE + ".test"
PROTECTED_PACKAGES = ("com.example.handyevent", "com.example.handyevent.interframe")
DEFAULT_ADB = Path(shutil.which("adb") or Path.home() / "AppData/Local/Android/Sdk/platform-tools/adb.exe")
METHODS = {
    "correctness": ("residentCorrectnessAcrossStateTransitions", "dagr-resident-correctness.json"),
    "benchmark": ("residentServiceAbbaIncludesAllPreparation", "dagr-resident-service.json"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact(build: Path, folder: str, package: str) -> dict:
    directory = build / "app/build/outputs/apk" / folder
    metadata = json.loads((directory / "output-metadata.json").read_text(encoding="utf-8"))
    if metadata.get("applicationId") != package:
        raise RuntimeError(f"Refusing artifact for {metadata.get('applicationId')!r}; expected {package}")
    entries = metadata["elements"]
    if len(entries) != 1:
        raise RuntimeError("This runner requires one arm64 APK per artifact")
    apk = (directory / entries[0]["outputFile"]).resolve()
    if apk.parent != directory.resolve() or not apk.is_file():
        raise RuntimeError("APK output metadata leaves its build directory or file is absent")
    return {"path": str(apk), "sha256": sha256(apk), "applicationId": package}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "install", "correctness", "benchmark", "all"))
    parser.add_argument("--build", type=Path, required=True, help="An independently built resident package")
    parser.add_argument("--adb", type=Path, default=DEFAULT_ADB)
    parser.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL", "").strip() or None,
                        help="Device serial; defaults to ANDROID_SERIAL when set")
    parser.add_argument("--fixtures", type=Path, default=ROOT / ".dagr-runs/integration-assets",
                        help="Directory containing golden_event_dsec0, golden_rgb_dsec0 and dagr_rgb.onnx")
    parser.add_argument("--run-id", default=time.strftime("resident-%Y%m%d-%H%M%S"))
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if not args.serial or not args.serial.strip():
        parser.error("provide --serial or set ANDROID_SERIAL")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,100}", args.run_id):
        parser.error("run-id must contain only letters, numbers and hyphens")
    if not 60 <= args.timeout <= 3600:
        parser.error("timeout must be in 60..3600 seconds")
    output = ROOT / ".dagr-runs/resident-pipeline/device" / args.run_id
    output.mkdir(parents=True, exist_ok=False)

    def write_json(name: str, value: object) -> None:
        (output / name).write_text(json.dumps(value, indent=2), encoding="utf-8")

    def adb(*parts: str, check: bool = True, timeout: int = 60) -> subprocess.CompletedProcess:
        result = subprocess.run([str(args.adb), "-s", args.serial, *parts],
                                capture_output=True, timeout=timeout, check=False)
        if check and result.returncode:
            message = result.stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"ADB {parts[:3]!r} failed ({result.returncode}): {message}")
        return result

    def text(*parts: str, **kwargs: object) -> str:
        return adb(*parts, **kwargs).stdout.decode("utf-8", errors="replace").strip()

    def identity(package: str, *, required: bool = False) -> dict | None:
        response = adb("shell", "pm", "path", package, check=False)
        lines = response.stdout.decode("utf-8", errors="replace").strip().splitlines()
        if response.returncode or not lines:
            if required:
                raise RuntimeError(f"Required package is not installed: {package}")
            return None
        paths = [line.removeprefix("package:") for line in lines if line.startswith("package:")]
        if not paths or any(not path.startswith("/data/app/") or not path.endswith(".apk")
                            or re.search(r"\s", path) for path in paths):
            raise RuntimeError(f"Unrecognized APK paths for {package}")
        hashes = []
        for path in sorted(paths):
            digest = text("shell", "sha256sum", path).split()[0]
            if not re.fullmatch("[0-9a-f]{64}", digest):
                raise RuntimeError("Invalid APK hash returned by the device")
            hashes.append({"path": path, "sha256": digest})
        return {"package": package, "apks": hashes}

    def thermal_status() -> int:
        dump = text("shell", "dumpsys", "thermalservice")
        match = re.search(r"^Thermal Status:\s*(\d+)\s*$", dump, re.MULTILINE)
        if match is None:
            raise RuntimeError("Cannot determine thermal state")
        return int(match.group(1))

    def idle_report() -> dict:
        if text("get-state") != "device":
            raise RuntimeError("Device is not connected and authorized")
        processes = {pkg: text("shell", "pidof", pkg, check=False) for pkg in PROTECTED_PACKAGES}
        activity = text("shell", "dumpsys", "activity")
        parsed = "ACTIVITY MANAGER" in activity and not activity.startswith("Unknown command:")
        active = [line.strip() for line in activity.splitlines()
                  if re.search(r"ActiveInstrumentation\s*\{|Active instrumentation:", line)]
        protected = {pkg: identity(pkg) for pkg in PROTECTED_PACKAGES}
        return {"serial": args.serial, "protectedProcesses": processes,
                "activityDumpParsed": parsed, "activeInstrumentation": active,
                "protectedPackages": protected, "thermalStatus": thermal_status(),
                "mayRun": parsed and not active and not any(processes.values())}

    try:
        preflight = idle_report()
    except Exception as exc:
        failure = {"runId": args.run_id, "completed": False, "mayRun": False,
                   "error": f"{type(exc).__name__}: {exc}"}
        write_json("preflight.json", failure)
        write_json("receipt.json", {"completed": [], "allRequestedCompleted": False,
                                    "deviceMutationStarted": False, "error": failure["error"]})
        raise
    write_json("preflight.json", preflight)
    if args.action == "preflight":
        print(json.dumps(preflight))
        return
    if not preflight["mayRun"]:
        write_json("receipt.json", {"completed": [], "allRequestedCompleted": False,
                                    "deviceMutationStarted": False,
                                    "error": "another app or instrumentation is active"})
        raise RuntimeError("Another app or instrumentation is active; no device mutation was performed")
    try:
        artifacts = {"app": artifact(args.build, "debug", PACKAGE),
                     "test": artifact(args.build, "androidTest/debug", TEST_PACKAGE)}
    except Exception as exc:
        write_json("receipt.json", {"completed": [], "allRequestedCompleted": False,
                                    "deviceMutationStarted": False,
                                    "error": f"{type(exc).__name__}: {exc}"})
        raise
    write_json("build.json", artifacts)
    protected_before = preflight["protectedPackages"]
    completed: list[str] = []
    receipt = {"completed": completed, "allRequestedCompleted": False, "build": artifacts}
    started_test = False

    def seed_files() -> dict[str, Path]:
        result = {}
        for bundle in ("golden_event_dsec0", "golden_rgb_dsec0"):
            directory = args.fixtures / bundle
            for path in sorted(directory.iterdir()):
                if path.is_file():
                    result[f"{bundle}/{path.name}"] = path
        result["dagr_rgb.onnx"] = args.fixtures / "dagr_rgb.onnx"
        return result

    def device_seed_hashes() -> dict[str, str]:
        # The package and command are constants, not interpolated user paths.
        response = text("shell", "run-as io.github.betrian0928.evpocket sh -c "
                        "'cd files/dagr-rgb && sha256sum golden_event_dsec0/* golden_rgb_dsec0/* dagr_rgb.onnx'",
                        check=False)
        hashes = {}
        for line in response.splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) == 2 and re.fullmatch("[0-9a-f]{64}", parts[0]):
                hashes[parts[1].strip()] = parts[0]
        return hashes

    try:
        if args.action == "install":
            for kind in ("app", "test"):
                result = adb("install", "-r", "-t", artifacts[kind]["path"], timeout=180)
                (output / f"install-{kind}.txt").write_bytes(result.stdout + result.stderr)
            files = seed_files()
            expected = {name: sha256(path) for name, path in files.items()}
            if expected["dagr_rgb.onnx"] != "e0dbff59236769ee178b5a8d29675502495b22c05d68c9c3178e491af8aac8a9":
                raise RuntimeError("RGB fixture model has changed")
            adb("shell", "run-as", PACKAGE, "mkdir", "-p", "files/dagr-rgb")
            existing = device_seed_hashes()
            missing = [name for name, digest in expected.items() if existing.get(name) != digest]
            if missing:
                archive = output / "resident-fixtures.tar"
                with tarfile.open(archive, "w") as tar:
                    for name in missing:
                        tar.add(files[name], arcname=name, recursive=False)
                remote = f"/data/local/tmp/handyevent-resident-{args.run_id}.tar"
                adb("push", str(archive), remote, timeout=180)
                try:
                    adb("shell", "chmod", "644", remote)
                    adb("shell", "run-as", PACKAGE, "tar", "-xf", remote, "-C", "files/dagr-rgb", timeout=180)
                finally:
                    adb("shell", "rm", remote, check=False)
            verified = device_seed_hashes()
            if any(verified.get(name) != digest for name, digest in expected.items()):
                raise RuntimeError("Seeded fixture hashes do not match the independent inputs")
            write_json("seed.json", expected)
            receipt.update(installed=True, verifiedFiles=len(expected), allRequestedCompleted=True)
        else:
            for kind, package in (("app", PACKAGE), ("test", TEST_PACKAGE)):
                installed = identity(package, required=True)
                if len(installed["apks"]) != 1 or installed["apks"][0]["sha256"] != artifacts[kind]["sha256"]:
                    raise RuntimeError(f"Installed {kind} APK does not match this build")
            expected = {name: sha256(path) for name, path in seed_files().items()}
            seeded = device_seed_hashes()
            if any(seeded.get(name) != digest for name, digest in expected.items()):
                raise RuntimeError("Model or fixture identity differs; seed this resident package before running")
            chosen = tuple(METHODS) if args.action == "all" else (args.action,)
            for action in chosen:
                current = idle_report()
                if not current["mayRun"] or current["protectedPackages"] != protected_before:
                    raise RuntimeError("Device ownership or protected package identity changed")
                if current["thermalStatus"] >= 3:
                    raise RuntimeError("Thermal state is severe or above; no test was started")
                method, filename = METHODS[action]
                result = None
                log = None
                test_error = None
                started_test = True
                try:
                    try:
                        log = adb("shell", "am", "instrument", "-w", "-r", "-e", "class",
                                  f"com.example.handyevent.DagrResidentPipelineDeviceTest#{method}",
                                  "-e", "residentRunId", args.run_id,
                                  TEST_PACKAGE + "/androidx.test.runner.AndroidJUnitRunner",
                                  timeout=args.timeout, check=False)
                        (output / f"{method}.log").write_bytes(log.stdout + log.stderr)
                        if log.returncode:
                            test_error = f"instrumentation adb exit={log.returncode}"
                    except subprocess.TimeoutExpired as exc:
                        test_error = f"instrumentation timed out after {args.timeout}s"
                        (output / f"{method}.log").write_bytes(
                            (exc.stdout or b"") + (exc.stderr or b"") + ("\n" + test_error).encode())
                    except OSError as exc:
                        test_error = f"instrumentation could not start: {exc}"
                        (output / f"{method}.log").write_text(test_error, encoding="utf-8")
                finally:
                    try:
                        payload = adb("exec-out", "run-as", PACKAGE, "cat", "files/" + filename,
                                      check=False, timeout=30).stdout
                        candidate = json.loads(payload)
                        if candidate.get("runId") == args.run_id:
                            result = candidate
                            (output / filename).write_bytes(payload)
                    except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError, UnicodeDecodeError) as exc:
                        test_error = test_error or f"could not read current device report: {exc}"
                    if result is None:
                        write_json(filename, {"runId": args.run_id, "completed": False,
                                              "source": "runner; device report missing or stale",
                                              "error": test_error or "current device report missing or stale"})
                ok = (not test_error and log is not None and b"OK (1 test)" in log.stdout
                      and result is not None and result.get("completed") is True)
                write_json(f"{method}-status.json", {"runId": args.run_id, "completed": bool(ok),
                                                    "error": test_error, "deviceReportAvailable": result is not None})
                if not ok:
                    raise RuntimeError(f"{method} failed or returned a missing/stale result; inspect {output}")
                completed.append(method)
            receipt["allRequestedCompleted"] = len(completed) == len(chosen)
    except Exception as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if started_test:
            try:
                adb("shell", "am", "force-stop", PACKAGE, check=False, timeout=30)
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                receipt["stopError"] = str(exc)
        try:
            after = {pkg: identity(pkg) for pkg in PROTECTED_PACKAGES}
            receipt["protectedPackagesUnchanged"] = after == protected_before
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            after = None
            receipt["protectedPackagesUnchanged"] = None
            receipt["identityCheckError"] = str(exc)
        write_json("receipt.json", receipt)
        if after != protected_before and "error" not in receipt:
            raise RuntimeError("Protected package identity changed or could not be verified after the run")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
