#!/usr/bin/env python3
"""Collect isolated NPU numerical/hybrid follow-ups without altering old evidence.

The requested androidTest APK must already be installed. This collector never
installs APKs, never chooses CPU fallback, and does not reinterpret the device
test's numerical or timing scope. Tests must be serialized with other users of
the phone; a timeout force-stops the app after preserving its JSON checkpoint.

Examples (supply --adb, --serial, --models and a fresh --output directory):
  --cases a_golden_n16000_c19x16_f32_i32 \
    --class com.example.handyevent.DagrEventNpuHybridDeviceTest#validateRawCase \
    --result-suffix numerical --arg dagrNpuContextCache=true
  --cases layer2_a_shape_n1482 \
    --class com.example.handyevent.DagrEventNpuHybridDeviceTest#actualPool1ToStrictHtpLayer2AgainstVulkan \
    --result-suffix hybrid --allow-generated-inputs \
    --arg dagrHybridSource=dsec_pool1 --arg dagrNpuSamples=10

For a custom filename use --device-result '{case}-custom.json'. Paths are
relative to the app's files/npu_event_gate0/results directory by default.
Each --arg NAME=VALUE is passed literally; {case} may appear in its value.
Shape-only cases stage and hash all files actually present; missing raw input
files are recorded and require inputs_materialized=false or the explicit flag.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time


APP = "com.example.handyevent"
TEST_APP = APP + ".test"
RUNNER = TEST_APP + "/androidx.test.runner.AndroidJUnitRunner"
SAFE_ID = re.compile(r"[A-Za-z0-9_-]+")
SAFE_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*")
SAFE_CLASS = re.compile(r"[A-Za-z_$][A-Za-z0-9_$.]*(?:#[A-Za-z_$][A-Za-z0-9_$]*)?")
TERMINAL_STATUSES = {"completed", "completed_with_profile_error", "failed", "passed", "error"}


def now_iso():
    return dt.datetime.now().astimezone().isoformat()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value):
    # Atomic checkpoint replacement prevents an interrupted host process from
    # leaving half a JSON receipt. Original source files are never rewritten.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def safe_relative(value: str) -> str:
    path = PurePosixPath(value)
    if (not value or path.is_absolute() or ".." in path.parts or "\\" in value
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in path.parts)):
        raise ValueError("Unsafe relative device path: " + value)
    return path.as_posix()


def parse_extra(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        key, sep, content = value.partition("=")
        if not sep or not SAFE_KEY.fullmatch(key) or key == "class":
            raise ValueError("--arg must be NAME=VALUE with a safe name; class has its own option")
        if key in result:
            raise ValueError("Duplicate --arg: " + key)
        if "\x00" in content or "\n" in content or "\r" in content:
            raise ValueError("Instrumentation values cannot contain NUL or newlines")
        result[key] = content
    return result


def make_instrument_parts(test_class: str, case_id: str, case_arg: str, extra: dict) -> list[str]:
    if not SAFE_CLASS.fullmatch(test_class):
        raise ValueError("Expected fully qualified test class with optional #method")
    if not SAFE_ID.fullmatch(case_id) or not SAFE_KEY.fullmatch(case_arg):
        raise ValueError("Unsafe case id or case argument name")
    if case_arg in extra:
        raise ValueError("Case argument is provided by --case-arg; do not duplicate it with --arg")
    command = ["am", "instrument", "-w", "-r", "-e", "class", test_class,
               "-e", case_arg, case_id]
    for key, value in extra.items():
        command += ["-e", key, value.replace("{case}", case_id)]
    return command + [RUNNER]


def result_filename(case_id: str, template: str | None, suffix: str | None) -> str:
    if template:
        return safe_relative(template.replace("{case}", case_id))
    if suffix:
        if not SAFE_ID.fullmatch(suffix):
            raise ValueError("Unsafe --result-suffix")
        return f"{case_id}-{suffix}.json"
    return case_id + ".json"


def decode(value):
    if value is None:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


class Adb:
    def __init__(self, executable: str, serial: str):
        self.prefix = [executable, "-s", serial]

    def run(self, *parts, timeout=60, check=True):
        result = subprocess.run(self.prefix + list(parts), capture_output=True, timeout=timeout)
        if check and result.returncode:
            raise RuntimeError(f"adb exit {result.returncode}: " + decode(result.stderr or result.stdout).strip())
        return result

    def shell(self, *parts, timeout=60, check=True):
        # adb shell itself reassembles remote arguments. Quote each POSIX word
        # explicitly, even though the local subprocess always uses shell=False.
        return self.run("shell", shlex.join(str(part) for part in parts), timeout=timeout, check=check)

    def text(self, *parts, **kwargs):
        return decode(self.shell(*parts, **kwargs).stdout)

    def private_read(self, path: str, timeout=60):
        # This sends a fixed command with a validated/private path, not a local
        # filesystem copy or an untrusted shell expression.
        return self.run("exec-out", "run-as", APP, "cat", path, timeout=timeout, check=False)


def package_identity(adb: Adb, package: str) -> list[dict]:
    lines = adb.text("pm", "path", package).splitlines()
    paths = [line.removeprefix("package:").strip() for line in lines if line.startswith("package:")]
    if not paths:
        raise RuntimeError("Required package is not installed: " + package)
    files = []
    for path in paths:
        text = adb.text("sha256sum", path)
        digest = text.split()[0] if text.split() else ""
        if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise RuntimeError("Could not hash installed APK: " + path)
        files.append({"path": path, "sha256": digest.lower()})
    return files


def primary_apk_hash(identity: list[dict]) -> str:
    return next((item["sha256"] for item in identity if item["path"].endswith("/base.apk")), identity[0]["sha256"])


def source_files(source: Path) -> dict[str, str]:
    root = source.resolve()
    hashes = {}
    for path in sorted(source.rglob("*")):
        if path.is_file():
            if not path.resolve().is_relative_to(root):
                raise ValueError("Case file escapes source directory: " + str(path))
            name = safe_relative(path.relative_to(source).as_posix())
            hashes[name] = sha256(path)
    return hashes


def missing_raw_inputs(manifest: dict, files: dict, allow_generated: bool) -> list[dict]:
    missing = []
    for spec in manifest.get("inputs", []):
        name = spec.get("file")
        if name:
            name = safe_relative(name)
        if not name or name not in files:
            missing.append({"name": spec.get("name"), "file": name, "shape": spec.get("shape"), "dtype": spec.get("dtype")})
    if missing and not (allow_generated or manifest.get("inputs_materialized") is False):
        raise ValueError("Raw inputs are missing; use --allow-generated-inputs only for a test that explicitly generates them")
    return missing


def verify_staged_files(adb: Adb, case_root: str, case_id: str, hashes: dict):
    for name, expected in hashes.items():
        remote = f"{case_root}/{case_id}/{name}"
        output = adb.text("run-as", APP, "sha256sum", remote)
        actual = output.split()[0] if output.split() else ""
        if actual.lower() != expected:
            raise RuntimeError(f"Staged device file SHA256 mismatch: {case_id}/{name}")


def result_checkpoint(adb: Adb, remote: str):
    read = adb.private_read(remote)
    if read.returncode:
        return None, decode(read.stdout) + decode(read.stderr)
    text = decode(read.stdout)
    try:
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Device receipt must be a JSON object")
        return value, None
    except ValueError as error:
        return None, str(error) + ": " + text[:4000]


def phase_from(device: dict | None):
    if not device:
        return None
    return device.get("phase") or device.get("stage")


def timeout_classification(device: dict | None) -> str:
    phase = str(phase_from(device) or "").lower()
    return "compile_timeout" if any(word in phase for word in ("session_create", "session_creation", "compile")) else "instrumentation_timeout"


def profile_paths(value, location=""):
    if isinstance(value, dict):
        for key, child in value.items():
            child_location = location + "." + key if location else key
            if key in ("ortProfilePath", "qnnProfilePath") and isinstance(child, str):
                yield key, child, child_location
            yield from profile_paths(child, child_location)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from profile_paths(child, location + f"[{index}]")


def private_artifact_allowed(path: str, result_root: str) -> bool:
    # Accept either run-as-relative paths or the app's concrete /data/user or
    # /data/data equivalent, always confined to this test's results directory.
    roots = [result_root + "/", f"/data/user/0/{APP}/{result_root}/", f"/data/data/{APP}/{result_root}/"]
    return (re.fullmatch(r"[A-Za-z0-9_./:-]+", path) is not None
            and ".." not in PurePosixPath(path).parts and any(path.startswith(root) for root in roots))


def collect_profiles(adb: Adb, device: dict, target: Path, result_root: str):
    records, counts, seen = [], {}, set()
    for key, path, location in profile_paths(device):
        if path in seen:
            continue
        seen.add(path)
        if not private_artifact_allowed(path, result_root):
            records.append({"key": location, "remote": path, "status": "outside_allowed_result_root"})
            continue
        prefix, ext = ("qnn-profile", ".csv") if key == "qnnProfilePath" else ("ort-profile", ".json")
        counts[prefix] = counts.get(prefix, 0) + 1
        suffix = "" if counts[prefix] == 1 else "-" + str(counts[prefix])
        filename = prefix + suffix + ext
        read = adb.private_read(path)
        record = {"key": location, "remote": path, "local": filename, "adbExitCode": read.returncode}
        if read.returncode == 0:
            (target / filename).write_bytes(read.stdout)
            record.update(status="collected", bytes=len(read.stdout), sha256=sha256(target / filename))
        else:
            record.update(status="unavailable", error=decode(read.stderr or read.stdout))
        records.append(record)
    return records


def output_records(value, location=""):
    if isinstance(value, dict):
        if "outputFile" in value:
            yield value, location
        for key, child in value.items():
            yield from output_records(child, location + "." + key if location else key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from output_records(child, location + f"[{index}]")


def collect_raw_output(adb: Adb, device: dict, target: Path, result_root: str,
                       case_id: str, numerical_test: bool, output_kind: str = "numerical") -> dict | None:
    """Pull only the case-bound output selected by the test class, not report paths."""
    if output_kind not in ("numerical", "tail-hybrid"):
        raise ValueError("Unsupported fixed raw output kind")
    declarations = list(output_records(device))
    if not declarations and not numerical_test:
        return None
    filename = case_id + "-" + output_kind + "-output.bin"
    relative = result_root + "/" + filename
    allowed = {filename, relative, f"/data/user/0/{APP}/{relative}", f"/data/data/{APP}/{relative}"}
    record = {"remote": relative, "local": "actual-output.bin", "scope": "Case-bound raw float32 numerical output"}
    declarations = declarations or [({}, "fixed " + output_kind + " test filename")]
    for declaration, location in declarations:
        reported = declaration.get("outputFile")
        if reported is not None and reported not in allowed:
            return dict(record, status="rejected_reported_path", reportedPath=reported, declaration=location)
    # The command uses the fixed expected relative path even if the report
    # supplies an allowed absolute alias.
    read = adb.private_read(relative)
    if read.returncode:
        return dict(record, status="unavailable", adbExitCode=read.returncode, error=decode(read.stderr or read.stdout))
    path = target / "actual-output.bin"
    path.write_bytes(read.stdout)
    digest = sha256(path)
    checks = []
    for declaration, location in declarations:
        declared_bytes, declared_sha = declaration.get("outputBytes"), declaration.get("outputSha256")
        check = {"declaration": location, "reportedPath": declaration.get("outputFile"),
                 "declaredBytes": declared_bytes, "declaredSha256": declared_sha,
                 "bytesMatch": declared_bytes == len(read.stdout) if declared_bytes is not None else None,
                 "sha256Matches": declared_sha.lower() == digest if isinstance(declared_sha, str) else None,
                 "dtype": declaration.get("outputDtype"), "shape": declaration.get("outputShape")}
        checks.append(check)
    verified = all(check["bytesMatch"] is not False and check["sha256Matches"] is not False for check in checks)
    record.update(status="collected" if verified else "identity_mismatch", bytes=len(read.stdout), sha256=digest,
                  declarations=checks, allReportedChecksPassed=verified)
    return record


def collect_case(adb: Adb, args, case_id: str, extra: dict) -> dict:
    source = args.models / case_id
    source_manifest = source / "manifest.json"
    if not source_manifest.is_file():
        raise FileNotFoundError(source_manifest)
    manifest = json.loads(source_manifest.read_text(encoding="utf-8-sig"))
    target = args.output / case_id
    target.mkdir(exist_ok=False)
    (target / "manifest.json").write_bytes(source_manifest.read_bytes())
    hashes = source_files(source)
    missing = missing_raw_inputs(manifest, hashes, args.allow_generated_inputs)
    write_json(target / "input-sha256.json", hashes)
    status = {"collector_schema_version": 1, "kind": "dagr_npu_followup", "case": case_id,
              "testClass": args.test_class, "startedAt": now_iso(), "completed": False,
              "instrumentationPassed": False, "phase": "staging", "manifestSha256": hashes["manifest.json"],
              "missingRawInputs": missing, "generatedInputsAllowed": bool(missing),
              "sourceFiles": len(hashes), "scope": "Transport/evidence receipt only; retain device-specific timing and numerical scope."}
    write_json(target / "status.json", status)
    staging_start = time.monotonic()
    if not args.skip_stage:
        temporary = "/data/local/tmp/dagr_npu_followup"
        adb.shell("mkdir", "-p", temporary)
        adb.run("push", str(source), temporary + "/", timeout=args.stage_timeout)
        adb.shell("run-as", APP, "mkdir", "-p", args.case_root)
        adb.shell("run-as", APP, "cp", "-R", temporary + "/" + case_id, args.case_root + "/", timeout=args.stage_timeout)
    verify_staged_files(adb, args.case_root, case_id, hashes)
    status.update(stagingSeconds=time.monotonic() - staging_start, stagedFilesSha256Verified=True,
                  phase="instrumentation", requestedArgs={args.case_arg: case_id, **{k: v.replace("{case}", case_id) for k, v in extra.items()}})
    result_name = result_filename(case_id, args.device_result, args.result_suffix)
    remote_result = args.result_root + "/" + result_name
    status["deviceResultPath"] = remote_result
    adb.shell("run-as", APP, "mkdir", "-p", args.result_root)
    adb.shell("run-as", APP, "rm", "-f", remote_result)
    (target / "thermal-before.txt").write_text(adb.text("dumpsys", "thermalservice"), encoding="utf-8")
    device_start = adb.text("date", "+%m-%d_%H:%M:%S.000").strip().replace("_", " ")
    write_json(target / "status.json", status)
    command = make_instrument_parts(args.test_class, case_id, args.case_arg, extra)
    device = None
    timed_out = False
    try:
        call = adb.shell(*command, timeout=args.timeout, check=False)
        output = decode(call.stdout) + decode(call.stderr)
        status.update(adbExitCode=call.returncode, instrumentationPassed=(
            call.returncode == 0 and bool(re.search(r"OK \(\d+ tests?\)", output)) and "INSTRUMENTATION_CODE: -1" in output))
    except subprocess.TimeoutExpired as error:
        timed_out = True
        output = decode(error.stdout) + decode(error.stderr)
        # Copy the most recent device JSON before force-stop. It may be a
        # running compile checkpoint, not a failed support check or a timing.
        device, checkpoint_error = result_checkpoint(adb, remote_result)
        if device:
            write_json(target / "timeout-checkpoint.json", device)
        status.update(timeoutSeconds=args.timeout, status=timeout_classification(device),
                      checkpointPhase=phase_from(device), checkpointError=checkpoint_error,
                      timeoutScope="Host instrumentation deadline; partial checkpoint is not a completed latency or support result.")
        adb.shell("am", "force-stop", APP, check=False)
    (target / "instrumentation.log").write_text(output, encoding="utf-8")
    logcat = adb.run("logcat", "-d", "-v", "threadtime", "-T", device_start, check=False)
    (target / "logcat.txt").write_text(decode(logcat.stdout) + decode(logcat.stderr), encoding="utf-8")
    (target / "thermal-after.txt").write_text(adb.text("dumpsys", "thermalservice"), encoding="utf-8")
    latest_device, read_error = result_checkpoint(adb, remote_result)
    device = latest_device or device
    if device:
        write_json(target / "device-result.json", device)
        status.update(deviceStatus=device.get("status"), checkpointPhase=phase_from(device),
                      deviceResult=device, deviceResultSha256=sha256(target / "device-result.json"))
        reported_manifest = device.get("manifestSha256")
        if reported_manifest is not None:
            status["deviceManifestSha256Matches"] = reported_manifest == hashes["manifest.json"]
        status["artifacts"] = collect_profiles(adb, device, target, args.result_root)
        raw_output = collect_raw_output(adb, device, target, args.result_root, case_id,
                                        args.test_class.endswith(("#validateRawCase", "#pairedFullTail")),
                                        "tail-hybrid" if args.test_class.endswith("#pairedFullTail") else "numerical")
        if raw_output is not None:
            status["artifacts"].append(raw_output)
            status["rawOutput"] = raw_output
        # A timeout remains a timeout even if a race produces a final device
        # JSON: no passing host instrumentation receipt was observed.
        if not timed_out:
            status["completed"] = device.get("status") in TERMINAL_STATUSES
            status["status"] = "finished" if status["completed"] else "device_incomplete"
            if raw_output is not None and raw_output["status"] != "collected" and status["completed"]:
                status.update(completed=False, status="raw_output_not_verified")
    else:
        status["missingDeviceResult"] = read_error
        if not timed_out:
            status["status"] = "missing_device_result"
    status.update(phase="collector_finished", endedAt=now_iso())
    write_json(target / "artifact-index.json", status.get("artifacts", []))
    write_json(target / "status.json", status)
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adb", required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--class", dest="test_class", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device-result", help="Filename relative to result root, optionally containing {case}")
    group.add_argument("--result-suffix", help="Select {case}-SUFFIX.json, e.g. numerical, hybrid or tail-hybrid")
    parser.add_argument("--arg", action="append", default=[], help="Repeat NAME=VALUE; passed literally to instrumentation")
    parser.add_argument("--case-arg", default="dagrNpuCase")
    parser.add_argument("--case-root", default="files/npu_event_gate0")
    parser.add_argument("--result-root", default="files/npu_event_gate0/results")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--stage-timeout", type=int, default=240)
    parser.add_argument("--skip-stage", action="store_true", help="Reuse only after verifying every existing source file SHA256 on device")
    parser.add_argument("--allow-generated-inputs", action="store_true", help="The chosen test intentionally generates omitted raw inputs from shape/dynamic fixtures")
    args = parser.parse_args(argv)
    extra = parse_extra(args.arg)
    args.case_root, args.result_root = safe_relative(args.case_root), safe_relative(args.result_root)
    if args.timeout <= 0 or args.stage_timeout <= 0:
        parser.error("Timeouts must be positive")
    for case_id in args.cases:
        make_instrument_parts(args.test_class, case_id, args.case_arg, extra)
        result_filename(case_id, args.device_result, args.result_suffix)
    if len(args.cases) != len(set(args.cases)):
        parser.error("Duplicate case identifiers would overwrite evidence")
    if (args.output / "run-identity.json").exists():
        parser.error("Use a fresh --output directory; an existing run identity will not be overwritten")
    args.output.mkdir(parents=True, exist_ok=True)
    adb = Adb(args.adb, args.serial)
    packages = {package: package_identity(adb, package) for package in (APP, TEST_APP)}
    identity = {"collector_schema_version": 1, "kind": "dagr_npu_followup", "startedAt": now_iso(),
                "commandCases": args.cases, "testClass": args.test_class, "instrumentationArgs": extra,
                "caseArgument": args.case_arg, "resultFilenameTemplate": args.device_result,
                "resultSuffix": args.result_suffix, "caseRoot": args.case_root, "resultRoot": args.result_root,
                "timeoutSeconds": args.timeout, "scriptSha256": sha256(__file__), "serial": args.serial,
                "fingerprint": adb.text("getprop", "ro.build.fingerprint").strip(),
                "installedPackagesBefore": packages, "appSha256": primary_apk_hash(packages[APP]),
                "testApkSha256": primary_apk_hash(packages[TEST_APP]),
                "installedAppUnchanged": None, "installedTestApkUnchanged": None,
                "scope": "Generic evidence collector; numerical/HTP/hybrid acceptance is defined by the selected device test."}
    write_json(args.output / "run-identity.json", identity)
    summaries = []
    try:
        for case_id in args.cases:
            status = collect_case(adb, args, case_id, extra)
            summaries.append(status)
            write_json(args.output / "summary.json", summaries)
            print(json.dumps({"case": case_id, "collectorStatus": status.get("status"),
                              "deviceStatus": status.get("deviceStatus"), "instrumentationPassed": status.get("instrumentationPassed"),
                              "checkpointPhase": status.get("checkpointPhase"), "result": status.get("deviceResultPath")}), flush=True)
    except BaseException as error:
        identity["collectorError"] = {"type": type(error).__name__, "message": str(error)}
        if "case_id" in locals():
            case_status_path = args.output / case_id / "status.json"
            if case_status_path.is_file():
                case_status = json.loads(case_status_path.read_text(encoding="utf-8"))
                case_status.update(collectorError=identity["collectorError"], completed=False,
                                   status="interrupted" if isinstance(error, KeyboardInterrupt) else "collector_error",
                                   endedAt=now_iso())
                write_json(case_status_path, case_status)
        raise
    finally:
        identity["endedAt"] = now_iso()
        try:
            after = {package: package_identity(adb, package) for package in (APP, TEST_APP)}
            identity.update(installedPackagesAfter=after, installedAppUnchanged=after[APP] == packages[APP],
                            installedTestApkUnchanged=after[TEST_APP] == packages[TEST_APP])
        except Exception as error:
            identity["finalPackageIdentityError"] = str(error)
        write_json(args.output / "run-identity.json", identity)
    if identity["installedAppUnchanged"] is not True or identity["installedTestApkUnchanged"] is not True:
        raise RuntimeError("Application/test APK identity changed or could not be verified; inspect run-identity.json")


if __name__ == "__main__":
    main()
