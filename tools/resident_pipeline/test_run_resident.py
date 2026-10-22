"""Host-only tests: no ADB process or Android device is contacted."""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("run_resident", Path(__file__).with_name("run_resident.py"))
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class ResidentRunnerFailureTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="resident-runner-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.build = self.root / "build"
        self.hashes = {}
        for kind, folder, package in (("app", "debug", runner.PACKAGE),
                                      ("test", "androidTest/debug", runner.TEST_PACKAGE)):
            out = self.build / "app/build/outputs/apk" / folder
            out.mkdir(parents=True)
            apk = out / "one.apk"
            apk.write_bytes(kind.encode())
            (out / "output-metadata.json").write_text(json.dumps({
                "applicationId": package, "elements": [{"outputFile": "one.apk"}]}))
            self.hashes[package] = runner.sha256(apk)
        self.assets = self.root / "explicit-fixtures"
        self.seed = {}
        for bundle in ("golden_event_dsec0", "golden_rgb_dsec0"):
            directory = self.assets / bundle
            directory.mkdir(parents=True)
            path = directory / "one.bin"
            path.write_bytes(bundle.encode())
            self.seed[f"{bundle}/one.bin"] = runner.sha256(path)
        model = self.assets / "dagr_rgb.onnx"
        model.write_bytes(b"test-only model; never uploaded")
        self.seed[model.name] = runner.sha256(model)

    def fake_adb(self, failure, stops):
        def run(command, **kwargs):
            self.assertEqual(command[1:3], ["-s", "TEST-DEVICE"])
            parts = command[3:]
            result = lambda data=b"", code=0: subprocess.CompletedProcess(command, code, data, b"")
            if parts == ["get-state"]:
                return result(b"device\n")
            if parts[:2] == ["shell", "pidof"]:
                return result(code=1)
            if parts == ["shell", "dumpsys", "activity"]:
                return result(b"ACTIVITY MANAGER\n")
            if parts == ["shell", "dumpsys", "thermalservice"]:
                return result(b"Thermal Status: 0\n")
            if parts[:3] == ["shell", "pm", "path"]:
                package = parts[3]
                if package in self.hashes:
                    return result(f"package:/data/app/{package}/base.apk\n".encode())
                return result(code=1)
            if parts[:2] == ["shell", "sha256sum"]:
                package = parts[2].split("/")[3]
                return result(f"{self.hashes[package]}  {parts[2]}\n".encode())
            if len(parts) == 2 and parts[1].startswith("run-as io.github.betrian0928.evpocket sh"):
                return result("\n".join(f"{digest}  {name}" for name, digest in self.seed.items()).encode())
            if parts[:3] == ["shell", "am", "instrument"]:
                if failure == "timeout":
                    raise subprocess.TimeoutExpired(command, 900, output=b"partial instrumentation output\n")
                return result(b"INSTRUMENTATION_FAILED: deliberate host-only test\n", 1)
            if parts[:2] == ["exec-out", "run-as"]:
                if failure == "stale":
                    return result(json.dumps({"runId": "previous-run", "completed": True}).encode())
                return result(code=1)
            if parts[:3] == ["shell", "am", "force-stop"]:
                stops.append(parts[3])
                return result()
            self.fail(f"Unexpected ADB action in host test: {parts!r}")
        return run

    def test_failure_keeps_logs_incomplete_report_and_receipt(self):
        for failure in ("nonzero", "timeout", "stale"):
            with self.subTest(failure=failure):
                stops = []
                arguments = ["run_resident.py", "correctness", "--build", str(self.build),
                             "--serial", "TEST-DEVICE", "--fixtures", str(self.assets), "--run-id", failure]
                with patch.object(runner, "ROOT", self.root), patch.object(sys, "argv", arguments), \
                        patch.object(runner.subprocess, "run", self.fake_adb(failure, stops)):
                    with self.assertRaises(RuntimeError):
                        runner.main()
                evidence = self.root / ".dagr-runs/resident-pipeline/device" / failure
                method = runner.METHODS["correctness"][0]
                self.assertTrue((evidence / f"{method}.log").read_text())
                report = json.loads((evidence / "dagr-resident-correctness.json").read_text())
                self.assertIs(report["completed"], False)
                self.assertEqual(report["runId"], failure)
                receipt = json.loads((evidence / "receipt.json").read_text())
                self.assertIs(receipt["allRequestedCompleted"], False)
                self.assertIs(receipt["protectedPackagesUnchanged"], True)
                self.assertIn("error", receipt)
                self.assertEqual(stops, [runner.PACKAGE])

    def test_wrong_application_id_is_rejected(self):
        with self.assertRaises(RuntimeError):
            runner.artifact(self.build, "debug", "com.example.handyevent")

    def test_serial_requires_an_argument_or_environment_value(self):
        arguments = ["run_resident.py", "preflight", "--build", str(self.build), "--run-id", "environment"]
        with patch.object(runner, "ROOT", self.root), patch.object(sys, "argv", arguments), \
                patch.dict(runner.os.environ, {"ANDROID_SERIAL": ""}), \
                patch.object(runner.subprocess, "run") as adb, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as rejected:
                runner.main()
            self.assertEqual(rejected.exception.code, 2)
            adb.assert_not_called()
        with patch.object(runner, "ROOT", self.root), patch.object(sys, "argv", arguments), \
                patch.dict(runner.os.environ, {"ANDROID_SERIAL": "TEST-DEVICE"}), \
                patch.object(runner.subprocess, "run", self.fake_adb(None, [])), redirect_stdout(io.StringIO()):
            runner.main()
        preflight = json.loads((self.root / ".dagr-runs/resident-pipeline/device/environment/preflight.json")
                               .read_text())
        self.assertEqual(preflight["serial"], "TEST-DEVICE")


if __name__ == "__main__":
    unittest.main()
