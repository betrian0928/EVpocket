"""No-device tests for generic collector command and evidence contracts."""

import shlex
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from run_dagr_npu_followup import (
    Adb, make_instrument_parts, missing_raw_inputs, parse_extra,
    private_artifact_allowed, result_filename, timeout_classification, collect_raw_output,
)


class CapturingAdb(Adb):
    def run(self, *parts, **kwargs):
        return parts


class FollowupCollectorTest(unittest.TestCase):
    def test_class_method_and_extra_values_are_passed_literally(self):
        extra = parse_extra(["inputMode=shape-only", "label=quoted ' value $(cmd)", "output={case}-out"])
        parts = make_instrument_parts("com.example.Test#validateRawCase", "test_n32", "dagrNpuCase", extra)
        remote = CapturingAdb("unused", "unused").shell(*parts)
        self.assertEqual(remote[0], "shell")
        self.assertEqual(shlex.split(remote[1]), parts)
        self.assertIn("com.example.Test#validateRawCase", parts)
        self.assertIn("quoted ' value $(cmd)", parts)
        self.assertIn("test_n32-out", parts)

    def test_custom_result_and_suffix_are_confined_to_result_root(self):
        self.assertEqual(result_filename("a", None, "hybrid"), "a-hybrid.json")
        self.assertEqual(result_filename("a", "{case}-numerical.json", None), "a-numerical.json")
        with self.assertRaises(ValueError):
            result_filename("a", "../outside.json", None)
        with self.assertRaises(ValueError):
            result_filename("a", "/absolute.json", None)

    def test_shape_only_missing_files_require_explicit_generation_contract(self):
        manifest = {"inputs": [{"name": "x", "file": "x.bin", "shape": [2, 3], "dtype": "float32"}]}
        with self.assertRaises(ValueError):
            missing_raw_inputs(manifest, {}, False)
        self.assertEqual(missing_raw_inputs(manifest, {}, True)[0]["name"], "x")
        manifest["inputs_materialized"] = False
        self.assertEqual(len(missing_raw_inputs(manifest, {}, False)), 1)
        self.assertEqual(missing_raw_inputs(manifest, {"x.bin": "hash"}, False), [])

    def test_compile_checkpoint_is_distinguished_from_other_timeouts(self):
        self.assertEqual(timeout_classification({"status": "running", "phase": "session_create"}), "compile_timeout")
        self.assertEqual(timeout_classification({"status": "running", "phase": "measure"}), "instrumentation_timeout")
        self.assertEqual(timeout_classification(None), "instrumentation_timeout")

    def test_profile_collection_cannot_escape_app_results_or_inject_shell(self):
        root = "files/npu_event_gate0/results"
        self.assertTrue(private_artifact_allowed(root + "/test.csv", root))
        self.assertTrue(private_artifact_allowed("/data/user/0/com.example.handyevent/" + root + "/test.csv", root))
        self.assertFalse(private_artifact_allowed(root + "/../../secret", root))
        self.assertFalse(private_artifact_allowed(root + "/test.csv;cat /data/secret", root))
        self.assertFalse(private_artifact_allowed("/data/user/0/other.package/" + root + "/test.csv", root))

    def test_duplicate_or_reserved_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            parse_extra(["mode=a", "mode=b"])
        with self.assertRaises(ValueError):
            parse_extra(["class=com.bad.Test"])
        with self.assertRaises(ValueError):
            make_instrument_parts("com.example.Test#m", "ok", "dagrNpuCase", {"dagrNpuCase": "other"})

    def test_raw_output_uses_fixed_case_path_and_checks_hash_and_bytes(self):
        payload = b"\x00\x00\x80?"
        reads = []
        def read(path):
            reads.append(path)
            return SimpleNamespace(returncode=0, stdout=payload, stderr=b"")
        adb = SimpleNamespace(private_read=read)
        root = "files/npu_event_gate0/results"
        report = {"outputFile": "/data/user/0/com.example.handyevent/" + root + "/a-numerical-output.bin",
                  "outputBytes": 4, "outputSha256": hashlib.sha256(payload).hexdigest(),
                  "outputDtype": "float32", "outputShape": [1]}
        with tempfile.TemporaryDirectory() as temp:
            result = collect_raw_output(adb, report, Path(temp), root, "a", True)
            self.assertEqual(result["status"], "collected")
            self.assertTrue(result["allReportedChecksPassed"])
            self.assertEqual((Path(temp) / "actual-output.bin").read_bytes(), payload)
        self.assertEqual(reads, [root + "/a-numerical-output.bin"])

    def test_raw_output_rejects_other_case_or_unrelated_file(self):
        adb = SimpleNamespace(private_read=lambda _: self.fail("Rejected report path must not be read"))
        with tempfile.TemporaryDirectory() as temp:
            result = collect_raw_output(adb, {"outputFile": "other-numerical-output.bin"}, Path(temp),
                                        "files/npu_event_gate0/results", "a", True)
        self.assertEqual(result["status"], "rejected_reported_path")

    def test_tail_output_uses_distinct_fixed_path_and_rejects_numerical_alias(self):
        payload = b"\x00\x00\x80?"
        reads = []
        def read(path):
            reads.append(path)
            return SimpleNamespace(returncode=0, stdout=payload, stderr=b"")
        root = "files/npu_event_gate0/results"
        report = dict(outputFile=root + "/a-tail-hybrid-output.bin", outputBytes=4,
                      outputSha256=hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as temp:
            adb = SimpleNamespace(private_read=read)
            result = collect_raw_output(adb, report, Path(temp), root, "a", True, "tail-hybrid")
            self.assertEqual(result["status"], "collected")
            report["outputFile"] = root + "/a-numerical-output.bin"
            rejected = collect_raw_output(adb, report, Path(temp), root, "a", True, "tail-hybrid")
            self.assertEqual(rejected["status"], "rejected_reported_path")
        self.assertEqual(reads, [root + "/a-tail-hybrid-output.bin"])


if __name__ == "__main__":
    unittest.main()
