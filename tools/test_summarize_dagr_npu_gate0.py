"""Receipt-validation and quantile tests for the Gate 0 report."""

import json
from pathlib import Path
import tempfile
import unittest

from summarize_dagr_npu_gate0 import qnn_profile, quantile, read_case, thermal_snapshot


class Gate0SummaryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.round_dir = Path(self.temp.name)
        self.case_id = "a_n32_c19x16_f32_i32"
        self.case = self.round_dir / self.case_id
        self.case.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def write(self, filename, value):
        (self.case / filename).write_text(json.dumps(value), encoding="utf-8")

    def valid(self):
        manifest = {"variant": "a", "shape": {"n": 32, "k": 16, "cin": 19, "cout": 16}}
        samples = [{"index": i, "runNs": (i + 1) * 1000000} for i in range(10)]
        result = {"status": "completed", "benchmarkCompleted": True,
                  "strict": True, "cpuFallbackEnabled": False, "strictSessionCreated": True,
                  "actualProvider": "QNNExecutionProvider", "requestedBackend": "HTP",
                  "qnnOptions": {"backend_path": "libQnnHtp.so", "enable_htp_fp16_precision": "1", "profiling_level": "off"},
                  "case_id": self.case_id, "manifest": manifest,
                  "warmupCount": 5, "warmups": samples[:5], "sampleCount": 10, "samples": samples,
                  "timingSummary": {"medianRunNs": 5500000, "p90RunNs": 9000000}}
        self.write("device-result.json", result)
        self.write("status.json", {"completed": True, "instrumentationPassed": True})
        self.write("manifest.json", manifest)
        return result

    def test_linear_p90_and_device_nearest_rank_are_distinct(self):
        self.valid()
        row = read_case(self.round_dir, self.case_id, {})
        self.assertEqual(row["status"], "completed_strict")
        self.assertEqual(row["timing"]["run"]["median_ms"], 5.5)
        self.assertAlmostEqual(row["timing"]["run"]["p90_ms"], 9.1)
        self.assertEqual(row["timing"]["nearest_rank_p90_ms"], 9.0)
        self.assertTrue(row["timing"]["device_p90_matches_nearest_rank"])
        self.assertAlmostEqual(quantile([1, 3], .5), 2)

    def test_non_strict_completed_receipt_never_exposes_timing(self):
        result = self.valid()
        result["cpuFallbackEnabled"] = True
        self.write("device-result.json", result)
        row = read_case(self.round_dir, self.case_id, {})
        self.assertEqual(row["status"], "invalid_execution_evidence")
        self.assertIsNone(row["timing"])
        self.assertFalse(row["profile"]["eligible_for_interpretation"])

    def test_install_race_is_not_an_operator_failure(self):
        self.valid()
        (self.case / "instrumentation.log").write_text("Failed loading specified test class\nCaused by: ClassNotFoundException", encoding="utf-8")
        row = read_case(self.round_dir, self.case_id, {})
        self.assertEqual(row["status"], "invalid_harness")
        self.assertIsNone(row["timing"])

    def test_missing_or_short_raw_receipt_never_exposes_timing(self):
        result = self.valid()
        result["samples"].pop()
        self.write("device-result.json", result)
        self.assertEqual(read_case(self.round_dir, self.case_id, {})["status"], "incomplete_raw_samples")
        (self.case / "device-result.json").unlink()
        row = read_case(self.round_dir, self.case_id, {})
        self.assertEqual(row["status"], "missing")
        self.assertIsNone(row["timing"])

    def test_thermal_uses_current_hal_not_stale_cache(self):
        path = self.case / "thermal-before.txt"
        path.write_text("Thermal Status: 2\nCached temperatures:\nTemperature{mValue=99.0, mType=0, mName=AP, mStatus=0}\nCurrent temperatures from HAL:\nTemperature{mValue=42.5, mType=0, mName=AP, mStatus=0}\nCurrent cooling devices from HAL:\n", encoding="utf-8")
        result = thermal_snapshot(path)
        self.assertEqual(result["status"], 2)
        self.assertEqual(result["hal_celsius"]["AP"], 42.5)

    def test_profile_preserves_cycles_separately_from_execution_microseconds(self):
        profile = {"qnnProfilePath": "/remote/probe-qnn.csv", "includedInBenchmarkTimings": False}
        path = self.case / "probe-qnn.csv"
        path.write_text("Msg Timestamp,Message,Time,Unit of Measurement,Timing Source,Event Level,Event Identifier\n0,BACKEND,999,US,BACKEND,ROOT,Accelerator (finalize) time\n0,BACKEND,80,CYCLES,BACKEND,ROOT,Accelerator (execute) time (cycles)\n0,BACKEND,12,US,BACKEND,ROOT,Accelerator (execute excluding wait) time\n0,NODE,70,CYCLES,BACKEND,SUB-EVENT,gather (cycles)\n", encoding="utf-8")
        result = qnn_profile({"profile": profile}, self.case)
        self.assertEqual(result["artifact_status"], "parsed")
        self.assertEqual(result["metrics"]["Accelerator (execute) time (cycles) [CYCLES]"]["values"], [80])
        self.assertEqual(result["metrics"]["Accelerator (execute excluding wait) time [US]"]["values"], [12])
        self.assertEqual(result["node_events"][0]["value"], 70)

    def test_short_profile_alias_precedes_original_remote_basename(self):
        profile = {"qnnProfilePath": "/remote/long-name-qnn.csv", "ortProfilePath": "/remote/long-name-ort.json"}
        (self.case / "qnn-profile.csv").write_text("Msg Timestamp,Message,Time,Unit of Measurement,Timing Source,Event Level,Event Identifier\n0,BACKEND,80,CYCLES,BACKEND,ROOT,Accelerator (execute) time (cycles)\n", encoding="utf-8")
        (self.case / "ort-profile.json").write_text("[]", encoding="utf-8")
        result = qnn_profile({"profile": profile}, self.case)
        self.assertEqual(result["artifact_status"], "parsed")
        self.assertEqual(Path(result["source"]).name, "qnn-profile.csv")
        self.assertEqual(Path(result["ort_source"]).name, "ort-profile.json")

    def test_compilation_timeout_and_queue_stop_are_not_operator_failures(self):
        result = self.valid()
        result.update(status="running", phase="session_create", benchmarkCompleted=False)
        self.write("device-result.json", result)
        self.write("status.json", {"completed": False, "timeoutSeconds": 240})
        row = read_case(self.round_dir, self.case_id, {})
        self.assertEqual(row["status"], "compile_timeout")
        self.assertEqual(row["timeout_seconds"], 240)
        self.assertIsNone(row["timing"])
        row = read_case(self.round_dir, self.case_id, {}, {"interruptedCase": self.case_id})
        self.assertEqual(row["status"], "interrupted")
        row = read_case(self.round_dir, self.case_id, {}, {"queuedCasesNotMeasured": [self.case_id]})
        self.assertEqual(row["status"], "not_attempted")
        self.assertIsNone(row["timing"])


if __name__ == "__main__":
    unittest.main()
