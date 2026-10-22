"""Accounting and evidence-boundary regressions for follow-up summaries."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import summarize_dagr_npu_followup as followup


class FollowupSummaryTests(unittest.TestCase):
    @staticmethod
    def full_row():
        hybrid = {key: 1 for key in followup.FULL_HYBRID_COMPONENTS}
        hybrid.update(geometryAndHeapPackNs=5, hostReadyNs=9, hostPackNs=6, hybridWallNs=14,
                      **{key: 1 for key in followup.GEOMETRY_CHILDREN})
        stages = [dict(stage=name, wallNs=wall) for name, wall in
                  (("block1", 1), ("pool1_image", 1), ("layer2", 3), ("image_sample2_alloc", 1),
                   ("image_sample2_sample", 1), ("image_sample2", 2), ("pool2", 1))]
        return dict(index=0, order="Vulkan,hybrid", hybrid=hybrid,
                    vulkan=dict(vulkanWallNs=12, pipelineWallNs=10, stages=stages))

    def test_full_fixture_disjoint_wall_aliases_and_order(self):
        row = self.full_row()
        device = dict(samples=[row], firstArm="baseline", outputFile="test-output.bin")
        self.assertEqual(followup.kind_of(device, {}), "actual_fixture_full_hybrid")
        actual = followup.sample_summary(device, "actual_fixture_full_hybrid")["per_sample"][0]
        self.assertEqual(actual["pairedDeltaNs"], 2)
        self.assertEqual(actual["geometryUnassignedNs"], 1)
        self.assertEqual(actual["baseline_ledger"]["tailExclusiveWallNs"], 6)
        row["hybrid"]["hybridWallNs"] += row["hybrid"]["hostPackNs"]
        with self.assertRaises(followup.InvalidEvidence):
            followup.sample_summary(device, "actual_fixture_full_hybrid")
        row = self.full_row()
        with self.assertRaises(followup.InvalidEvidence):
            followup.sample_summary(dict(samples=[row], firstArm="candidate"), "actual_fixture_full_hybrid")

    def test_generated_audit_must_cover_inputs_and_original_pool_members(self):
        audits = []
        for pool in range(1, 5):
            audits.append(dict(pool=pool, topologyMatchesFullVulkan=True, positions=dict(maxAbs=0),
                               imageOrPool1Features=dict(normalizedMaxAbs=0),
                               membership=dict(inverseAndCountsMatch=True, membersWritten=10, inputNodes=10,
                                               maxActualMembers=3, memberCapacity=4)))
        data = dict(timingLedger=dict(disjointHybridComponents=list(followup.FULL_HYBRID_COMPONENTS),
                                      geometryAndHeapPackChildren=list(followup.GEOMETRY_CHILDREN)),
                    noDeepConvolutionBeforeNpu=True, neighborhoodSearchChanged=False, poolAudits=audits,
                    generatedInputAudit=[dict(input="neighbors", referenceSha256="raw-sha", integerWordsMatch=True)])
        manifest = dict(inputs=[dict(name="neighbors", dtype="int32", file="neighbors.bin")])
        followup.validate_full_hybrid_audit(data, manifest, {"neighbors.bin": "raw-sha"})
        data["generatedInputAudit"][0]["integerWordsMatch"] = False
        with self.assertRaises(followup.InvalidEvidence):
            followup.validate_full_hybrid_audit(data, manifest, {"neighbors.bin": "raw-sha"})
        data["generatedInputAudit"][0]["integerWordsMatch"] = True
        data["poolAudits"][2]["membership"]["membersWritten"] = 9
        with self.assertRaises(followup.InvalidEvidence):
            followup.validate_full_hybrid_audit(data, manifest, {"neighbors.bin": "raw-sha"})

    def test_paired_quantiles_are_not_differences_of_marginal_quantiles(self):
        rows = []
        for index, (hybrid, vulkan) in enumerate(zip((10, 2, 3), (9, 1, 4))):
            rows.append(dict(index=index, prefixNs=0, appendCoordinatesNs=0, hostPackNs=0,
                             qnnRunNs=hybrid * 1000000, outputExtractNs=0, outputReleaseNs=0,
                             vulkanLayer2Ns=vulkan * 1000000, order="QNN,Vulkan"))
        timing = followup.sample_summary({"samples": rows}, "hybrid_prefix_and_layer2")
        dist = timing["distributions"]
        self.assertEqual(dist["pairedDeltaNs"]["median"], 1)
        self.assertEqual(dist["hybridTotalNs"]["median"] - dist["vulkanPrefixAndLayer2Ns"]["median"], -1)
        self.assertAlmostEqual(followup.stats([1000000, 2000000, 10000000])["p90"], 8.4)
        self.assertEqual(dist["pairedDeltaNs"]["raw_values"], [1000000, 1000000, -1000000])

    def test_tail_ledger_excludes_nested_sampling_and_gpu_subcomponents(self):
        def stage(name, wall, gpu=0):
            return dict(stage=name, wallNs=wall, gpuNs=gpu)
        row = dict(index=0, pipelineWallNs=100, observerNs=0, allOriginalTimings=[
            stage("block1", 12), stage("pool1_image", 8), stage("layer2", 10, 3),
            stage("image_sample2_alloc", 5), stage("image_sample2_sample", 25),
            stage("image_sample2", 30, 4), stage("pool2", 10, 2)])
        actual = followup.vulkan_ledger_sample(row)
        self.assertEqual(actual["prefixExclusiveWallNs"], 20)
        self.assertEqual(actual["tailExclusiveWallNs"], 50)
        self.assertEqual(actual["unattributedWallNs"], 30)
        self.assertEqual(actual["wholeMinusPrefixNs"], 80)
        self.assertEqual(actual["tailGpuNs"], 9)
        row["tailExclusiveWallNs"] = 89  # Nested children and GPU cannot be added.
        with self.assertRaises(followup.InvalidEvidence):
            followup.vulkan_ledger_sample(row)

    def test_duplicate_or_reordered_samples_rejected(self):
        for indices in ((0, 0), (1, 0), (0, 2)):
            with self.assertRaises(followup.InvalidEvidence):
                followup.sample_summary({"samples": [dict(index=i, runNs=1) for i in indices]}, "resident_input_kernel")

    def test_failure_scope_and_duplicate_host_result_not_timing(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            directory = root / "failed-round" / "tail"
            directory.mkdir(parents=True)
            manifest = dict(case_id="tail", model="model.onnx", one_crossing_deployment=False, includes_heads=True)
            result = dict(case_id="tail", status="failed", phase="session_create", failure={"category": "strict_partition_rejected"},
                          samples=[dict(index=0, runNs=123)])
            for path, data in ((directory / "manifest.json", manifest), (directory / "device-result.json", result),
                               (directory / "status.json", dict(completed=True, instrumentationPassed=True, deviceResult=result)),
                               (directory.parent / "run-identity.json", dict(commandCases=["tail", "tail"]))):
                path.write_text(json.dumps(data), encoding="utf-8")
            report = followup.summarize(root)
            records = report["rounds"][0]["records"]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["kind"], "conditional_tail_lower_bound")
            self.assertEqual(records[0]["status"], "failed")
            self.assertIsNone(records[0]["timing"])
            self.assertFalse(report["deployment_speedup_computed"])

    def test_quality_follows_model_sha_and_keeps_invalid_measured_cost(self):
        def record(model, kind="resident_input_kernel"):
            return dict(model_sha256=model, receipt_status="completed_verified_receipt", status="completed_verified_receipt",
                        kind=kind, numeric_checks={}, timing={"count": 20}, device_result="numerical.json")
        failed = record("old", "single_numerical_validation")
        failed["numeric_checks"] = {"errors": {"finite": True, "normalizedMaxAbs": 25000}}
        old_cost, new_cost = record("old"), record("new")
        control = record("old", "vulkan_tail_reference")
        followup.attach_candidate_quality([failed, old_cost, new_cost, control], [])
        self.assertEqual(old_cost["status"], "invalid_candidate_numerics")
        self.assertEqual(old_cost["timing"], {"count": 20})
        self.assertEqual(new_cost["candidate_status"], "detector_acceptance_not_established")
        self.assertEqual(control["candidate_status"], "not_applicable_vulkan_control")

    def test_detector_report_requires_model_manifest_and_raw_identity(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            raw = root / "actual-output.bin"
            raw.write_bytes(b"expected output")
            sha = hashlib.sha256(raw.read_bytes()).hexdigest()
            path = root / "detection.json"
            report = dict(model_sha256="model", manifest_sha256="manifest", actual_sha256=sha, passed=True)
            path.write_text(json.dumps(report), encoding="utf-8")
            record = dict(receipt_status="completed_verified_receipt", kind="single_numerical_validation",
                          model_sha256="model", manifest_sha256="manifest", output_sha256=sha,
                          raw_output=str(raw), device_result="receipt.json")
            self.assertEqual(followup.detection_report(path, [record])["status"], "passed")
            record["kind"] = "actual_fixture_full_hybrid"
            self.assertEqual(followup.detection_report(path, [record])["status"], "passed")
            raw.write_bytes(b"wrong output")
            self.assertEqual(followup.detection_report(path, [record])["status"], "unverified_report_identity")


if __name__ == "__main__":
    unittest.main()
