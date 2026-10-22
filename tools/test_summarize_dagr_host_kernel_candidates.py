"""Synthetic, in-memory parser/statistics tests. These are not phone measurements."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import summarize_dagr_host_kernel_candidates as subject


def difference():
    return dict(elements=3, changedBits=0, bitExact=True, maxAbs=0, normalizedMax=0)


def heads():
    return [dict(scale=i, cls=difference(), reg=difference(), obj=difference()) for i in range(2)]


def stage(name, shift=0, occurrence=0):
    return dict(stage=name, occurrence=occurrence, wallNs=40_000 + shift, engineWallNs=30_000 + shift,
                prepareNs=2_000, dispatchWallNs=27_000 + shift, gpuNs=25_000 + shift, readbackNs=1_000)


def fixture(mode="host", delta=-2_000):
    d = dict(synthetic=True, runId="SYNTHETIC-SELF-TEST", completed=True, phase="complete",
        session="20260907_175739", windowStartUs=91_656_000, windowEndUs=91_706_000, windowUs=50_000,
        nodes=89_858, deepPackedEpilogueLanes=128, cpuBoundaryToleranceNs=100_000, normalizedErrorBound=1e-4,
        nativeBlockInput=True, nativeBlockBridge=True, pairedSamples=[])
    if mode == "host":
        d.update(detailedProfiling=False, poolOutputRegions=False, referenceFusedBlock1Prepare=False,
                 referenceFusedPoolTapPrepare=False, expectedAbPairsPerCandidate=20, expectedAaPairsPerCandidate=5,
                 requestedCandidates=["block1_prepare"], stageComparisons=[], untimedHeadComparisons=[])
        for label in ("baseline_repeat_0", "baseline_repeat_1", "block1_prepare"):
            d["untimedHeadComparisons"].append(dict(arm=label, heads=heads()))
            for name in subject.STAGES:
                d["stageComparisons"].append(dict(arm=label, stage=name, values=difference(), positions=difference()))
    else:
        d.update(detailedPoolProfiling=False, fusedBlock1Prepare=False, fusedPoolTapPrepare=False,
            exclusiveProductionKernelActiveTime=False, fixedBarrierCostSubtractionAllowed=False,
            includesDiagnosticGateAndTimestampCost=True, otherGpuQueueCompetitionPossible=True,
            measurement="serialized_dispatch_envelope", expectedAbPairs=20, expectedAaPairs=5, expectedBbPairs=5,
            profiledStages=list(subject.STAGES), profiledStageCount=5, kernelProfileNames=list(subject.PROFILE_NAMES),
            kernelPathNames=list(subject.PATH_NAMES), kernelSegmentNames=list(subject.SEGMENT_NAMES))
    for kind in (("AB", "AA") if mode == "host" else ("AB", "AA", "BB")):
        for pair in range(20 if kind == "AB" else 5):
            order = kind if kind != "AB" else ("AB" if pair % 2 == 0 else "BA")
            r = dict(pair=pair, order=order, controlAA=kind == "AA", status="passed", samples=[])
            if mode == "host":
                r["candidate"] = "block1_prepare"
            else:
                r.update(controlType=kind, controlBB=kind == "BB")
            for arm, letter in enumerate(order):
                enabled = letter == "B"
                shift = pair * 100 + (delta if enabled else 0) + (arm * 9_000 if kind != "AB" else 0)
                s = dict(enabled=enabled, status="passed", callerWallNs=500_000 + shift,
                    callerThreadCpuNs=250_000 + shift, pipelineWallNs=400_000 + shift, gpuNs=150_000 + shift,
                    thermalBefore=1, thermalAfter=1, heads=heads(), stages=[])
                if mode == "host":
                    s.update(fusedBlock1Prepare=enabled, fusedPoolTapPrepare=False)
                    for name, top in (("block1_native_prepare", "block1PrepareWallNs"), ("pool1_image", "pool1WallNs")):
                        timing = stage(name, shift)
                        s["stages"].append(timing); s[top] = timing["wallNs"]
                else:
                    for index, name in enumerate(subject.STAGES):
                        timing = stage(name, shift)
                        timing.update(kernelProfileRaw=None, kernelProfile=None)
                        if enabled:
                            ids = [1, 6, 7] if name == "block1" else [2, 3, 4, 5]
                            raw = [1, 1, 1, index + 1, 1 if name == "block1" else 4, index,
                                   89_858 if name == "block1" else 65, 64, len(ids), timing["gpuNs"], 100, 50, 1]
                            for i in range(5):
                                raw += [ids[i], 1_000 * (i + 1) + (arm * 100 if kind == "BB" else 0)] if i < len(ids) else [0, -1]
                            timing.update(kernelProfileRaw=raw, kernelProfile=dict(zip(subject.PROFILE_NAMES, raw)))
                        s["stages"].append(timing)
                r["samples"].append(s)
            d["pairedSamples"].append(r)
    return d


def analyze(data, mode="host"):
    return subject.analyze(data, mode, bootstrap_iterations=128, allow_synthetic=True)


class CandidateSummaryTests(unittest.TestCase):
    def test_known_delta_direction_and_controls_are_not_effects(self):
        result = analyze(fixture())
        candidate = result["candidates"]["block1_prepare"]
        effect = candidate["AB"]["callerWallNs"]
        self.assertEqual(20, effect["BminusA"]["n"])
        self.assertEqual(-2_000, effect["BminusA"]["meanNs"])
        self.assertEqual([-2_000, -2_000], effect["BminusA"]["meanBootstrap95CiNs"])
        for order in ("AB", "BA"):
            self.assertEqual(-2_000, effect["byOrder"][order]["BminusA"]["p50Ns"])
            self.assertEqual(10, effect["byOrder"][order]["BminusA"]["n"])
        self.assertEqual(9_000, candidate["AA"]["callerWallNs"]["secondMinusFirst"]["meanNs"])
        self.assertEqual("not_evaluated", result["acceptanceDecision"])
        self.assertEqual("synthetic_self_test_not_device_evidence", result["evidenceKind"])

    def test_order_effect_is_disclosed_and_bootstrap_is_deterministic(self):
        data = fixture()
        for row in data["pairedSamples"]:
            if row["order"] == "BA":
                row["samples"][0]["callerWallNs"] += 4_000
        a = analyze(data)["candidates"]["block1_prepare"]["AB"]["callerWallNs"]
        b = analyze(data)["candidates"]["block1_prepare"]["AB"]["callerWallNs"]
        self.assertEqual(a, b)
        self.assertEqual(0, a["BminusA"]["meanNs"])
        self.assertEqual(-2_000, a["byOrder"]["AB"]["BminusA"]["meanNs"])
        self.assertEqual(2_000, a["byOrder"]["BA"]["BminusA"]["meanNs"])
        self.assertLess(a["BminusA"]["meanBootstrap95CiNs"][0], 0)
        self.assertGreater(a["BminusA"]["meanBootstrap95CiNs"][1], 0)

    def test_repeated_stage_is_aggregated_not_overwritten(self):
        data = fixture()
        for pair in data["pairedSamples"]:
            for sample in pair["samples"]:
                extra = stage("block1_native_prepare", occurrence=1)
                extra["wallNs"] = 3_000
                sample["stages"].append(extra)
        result = analyze(data)
        metric = result["candidates"]["block1_prepare"]["AB"]["block1_native_prepare.wallNs"]
        self.assertEqual(43_000, metric["A"]["minNs"])
        self.assertEqual(-2_000, metric["BminusA"]["meanNs"])
        self.assertEqual(2, result["occurrences"]["block1_native_prepare"]["maxPerPresentSample"])

    def test_kernel_children_do_not_invent_off_or_mix_bb_into_ab(self):
        result = analyze(fixture("kernel", 2_000), "kernel")
        self.assertEqual(20, result["profilePerturbationAB"]["callerWallNs"]["BminusA"]["n"])
        self.assertEqual(2_000, result["profilePerturbationAB"]["callerWallNs"]["BminusA"]["meanNs"])
        for kind in ("AA_offNoise", "BB_onNoise"):
            self.assertEqual(9_000, result[kind]["callerWallNs"]["secondMinusFirst"]["meanNs"])
        self.assertEqual(19, len(result["childEnvelopesOnFromAbPairs"]))
        child = result["childEnvelopesOnFromAbPairs"]["block1.graph.gpuNs"]
        self.assertEqual({"n": 20, "meanNs": 1_000, "p50Ns": 1_000, "p90Ns": 1_000, "minNs": 1_000, "maxNs": 1_000}, child["ON"])
        self.assertNotIn("A", child)
        self.assertEqual(100, result["childEnvelopeBB_noise"]["block1.graph.gpuNs"]["secondMinusFirst"]["meanNs"])
        self.assertEqual("serialized_dispatch_envelope", result["measurement"])

    def test_partial_nonpassed_count_mask_nan_negative_and_duplicate_rejected(self):
        mutations = [
            lambda d: d.update(completed=False),
            lambda d: d["pairedSamples"].pop(),
            lambda d: d["pairedSamples"][0].update(status="running"),
            lambda d: d["pairedSamples"][0]["samples"].pop(),
            lambda d: d["pairedSamples"][0]["samples"][1].update(status="failed"),
            lambda d: d["pairedSamples"][0]["samples"][1].update(fusedPoolTapPrepare=True),
            lambda d: d["pairedSamples"][0]["samples"][0].update(callerWallNs=float("nan")),
            lambda d: d["pairedSamples"][0]["samples"][0]["stages"][0].update(gpuNs=-1),
            lambda d: d["pairedSamples"].append(copy.deepcopy(d["pairedSamples"][0])),
            lambda d: d["pairedSamples"][0].update(order="BA"),
            lambda d: d["pairedSamples"][0]["samples"][0]["stages"][0].update(occurrence=1),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                data = fixture(); mutate(data)
                with self.assertRaises(subject.InvalidReceipt):
                    analyze(data)

    def test_kernel_raw_named_mismatch_missing_bb_and_active_negative_rejected(self):
        mutations = [
            lambda d: d["pairedSamples"][0]["samples"][1]["stages"][0]["kernelProfileRaw"].__setitem__(14, -1),
            lambda d: d["pairedSamples"].pop(),
            lambda d: d["pairedSamples"][0]["samples"][1]["stages"].pop(),
            lambda d: d.update(measurement="production_active_cycles"),
        ]
        for mutate in mutations:
            data = fixture("kernel"); mutate(data)
            with self.assertRaises(subject.InvalidReceipt):
                analyze(data, "kernel")

    def test_normal_entry_rejects_synthetic_and_nonfinite_or_duplicate_json(self):
        with self.assertRaises(subject.InvalidReceipt):
            subject.analyze(fixture(), "host", 128)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "SYNTHETIC-NOT-DEVICE.json"
            for content in (json.dumps(fixture()), '{"x": NaN}', '{"x": 1, "x": 2}'):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(subject.InvalidReceipt):
                    subject.summarize_file(path, "host")


if __name__ == "__main__":
    unittest.main()
