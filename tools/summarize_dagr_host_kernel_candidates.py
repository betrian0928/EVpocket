#!/usr/bin/env python3
"""Strict offline analysis of the two recorded-window candidate device receipts.

Usage: python tools/summarize_dagr_host_kernel_candidates.py host INPUT --output SUMMARY
       python tools/summarize_dagr_host_kernel_candidates.py kernel INPUT --output SUMMARY
No acceptance decision, phone access, third-party packages, or timing correction.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

SEED = 20260907
BOOTSTRAPS = 10_000
MASKS = {"block1_prepare": (True, False), "pool_tap_prepare": (False, True), "combined": (True, True)}
STAGES = ("block1", "layer2", "layer3", "layer4", "layer5")
TIME_FIELDS = ("wallNs", "engineWallNs", "prepareNs", "dispatchWallNs", "gpuNs", "readbackNs")
COMMON_METRICS = ("callerWallNs", "callerThreadCpuNs", "pipelineWallNs", "gpuNs")
PROFILE_NAMES = (
    "available", "enabled", "status", "sequence", "pathId", "slotId", "nodeCount", "timestampValidBits",
    "segmentCount", "parentGpuNs", "queryReadWallNs", "queryReadThreadCpuNs", "queryReadThreadCpuAvailable",
) + tuple(name for i in range(5) for name in (f"segment{i}Id", f"segment{i}GpuNs"))
SEGMENT_NAMES = ("none", "graph", "conv1", "bnRelu", "conv2", "skipEpilogue", "conv1BnReluFused", "conv2SkipFused")
PATH_NAMES = ("none", "fusedBlock1", "packedBlock1", "lutBlock1", "onlineResidual", "onlineConvBlock")


class InvalidReceipt(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidReceipt(message)


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, f"{label}: expected integer >= {minimum}, got {value!r}")
    return value


def finite(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"{label}: invalid nonnegative number")
    return value


def boolean(value, label):
    require(type(value) is bool, f"{label}: expected boolean")
    return value


def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lo = math.floor(position)
    hi = math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def distribution(values):
    require(bool(values), "Cannot summarize empty observations")
    return {"n": len(values), "meanNs": statistics.mean(values), "p50Ns": quantile(values, .5),
            "p90Ns": quantile(values, .9), "minNs": min(values), "maxNs": max(values)}


@lru_cache(maxsize=8)
def bootstrap_indices(n, iterations):
    rng = random.Random(SEED)
    return tuple(tuple(rng.randrange(n) for _ in range(n)) for _ in range(iterations))


def paired_delta(first, second, iterations, direction):
    require(len(first) == len(second) and bool(first), "Unpaired observations")
    delta = [b - a for a, b in zip(first, second)]
    if len(set(delta)) == 1:
        mean_ci = median_ci = [delta[0], delta[0]]
    else:
        means, medians = [], []
        for indices in bootstrap_indices(len(delta), iterations):
            draw = [delta[i] for i in indices]
            means.append(statistics.mean(draw)); medians.append(statistics.median(draw))
        mean_ci = [quantile(means, .025), quantile(means, .975)]
        median_ci = [quantile(medians, .025), quantile(medians, .975)]
    return {"direction": direction, **distribution(delta), "meanBootstrap95CiNs": mean_ci,
            "medianBootstrap95CiNs": median_ci, "pairedDeltasNs": delta}


def comparison(pairs, metrics, iterations):
    """Only AB/BA experimental pairs; never pool repeated-arm controls into effects."""
    output = {}
    for metric in metrics:
        def summarize(subset):
            a = [next(s["metrics"][metric] for s in p["samples"] if not s["enabled"]) for p in subset]
            b = [next(s["metrics"][metric] for s in p["samples"] if s["enabled"]) for p in subset]
            return {"A": distribution(a), "B": distribution(b), "BminusA": paired_delta(a, b, iterations, "B-A")}
        output[metric] = {**summarize(pairs), "byOrder": {
            order: summarize([p for p in pairs if p["order"] == order]) for order in ("AB", "BA")}}
    return output


def control_noise(pairs, metrics, iterations, container="metrics"):
    return {metric: {
        "first": distribution([p["samples"][0][container][metric] for p in pairs]),
        "second": distribution([p["samples"][1][container][metric] for p in pairs]),
        "secondMinusFirst": paired_delta([p["samples"][0][container][metric] for p in pairs],
            [p["samples"][1][container][metric] for p in pairs], iterations, "second-first (repeat noise)"),
    } for metric in metrics}


def validate_difference(row, label, exact=False):
    n = integer(row.get("elements"), label + ".elements", 1)
    changed = integer(row.get("changedBits"), label + ".changedBits")
    require(changed <= n, label + ": changedBits exceeds elements")
    require(boolean(row.get("bitExact"), label + ".bitExact") == (changed == 0), label + ": bitExact mismatch")
    maximum = finite(row.get("maxAbs"), label + ".maxAbs")
    normalized = finite(row.get("normalizedMax"), label + ".normalizedMax")
    require(normalized < 1e-4, label + ": normalized error exceeds frozen contract")
    if exact:
        require(changed == 0, label + ": block1 must be bit exact")
    if changed == 0:
        require(maximum == normalized == 0, label + ": exact row has nonzero error")


def validate_heads(rows, label):
    require(isinstance(rows, list) and len(rows) == 2, label + ": expected both detection heads")
    require([r.get("scale") for r in rows] == [0, 1], label + ": head scale identities mismatch")
    for row in rows:
        for name in ("cls", "reg", "obj"):
            validate_difference(row.get(name, {}), f"{label}.{row['scale']}.{name}")


def validate_metadata(data, mode, allow_synthetic=False):
    require(data.get("completed") is True and data.get("phase") == "complete", "Incomplete/failed receipt")
    require(not data.get("failure"), "Receipt contains a failure")
    require(allow_synthetic or not data.get("synthetic"), "Synthetic fixtures are not device evidence")
    require(isinstance(data.get("runId"), str) and bool(data["runId"]), "Missing runId")
    require(data.get("session") == "20260907_175739", "Wrong recorded fixture")
    for field, value in {"windowStartUs": 91_656_000, "windowEndUs": 91_706_000, "windowUs": 50_000,
                         "nodes": 89_858, "deepPackedEpilogueLanes": 128, "cpuBoundaryToleranceNs": 100_000}.items():
        require(integer(data.get(field), field) == value, f"Wrong {field}")
    require(data.get("normalizedErrorBound") == 1e-4, "Changed numerical acceptance bound")
    for name in ("nativeBlockInput", "nativeBlockBridge"):
        require(data.get(name) is True, f"{name} must remain enabled")
    if mode == "host":
        for name in ("detailedProfiling", "poolOutputRegions", "referenceFusedBlock1Prepare", "referenceFusedPoolTapPrepare"):
            require(data.get(name) is False, f"Unexpected host mode: {name}")
        require(data.get("expectedAbPairsPerCandidate") == 20 and data.get("expectedAaPairsPerCandidate") == 5,
                "Changed host pair counts")
        candidates = data.get("requestedCandidates")
        require(isinstance(candidates, list) and bool(candidates) and all(c in MASKS for c in candidates)
                and len(candidates) == len(set(candidates)), "Invalid requestedCandidates")
        labels = {"baseline_repeat_0", "baseline_repeat_1", *candidates}
        groups = defaultdict(dict)
        rows = data.get("stageComparisons")
        require(isinstance(rows, list) and bool(rows), "Missing untimed stage checks")
        for r in rows:
            arm, stage = r.get("arm"), r.get("stage")
            require(arm in labels and isinstance(stage, str) and stage, "Unexpected untimed stage label")
            require(stage not in groups[arm], "Duplicate untimed stage check")
            for key in ("values", "positions"):
                validate_difference(r.get(key, {}), f"{arm}.{stage}.{key}", stage == "block1")
            groups[arm][stage] = True
        require(set(groups) == labels, "Missing candidate/baseline untimed checks")
        reference = set(groups["baseline_repeat_0"])
        require(set(STAGES).issubset(reference) and all(set(g) == reference for g in groups.values()), "Untimed stage coverage mismatch")
        heads = data.get("untimedHeadComparisons")
        require(isinstance(heads, list) and len(heads) == len(labels) and {r.get("arm") for r in heads} == labels,
                "Missing/duplicate untimed head checks")
        for r in heads:
            validate_heads(r.get("heads"), r["arm"])
        return candidates
    for name in ("detailedPoolProfiling", "fusedBlock1Prepare", "fusedPoolTapPrepare", "exclusiveProductionKernelActiveTime",
                 "fixedBarrierCostSubtractionAllowed"):
        require(data.get(name) is False, f"Unexpected kernel mode: {name}")
    require(data.get("measurement") == "serialized_dispatch_envelope", "Kernel boundary mode mismatch")
    require(data.get("includesDiagnosticGateAndTimestampCost") is True and data.get("otherGpuQueueCompetitionPossible") is True,
            "Missing kernel measurement scope")
    require([data.get(k) for k in ("expectedAbPairs", "expectedAaPairs", "expectedBbPairs")] == [20, 5, 5], "Changed kernel pair counts")
    require(data.get("profiledStages") == list(STAGES) and data.get("profiledStageCount") == 5, "Changed profiled stages")
    require(data.get("kernelProfileNames") == list(PROFILE_NAMES) and data.get("kernelPathNames") == list(PATH_NAMES)
            and data.get("kernelSegmentNames") == list(SEGMENT_NAMES), "Kernel ABI/name mismatch")
    return ["kernel_profiling"]


def validate_kernel(row, nodes):
    name = row["stage"]
    raw, fields = row.get("kernelProfileRaw"), row.get("kernelProfile")
    require(isinstance(raw, list) and len(raw) == len(PROFILE_NAMES) and isinstance(fields, dict), f"{name}: missing kernel profile")
    require(all(type(v) is int for v in raw) and raw == [fields.get(k) for k in PROFILE_NAMES], f"{name}: raw/named ABI mismatch")
    require(raw[:3] == [1, 1, 1] and raw[3] > 0 and raw[5] >= 0 and raw[6] > 0 and 1 <= raw[7] <= 64,
            f"{name}: unavailable/failed/mislabelled kernel snapshot")
    if name == "block1":
        require(raw[6] == nodes, "Block1 node count mismatch")
    ids = [1, 6, 7] if name == "block1" else [2, 3, 4, 5]
    require(raw[4] == (1 if name == "block1" else 4) and raw[8] == len(ids), f"{name}: wrong kernel path/count")
    require(raw[9] == row["gpuNs"] and raw[10] >= 0 and raw[12] in (0, 1), f"{name}: invalid parent/query timing")
    if raw[12]:
        require(0 <= raw[11] <= raw[10] + 100_000, f"{name}: invalid query CPU interval")
    else:
        require(raw[11] == -1, f"{name}: unavailable CPU sentinel mismatch")
    output = {}
    for i in range(5):
        ident, duration = raw[13 + i * 2:15 + i * 2]
        if i < len(ids):
            require(ident == ids[i] and 0 <= duration <= raw[9], f"{name}: wrong kernel ID/negative or out-of-parent duration")
            output[f"{name}.{SEGMENT_NAMES[ident]}.gpuNs"] = duration
        else:
            require(ident == 0 and duration == -1, f"{name}: unused segment is not marked unavailable")
    return output


def validate_sample(sample, mode, expected_enabled, candidate, nodes):
    require(sample.get("status") == "passed", "Nonpassed/incomplete sample")
    require(boolean(sample.get("enabled"), "enabled") == expected_enabled, "Arm enabled flag contradicts pair order")
    if mode == "host":
        mask = tuple(sample.get(k) for k in ("fusedBlock1Prepare", "fusedPoolTapPrepare"))
        require(all(type(x) is bool for x in mask) and mask == (MASKS[candidate] if expected_enabled else (False, False)), "Candidate mask mismatch")
    metrics = {k: integer(sample.get(k), k) for k in COMMON_METRICS}
    require(metrics["callerThreadCpuNs"] <= metrics["callerWallNs"] + 100_000, "Caller CPU exceeds wall boundary tolerance")
    require(metrics["callerWallNs"] >= metrics["pipelineWallNs"], "Pipeline exceeds caller interval")
    for key in ("thermalBefore", "thermalAfter"):
        require(integer(sample.get(key), key) < 3, "Thermal sample is not below severe")
    validate_heads(sample.get("heads"), "timed sample heads")
    rows = sample.get("stages")
    require(isinstance(rows, list) and bool(rows), "Missing stage timing rows")
    by_stage = defaultdict(list)
    children = {}
    for row in rows:
        name = row.get("stage")
        require(isinstance(name, str) and name, "Missing stage name")
        require(integer(row.get("occurrence"), name + ".occurrence") == len(by_stage[name]), "Duplicate/out-of-order stage occurrence")
        for key in TIME_FIELDS:
            integer(row.get(key), name + "." + key)
        by_stage[name].append(row)
        if mode == "kernel" and expected_enabled and name in STAGES:
            children.update(validate_kernel(row, nodes))
        else:
            require(row.get("kernelProfile") is None and row.get("kernelProfileRaw") is None, "Unexpected/stale kernel profile")
    if mode == "host":
        for stage, top_level in (("block1_native_prepare", "block1PrepareWallNs"), ("pool1_image", "pool1WallNs")):
            require(bool(by_stage[stage]), f"Missing {stage}")
            require(integer(sample.get(top_level), top_level) == by_stage[stage][0]["wallNs"], f"{top_level} differs from first occurrence")
            metrics[stage + ".wallNs"] = sum(r["wallNs"] for r in by_stage[stage])
    else:
        for name in STAGES:
            require(len(by_stage[name]) == 1, f"Expected exactly one profiled {name} stage")
            for key in ("wallNs", "gpuNs"):
                metrics[name + ".parent." + key] = by_stage[name][0][key]
        if expected_enabled:
            sequences = [by_stage[name][0]["kernelProfile"]["sequence"] for name in STAGES]
            require(all(a < b for a, b in zip(sequences, sequences[1:])), "Kernel sequence order/stale snapshot")
    return {"enabled": expected_enabled, "metrics": metrics, "children": children,
            "occurrenceCounts": {name: len(rows) for name, rows in by_stage.items()}}


def analyze(data, mode, bootstrap_iterations=BOOTSTRAPS, *, allow_synthetic=False):
    candidates = validate_metadata(data, mode, allow_synthetic)
    rows = data.get("pairedSamples")
    require(isinstance(rows, list), "Missing pairs")
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    occurrence_ranges = defaultdict(list)
    for row in rows:
        require(row.get("status") == "passed", "Nonpassed/incomplete pair")
        candidate = row.get("candidate") if mode == "host" else "kernel_profiling"
        require(candidate in candidates, "Unexpected candidate")
        if mode == "host":
            kind = "AA" if boolean(row.get("controlAA"), "controlAA") else "AB"
        else:
            kind = row.get("controlType")
            require(kind in ("AB", "AA", "BB"), "Unknown kernel control type")
            require(boolean(row.get("controlAA"), "controlAA") == (kind == "AA")
                    and boolean(row.get("controlBB"), "controlBB") == (kind == "BB"), "Control flags mismatch")
        index = integer(row.get("pair"), "pair")
        expected_count = 20 if kind == "AB" else 5
        require(index < expected_count, "Pair index out of range")
        identity = (candidate, kind, index)
        require(identity not in seen, "Duplicate pair identity"); seen.add(identity)
        order = kind if kind != "AB" else ("AB" if index % 2 == 0 else "BA")
        require(row.get("order") == order, "Incorrect alternating ABBA order")
        samples = row.get("samples")
        require(isinstance(samples, list) and len(samples) == 2, "Incomplete pair samples")
        expected_arms = [letter == "B" for letter in order]
        parsed = [validate_sample(s, mode, enabled, candidate, data["nodes"]) for s, enabled in zip(samples, expected_arms)]
        for sample in parsed:
            for name, count in sample["occurrenceCounts"].items():
                occurrence_ranges[name].append(count)
        groups[candidate][kind].append({"pair": index, "order": order, "samples": parsed})
    expected_kinds = ("AB", "AA") if mode == "host" else ("AB", "AA", "BB")
    for candidate in candidates:
        require(set(groups[candidate]) == set(expected_kinds), "Missing/extra control groups")
        for kind in expected_kinds:
            pairs = groups[candidate][kind]
            require(len(pairs) == (20 if kind == "AB" else 5), "Incomplete pair counts")
            pairs.sort(key=lambda p: p["pair"])
    result = {"schemaVersion": 1, "mode": mode, "runId": data["runId"], "validatedCompleteReceipt": True,
        "evidenceKind": "synthetic_self_test_not_device_evidence" if data.get("synthetic") else "device_receipt",
        "session": data["session"], "windowStartUs": data["windowStartUs"], "windowEndUs": data["windowEndUs"], "nodes": data["nodes"],
        "acceptanceDecision": "not_evaluated", "units": "nanoseconds",
        "statistics": {"quantiles": "linear interpolation (type 7)", "bootstrapSeed": SEED,
            "bootstrapIterations": bootstrap_iterations, "bootstrapUnit": "paired differences; pairs resampled with replacement",
            "interval": "percentile 95%; both mean and median", "smallControlSampleWarning": "AA/BB each contain only 5 pairs; CIs are descriptive and noise may drift"},
        "occurrences": {name: {"minPerPresentSample": min(v), "maxPerPresentSample": max(v)} for name, v in sorted(occurrence_ranges.items())},
        "scope": ["Caller thread CPU is not total process/device CPU.", "Controls are excluded from AB effects.",
                  "No significance-to-acceptance rule; no realtime/live thermal/detection-accuracy claim.",
                  "Each same-name stage's repeated occurrences are summed within a sample; different stage/parent/child names are never summed."]}
    if mode == "host":
        result["stageAggregation"] = "block1_native_prepare.wallNs and pool1_image.wallNs sum same-name occurrences; top-level first-occurrence fields are cross-checked, not used to discard repeats"
        result["candidates"] = {}
        for candidate in candidates:
            g = groups[candidate]
            metrics = tuple(g["AB"][0]["samples"][0]["metrics"])
            result["candidates"][candidate] = {"candidateMask": dict(zip(("fusedBlock1Prepare", "fusedPoolTapPrepare"), MASKS[candidate])),
                "AB": comparison(g["AB"], metrics, bootstrap_iterations), "AA": control_noise(g["AA"], metrics, bootstrap_iterations)}
    else:
        g = groups["kernel_profiling"]
        metrics = tuple(g["AB"][0]["samples"][0]["metrics"])
        result["measurement"] = "serialized_dispatch_envelope"
        result["scope"].append("Child GPU envelopes include diagnostic gate/timestamp effects and other queue competition; no parent-child sum/closure, production active-cycle interpretation or fixed barrier subtraction.")
        result["profilePerturbationAB"] = comparison(g["AB"], metrics, bootstrap_iterations)
        result["AA_offNoise"] = control_noise(g["AA"], metrics, bootstrap_iterations)
        result["BB_onNoise"] = control_noise(g["BB"], metrics, bootstrap_iterations)
        on = [next(s for s in p["samples"] if s["enabled"]) for p in g["AB"]]
        child_metrics = tuple(on[0]["children"])
        result["childEnvelopesOnFromAbPairs"] = {metric: {
            "ON": distribution([s["children"][metric] for s in on]),
            "byOrder": {order: distribution([s["children"][metric] for p, s in zip(g["AB"], on) if p["order"] == order]) for order in ("AB", "BA")},
        } for metric in child_metrics}
        result["childEnvelopeBB_noise"] = control_noise(g["BB"], child_metrics, bootstrap_iterations, "children")
        result["childOffComparison"] = "Unavailable by design; OFF children are never treated as zero. Each of 5 stages has an independent coarse parent and named children."
    return result


def reject_constant(value):
    raise InvalidReceipt(f"Nonfinite JSON constant: {value}")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def summarize_file(path, mode):
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"), parse_constant=reject_constant, object_pairs_hook=unique_object)
    require(isinstance(data, dict), "Receipt root must be an object")
    result = analyze(data, mode)
    result["source"] = {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "kernel"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        require(args.input.resolve() != args.output.resolve(), "Output must not overwrite raw device evidence")
        result = summarize_file(args.input, args.mode)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Validated {args.mode} receipt; summary: {args.output}; source SHA-256: {result['source']['sha256']}; acceptance not evaluated")
    except (InvalidReceipt, OSError, UnicodeError, json.JSONDecodeError, TypeError, KeyError, AttributeError) as error:
        print(f"REJECTED: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
