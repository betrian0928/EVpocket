#!/usr/bin/env python3
"""Validate/describe full recorded DAGr A/B replay receipts, never infer live FPS.

python tools/summarize_dagr_ahead_replay.py --input receipt1.json receipt2.json --output summary.json
python tools/summarize_dagr_ahead_replay.py --self-test

Only Python's standard library is used. Input receipts are never modified. A valid
thermal/failure receipt can pass evidence validation while recorded acceptance is false.
Exit 1 means inconsistent evidence, not merely an unaccepted/hot run. Descriptive
paired statistics have no IID confidence interval: adjacent recorded windows and
the observer/disk work between them are temporally dependent.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

WINDOW_US = 50_000
BUDGET_NS = 50_000_000
CPU_TOLERANCE_NS = 100_000
EXPECTED = {
    "20260907_175621": (227_651_331, 12_500_000, 51_439_999, 778),
    "20260907_175739": (149_527_776, 90_656_000, 117_294_521, 532),
}
STAGE_FIELDS = ("wallNs", "engineWallNs", "prepareNs", "dispatchWallNs", "gpuNs", "readbackNs")
MEASUREMENTS = {
    "eventCallerWallMs": "callerWallNs",
    "eventCallerThreadCpuMs": "callerThreadCpuNs",
    "eventGpuMs": "eventGpuNs",
    "pipelineWallMs": "pipelineWallNs",
    "postWallMs": "postWallNs",
    "postThreadCpuMs": "postThreadCpuNs",
    "sharedRgbPrepareEventPostMs": "sharedRgbPrepareEventPostNs",
}
BIN_NAMES = ("zero_nodes", "1_to_10000", "10001_to_50000", "50001_to_100000", "100001_to_150000",
             "over_capacity", "no_raw_events", "unknown")


def distribution(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "min": None, "max": None}

    def percentile(p):
        at = (len(values) - 1) * p
        lo = int(at)
        return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (at - lo)

    return {"count": len(values), "mean": statistics.fmean(values), "p50": percentile(.5),
            "p90": percentile(.9), "min": values[0], "max": values[-1]}


def load_bin(row):
    if row.get("status") == "overflow_rejected":
        return "over_capacity"
    if row.get("status") == "no_raw_events":
        return "no_raw_events"
    n = row.get("nodes")
    if type(n) is not int or n < 0:
        return "unknown"
    if n == 0:
        return "zero_nodes"
    for ceiling, name in ((10_000, "1_to_10000"), (50_000, "10001_to_50000"),
                          (100_000, "50001_to_100000"), (150_000, "100001_to_150000")):
        if n <= ceiling:
            return name
    return "over_capacity"


def original_rgb_index(pts, target):
    """Match Kotlin DoubleArray.binarySearch followed by insertionPoint-1."""
    low, high = 0, len(pts) - 1
    while low <= high:
        mid = (low + high) // 2
        if pts[mid] < target:
            low = mid + 1
        elif pts[mid] > target:
            high = mid - 1
        else:
            return mid
    return low - 1


def describe_pairs(pairs, denominator):
    result = {"completedGridDenominator": denominator, "comparedWindows": len(pairs), "arms": {}, "pairedBMinusA": {}}
    for label in ("A", "B"):
        samples = [p[label] for p in pairs]
        metrics = {}
        for name, field in MEASUREMENTS.items():
            values = [s[field] / 1e6 for s in samples if isinstance(s.get(field), (int, float))]
            if field == "eventGpuNs":
                values = [p[label][field] / 1e6 for p in pairs if p["gpuAvailable"]]
            metrics[name] = distribution(values)
        event_pass = sum(s.get("callerWallNs", BUDGET_NS + 1) <= BUDGET_NS for s in samples)
        combined_pass = sum(s.get("sharedRgbPrepareEventPostNs", BUDGET_NS + 1) <= BUDGET_NS for s in samples)
        metrics["eventOnly50msFullDenominator"] = {"passed": event_pass, "denominator": denominator,
                                                  "ratio": event_pass / denominator if denominator else None}
        metrics["sharedRgbEventPost50msFullDenominator"] = {"passed": combined_pass, "denominator": denominator,
                                                          "ratio": combined_pass / denominator if denominator else None}
        by_stage = defaultdict(lambda: defaultdict(list))
        for sample in samples:
            # Repeated stage names are combined within a sample before quantiles.
            aggregated = defaultdict(lambda: defaultdict(int))
            for stage in sample.get("stages", []):
                for field in STAGE_FIELDS:
                    if type(stage.get(field)) is int:
                        aggregated[stage["stage"]][field] += stage[field]
            for name, fields in aggregated.items():
                for field, value in fields.items():
                    by_stage[name][field].append(value / 1e6)
        metrics["selectedStagesMs"] = {name: {field: distribution(values) for field, values in fields.items()}
                                      for name, fields in sorted(by_stage.items())}
        result["arms"][label] = metrics
    for name, field in MEASUREMENTS.items():
        usable = [p for p in pairs if field in p["A"] and field in p["B"] and
                  (field != "eventGpuNs" or p["gpuAvailable"])]
        delta = [(p["B"][field] - p["A"][field]) / 1e6 for p in usable]
        result["pairedBMinusA"][name] = {**distribution(delta), "negativePairs": sum(d < 0 for d in delta),
                                       "byOrder": {order: distribution([(p["B"][field] - p["A"][field]) / 1e6
                                                                        for p in usable if p["order"] == order])
                                                   for order in ("AB", "BA")}}
    return result


def audit(data, source, digest):
    errors, warnings = [], []

    def check(condition, message):
        if not condition:
            errors.append(message)

    def integer(obj, key, label, minimum=None):
        value = obj.get(key)
        ok = type(value) is int and (minimum is None or value >= minimum)
        check(ok, f"{label}.{key}: expected integer" + (f" >= {minimum}" if minimum is not None else ""))
        return value if type(value) is int else 0

    check(data.get("benchmarkKind") == "kernel_replay_acceptance", "Unsupported benchmark kind")
    version = data.get("schemaVersion")
    check(version in (1, 2, 3, 4), "Unsupported replay schema version")
    session, candidate = data.get("session"), data.get("candidate")
    check(isinstance(candidate, str) and bool(candidate), "Missing candidate identity")
    check(session in EXPECTED, "Unknown original recording identity")
    check(data.get("windowUs") == WINDOW_US and data.get("capacity") == 150_000, "Window/capacity changed")
    check(data.get("roiLookup") is True and data.get("nativeBlockInput") is True and
          data.get("nativeBlockBridge") is True and data.get("deepPackedEpilogueLanes") == 128,
          "Accepted common reference route changed")
    check(data.get("detailedProfiling") is False and data.get("detailedKernelProfiling") is False,
          "Detailed profiling must stay off")
    check(data.get("continuousRealtimeAccepted") is False and data.get("serialHarnessThroughputReported") is False,
          "Offline replay must not claim live acceptance/serial FPS")
    mode = data.get("candidateMode", {})
    mode_keys = {"block1StaticChannels", "vectorizedBlockValidation", "vectorizedPoolEventValidation"}
    reference = dict.fromkeys(mode_keys, False)
    if data.get("poolPrepareAheadStudy") is True:
        mode_keys={"block1StaticChannels","vectorizedBlockValidation","vectorizedPoolEventValidation","layer2Mode",
                   "validatedPoolHandoff","residentPoolEvents","poolTapVectorized","combined","poolPrepareAheadMode","nativeEventValidation"}
        reference=dict(block1StaticChannels=True,vectorizedBlockValidation=False,vectorizedPoolEventValidation=False,
            layer2Mode=6,validatedPoolHandoff=False,residentPoolEvents=False,poolTapVectorized=False,
            combined=False,poolPrepareAheadMode=0,nativeEventValidation=False)
        expected_mode=dict(reference,vectorizedBlockValidation=True,validatedPoolHandoff=True,residentPoolEvents=True,
            combined=True,poolPrepareAheadMode=2,nativeEventValidation=True)
        check(version==4 and candidate=="pool_ahead_combined" and mode==expected_mode,"Ahead candidate mask changed")
        check(data.get("basePreset")=="static" and data.get("poolTapCache") is False and
            data.get("poolTapVectorized") is False and data.get("residentPoolEvents") is True,"Ahead preset mismatch")
        for row in data.get("windows",[]):
            if row.get("status")!="compared":continue
            before=row.get("aheadUsageBefore",[]);after=row.get("aheadUsageAfter",[])
            valid=isinstance(before,list) and isinstance(after,list) and len(before)==len(after)==10 and all(type(x) is int and x>=0 for x in before+after)
            check(valid,"Missing ahead usage")
            if valid:
                check([after[i]-before[i] for i in range(5)]==([1,1,1,0,0] if row.get("nodes",0)>0 else [0]*5),"Ahead not exercised exactly once per pair")
    else:
        if version in (2, 3, 4):
            mode_keys |= {"layer2Mode", "validatedPoolHandoff"}
            base = data.get("basePreset")
            check(base in ("original", "static"), "Missing base preset")
            reference.update(block1StaticChannels=base == "static",layer2Mode=0,validatedPoolHandoff=False)
            check(data.get("poolTapCache") is False and data.get("residentPoolEvents") is False, "Unrelated candidate active")
            if version >= 3:
                mode_keys.add("residentPoolEvents")
                reference["residentPoolEvents"] = False
            if version >= 4:
                mode_keys.add("poolTapVectorized")
                reference["poolTapVectorized"] = False
                check(data.get("poolTapVectorized") is False, "Reference vector taps must stay off")
            if candidate in ("layer2_fused", "pool1_validated_handoff", "static_repeat", "pool1_resident_validated", "layer2_first_fused", "layer2_second_fused", "pool1_taps_neon", "pool1_resident_vector"):
                expected_mode = dict(reference, layer2Mode=3 if candidate == "layer2_fused" else 5 if candidate == "layer2_first_fused" else 6 if candidate == "layer2_second_fused" else 0,
                                     validatedPoolHandoff=candidate in ("pool1_validated_handoff", "pool1_resident_validated", "pool1_resident_vector"))
                if candidate in ("pool1_resident_validated", "pool1_resident_vector"):
                    check(version >= 3, "Resident handoff combination needs schema 3 or later")
                    expected_mode["residentPoolEvents"] = True
                if candidate in ("pool1_taps_neon", "pool1_resident_vector", "layer2_first_fused", "layer2_second_fused"):
                    check(version >= 4, "New candidate requires schema 4")
                    if candidate not in ("layer2_first_fused", "layer2_second_fused"): expected_mode["poolTapVectorized"] = True
                check(base == "static" and mode == expected_mode, "Follow-through candidate mask changed")
            else:
                check(base == "original" and mode.get("layer2Mode") == 0 and mode.get("validatedPoolHandoff") is False,
                      "Legacy candidate cannot enable follow-through paths")
                check(all(mode.get(k, False) is False for k in ("residentPoolEvents", "poolTapVectorized")),
                      "Legacy candidate cannot enable resident/vector preparation")
    check(set(mode) == mode_keys and all(type(v) is (int if k in ("layer2Mode","poolPrepareAheadMode") else bool)
          for k,v in mode.items()), "Invalid candidate mode metadata")
    check(data.get("referenceMode") == reference, "Reference candidate flags changed")
    check(data.get("eventMinusRgbMs") == 200.0 and data.get("rgbLastPtsTailAllowanceMs") == 100,
          "Original RGB pairing offset/tail rule changed")
    check(isinstance(data.get("savedRoi"), str) and bool(data.get("savedRoi")), "Missing exact saved ROI identity")
    pts = data.get("rgbInput", {}).get("pts_ms", [])
    valid_pts = isinstance(pts, list) and bool(pts) and all(type(t) in (int, float) and math.isfinite(t) for t in pts)
    if valid_pts:
        valid_pts = all(b >= a for a, b in zip(pts, pts[1:]))
    check(valid_pts, "Missing/invalid original RGB PTS metadata")
    anchor = integer(data, "anchorUs", "report")
    stats, producer = data.get("builderStats", {}), data.get("producerTotals", {})
    first = integer(data, "firstEventUs", "report")
    last = integer(data, "lastEventUs", "report")
    total = integer(data, "decodedEvents", "report", 0)
    grids = integer(data, "complete50msGridDenominator", "report", 0)
    expected_grids_from_span = max(0, (last - first) // WINDOW_US) if first >= 0 and last >= first else 0
    check(grids == expected_grids_from_span, "Full 50ms denominator does not match decoded timestamp span")
    full_raw = data.get("completeRawAudit") is True
    if full_raw and session in EXPECTED:
        events, start, end, known_grids = EXPECTED[session]
        check((total, first, last, grids) == (events, start, end, known_grids), "Complete RAW identity/count/timestamp/grid mismatch")
        check((data.get("expectedEvents"), data.get("expectedFirstEventUs"), data.get("expectedLastEventUs")) ==
              (events, start, end), "Embedded original RAW expectations changed")
    check(producer.get("decodedEvents") == total and stats.get("eventsOffered") == total, "Decode/builder event totals differ")
    if full_raw:
        check(producer.get("bytesRead") == data.get("rawPayloadBytesExpected"), "Complete RAW payload byte count mismatch")
        check(data.get("timestampRegressions") == 0 and stats.get("invalidTimestamps") == 0, "Complete RAW timestamp audit failed")
    offered = integer(stats, "eventsOffered", "builder", 0)
    partition = sum(integer(stats, key, "builder", 0) for key in
                    ("eventsInRoi", "eventsOutsideRoi", "eventsOverflowed", "invalidTimestamps"))
    check(partition == offered, "Builder offered/in-ROI/outside/overflow/invalid partition does not close")
    check(producer.get("builderOfferWallNs") == stats.get("offerNs"), "Producer offer totals differ from builder")
    check(producer.get("builderCallbackWallNs") == stats.get("emitNs"), "Producer callback totals differ from builder")
    check(producer.get("builderCopyWallNs") == stats.get("copyNs"), "Producer copy totals differ from builder")
    check(producer.get("builderExclusiveWallNs") == stats.get("offerNs", 0) - stats.get("emitNs", 0),
          "Builder exclusive wall is not offer minus callbacks")
    for key, value in producer.items():
        check(type(value) is int and value >= 0, f"Producer phase {key} must be a nonnegative integer")
    rows = data.get("windows", [])
    check(isinstance(rows, list) and len(rows) == grids, "Grid rows must cover the complete denominator")
    if not isinstance(rows, list):
        rows = []
    counts, bins = Counter(), Counter()
    accepted_pairs = []
    inferred_raw = 0
    emitted = nonempty = head_checks = 0
    pair_index = 0
    gpu_unavailable = 0
    max_gpu_sum_error = 0
    thermal_values = set()
    known_callback_wall = known_callback_cpu = 0
    for i, row in enumerate(rows):
        prefix = f"window[{i}]"
        check(isinstance(row, dict), f"{prefix} must be an object")
        if not isinstance(row, dict):
            continue
        start = first + i * WINDOW_US
        check(row.get("windowStartUs") == start and row.get("windowEndUs") == start + WINDOW_US,
              f"{prefix} grid start/end mismatch")
        raw_count = integer(row, "rawEvents", prefix, 0)
        inferred_raw += raw_count
        status = row.get("status", "missing")
        counts[status] += 1
        bucket = load_bin(row)
        bins[bucket] += 1
        is_emitted = row.get("modelWindowEmitted") is True
        emitted += is_emitted
        if status in ("overflow_rejected", "no_raw_events"):
            check(not is_emitted, f"{prefix}: rejected/no-RAW grid must not claim emission")
            if status == "overflow_rejected":
                check(raw_count > 150_000 and row.get("nodesLowerBound") == 150_001,
                      f"{prefix}: impossible overflow lower bound")
            else:
                check(raw_count == 0, f"{prefix}: no-RAW row has raw events")
        else:
            check(is_emitted, f"{prefix}: callback classification has no emitted window")
            n = integer(row, "nodes", prefix, 0)
            check(n <= 150_000, f"{prefix}: emitted model window exceeds capacity")
        if type(row.get("thermalBeforeWindow")) is int:
            thermal_values.add(row["thermalBeforeWindow"])
        if is_emitted and valid_pts and ("rgbTargetMs" in row or status in ("compared", "unpaired_rgb")):
            target = (start + 25_000 - anchor) / 1000.0 - 200.0
            ix = original_rgb_index(pts, target)
            can_pair = ix >= 0 and target <= pts[-1] + 100
            check(type(row.get("rgbTargetMs")) in (int, float) and abs(row["rgbTargetMs"] - target) <= 1e-9,
                  f"{prefix}: RGB target changed from original midpoint/offset")
            if can_pair:
                check(row.get("rgbIndex") == ix and row.get("rgbPtsMs") == pts[ix],
                      f"{prefix}: RGB index differs from original pairing rule")
                check(status != "unpaired_rgb", f"{prefix}: pairable window declared unpaired")
            else:
                check(status == "unpaired_rgb" and row.get("rgbIndex") is None,
                      f"{prefix}: unavailable RGB was not rejected")
        if raw_count > 0:
            first_batch = integer(row, "firstDecodeBatchId", prefix, 0)
            last_batch = integer(row, "lastDecodeBatchId", prefix, 0)
            check(first_batch <= last_batch < data.get("completedRawBatches", 0), f"{prefix}: invalid producer batch interval")
            before = row.get("producerBeforeFirstTouchingBatch")
            after = row.get("producerAfterLastTouchingBatch")
            check(isinstance(before, dict) and isinstance(after, dict), f"{prefix}: missing producer boundary snapshots")
            if isinstance(before, dict) and isinstance(after, dict):
                for key, maximum in producer.items():
                    check(type(before.get(key)) is int and type(after.get(key)) is int and
                          0 <= before[key] <= after[key] <= maximum, f"{prefix}: nonmonotonic producer boundary {key}")
                check(after.get("decodedEvents", 0) - before.get("decodedEvents", 0) >= raw_count,
                      f"{prefix}: producer span omits RAW events")
            if is_emitted:
                check(last_batch <= row.get("emissionBatchId", -1) < data.get("completedRawBatches", 0),
                      f"{prefix}: model emission precedes its RAW input")
                check(isinstance(row.get("producerAfterEmissionBatch"), dict), f"{prefix}: missing emission-batch boundary")
        captures = row.get("arms", [])
        known_callback_wall += row.get("rgbInputPrepareWallNs", 0) + row.get("rgbCallerWallNs", 0)
        known_callback_cpu += row.get("rgbInputPrepareThreadCpuNs", 0) + row.get("rgbCallerThreadCpuNs", 0)
        known_callback_wall += sum(s.get("callerWallNs", 0) + s.get("postWallNs", 0) for s in captures)
        known_callback_cpu += sum(s.get("callerThreadCpuNs", 0) + s.get("postThreadCpuNs", 0) for s in captures)
        if captures:
            check(len(captures) == 2, f"{prefix}: expected two arm receipt slots")
            check(row.get("pair") == pair_index, f"{prefix}: pair-attempt sequence mismatch")
            expected_order = "AB" if pair_index % 2 == 0 else "BA"
            check(row.get("order") == expected_order, f"{prefix}: AB/BA sequence changed")
            pair_index += 1
            check([x.get("arm") for x in captures] == list(expected_order), f"{prefix}: capture execution order differs")
        sample_by_arm = {}
        for j, sample in enumerate(captures):
            label = f"{prefix}.arms[{j}]"
            arm_name = sample.get("arm")
            check(arm_name in ("A", "B") and arm_name not in sample_by_arm, f"{label}: duplicate/invalid arm")
            sample_by_arm[arm_name] = sample
            check(sample.get("enabled") is (arm_name == "B"), f"{label}: mode/arm mismatch")
            if version in (2, 3, 4):
                check(sample.get("actualMode") == (mode if arm_name == "B" else reference), f"{label}: actual mode mismatch")
            for key in ("thermalBefore", "thermalAfter"):
                if type(sample.get(key)) is int and sample[key] >= 0:
                    thermal_values.add(sample[key])
            if sample.get("started") is True:
                begin = integer(sample, "callerWallBeginNs", label, 0)
                end = integer(sample, "callerWallEndNs", label, 0)
                cpu_begin = integer(sample, "callerCpuBeginNs", label, 0)
                cpu_end = integer(sample, "callerCpuEndNs", label, 0)
                wall = integer(sample, "callerWallNs", label, 0)
                cpu = integer(sample, "callerThreadCpuNs", label, 0)
                check(end - begin == wall and cpu_end - cpu_begin == cpu, f"{label}: clocks do not reproduce durations")
                check(cpu <= wall + CPU_TOLERANCE_NS, f"{label}: caller CPU exceeds wall clock boundary")
            else:
                check(sample.get("completed") is False, f"{label}: unstarted arm cannot be complete")
            if sample.get("completed") is not True:
                continue
            check(sample.get("observerNs") == 0, f"{label}: observer work inside event interval")
            check(0 <= sample.get("pipelineWallNs", -1) <= sample.get("callerWallNs", -1) + CPU_TOLERANCE_NS,
                  f"{label}: pipeline wall outside caller boundary")
            gpu = integer(sample, "eventGpuNs", label, 0)
            seen = set()
            stage_gpu = 0
            for stage in sample.get("stages", []):
                key = (stage.get("stage"), stage.get("occurrence"))
                check(key not in seen, f"{label}: duplicated stage occurrence {key}")
                seen.add(key)
                for field in STAGE_FIELDS:
                    integer(stage, field, f"{label}.{key}", 0)
                stage_gpu += stage.get("gpuNs", 0)
                if stage.get("gpuNs", 0) > stage.get("dispatchWallNs", 0) + CPU_TOLERANCE_NS:
                    warnings.append(f"{label}.{key}: GPU interval exceeds dispatch wall; do not infer active cycles")
            max_gpu_sum_error = max(max_gpu_sum_error, abs(stage_gpu - gpu))
            check(stage_gpu == gpu, f"{label}: selected nonoverlapping stage GPU sum differs from event total")
        if status != "compared":
            continue
        check(set(sample_by_arm) == {"A", "B"} and all(s.get("completed") is True for s in sample_by_arm.values()),
              f"{prefix}: compared row lacks two complete arms")
        if set(sample_by_arm) != {"A", "B"}:
            continue
        check(row.get("timingBoundaryChecksPassed") is True, f"{prefix}: compared row has no validated timing boundary")
        comparison = row.get("headComparison", {})
        check(comparison.get("bitExactAndFinite") is True and
              [comparison.get(k) for k in ("aScaleCount", "bScaleCount", "rgbScaleCount")] == [2, 2, 2],
              f"{prefix}: head-scale or exactness gate failed")
        tensors = comparison.get("tensors", [])
        identities = {(t.get("scale"), t.get("tensor")) for t in tensors}
        check(len(tensors) == 6 and identities == {(s, t) for s in (0, 1) for t in ("cls", "reg", "obj")},
              f"{prefix}: incomplete head tensor comparison")
        for tensor in tensors:
            check(tensor.get("bitExactAndFinite") is True and tensor.get("headShapeMatches") is True and
                  tensor.get("changedBits") == 0 and tensor.get("nonfiniteElements") == 0 and
                  tensor.get("sameArrayReference") is False and tensor.get("aElements") == tensor.get("bElements"),
                  f"{prefix}: unequal/nonfinite/aliased head tensor")
            head_checks += 1
        for arm_name, sample in sample_by_arm.items():
            for key in ("postWallNs", "postThreadCpuNs", "sharedRgbPrepareEventPostNs"):
                integer(sample, key, f"{prefix}.{arm_name}", 0)
            combined = row.get("rgbInputPrepareWallNs", 0) + row.get("rgbCallerWallNs", 0) + sample.get("callerWallNs", 0) + sample.get("postWallNs", 0)
            check(combined == sample.get("sharedRgbPrepareEventPostNs"), f"{prefix}.{arm_name}: shared-stage counterfactual sum differs")
            check(sample.get("eventOnly50ms") is (sample.get("callerWallNs", BUDGET_NS + 1) <= BUDGET_NS),
                  f"{prefix}.{arm_name}: event budget flag differs")
            check(sample.get("sharedRgbEventPost50ms") is (combined <= BUDGET_NS), f"{prefix}.{arm_name}: combined budget flag differs")
        n = row.get("nodes", 0)
        nonempty += n > 0
        available = n == 0 or all(sample_by_arm[label].get("eventGpuNs", 0) > 0 for label in ("A", "B"))
        if not available:
            gpu_unavailable += 1
        accepted_pairs.append({"windowStartUs": start, "nodes": n, "rgbIndex": row.get("rgbIndex"),
                               "order": row.get("order"), "loadBin": bucket, "gpuAvailable": available, **sample_by_arm})
    partial = data.get("finalPartialWindow")
    if isinstance(partial, dict):
        check(partial.get("windowStartUs") == first + grids * WINDOW_US and
              partial.get("status") == "partial_not_emitted" and partial.get("modelWindowEmitted") is False,
              "Final partial window was emitted or given a wrong boundary")
        inferred_raw += integer(partial, "rawEvents", "partial", 0)
    if full_raw:
        check(inferred_raw == total, "Complete-grid plus final-partial RAW events do not close decoded total")
    check(dict(counts) == data.get("classificationCounts"), "Classification counts differ from window rows")
    check(counts["overflow_rejected"] == stats.get("windowsRejected"), "Overflow windows differ from production rejection count")
    check(emitted == stats.get("windowsEmitted"), "Emitted windows differ from production counter")
    check(data.get("comparedWindows") == len(accepted_pairs), "Compared-window count differs")
    check(data.get("nonEmptyComparedWindows") == nonempty, "Nonempty compared-window count differs")
    check(data.get("pairAttempts") == pair_index, "Attempted-pair count differs")
    check(known_callback_wall <= producer.get("builderCallbackWallNs", 0) + CPU_TOLERANCE_NS,
          "Known nonoverlapping RGB/event/post wall intervals exceed total builder callback wall")
    check(known_callback_cpu <= producer.get("builderCallbackThreadCpuNs", 0) + CPU_TOLERANCE_NS,
          "Known RGB/event/post caller CPU intervals exceed total builder callback caller CPU")
    check(data.get("coverageClosure") is (sum(counts.values()) == grids and counts["overflow_rejected"] == stats.get("windowsRejected") and emitted == stats.get("windowsEmitted")),
          "Reported coverage closure disagrees with independently reconstructed closure")
    all_eligible = emitted == len(accepted_pairs) + counts["unpaired_rgb"]
    check(data.get("allEligibleEmittedWindowsCompared") is all_eligible, "Eligible-window closure differs")
    stop = data.get("stopLatch", {})
    if any(t >= 3 for t in thermal_values):
        check(stop.get("kind") is not None, "Severe thermal observation without a stop latch")
    computed_acceptance = (data.get("completed") is True and full_raw and data.get("rawExpectationsMatched") is True and
                           data.get("coverageClosure") is True and all_eligible and nonempty > 0 and
                           stop.get("kind") is None and data.get("failure") is None)
    check(data.get("recordedRegressionAccepted") is computed_acceptance and
          data.get("receipt", {}).get("accepted") is computed_acceptance, "Acceptance receipt disagrees with gates")
    if stop.get("kind") == "thermal":
        check(data.get("receipt", {}).get("status") == "not_accepted_thermal", "Thermal receipt must explicitly reject acceptance")
    if not computed_acceptance:
        warnings.append("Recorded regression is not accepted; this is evidence of the stop/coverage state, not evidence of a speed improvement.")
    if gpu_unavailable:
        warnings.append(f"{gpu_unavailable} nonempty paired windows have zero/unavailable GPU timing; excluded from GPU latency statistics.")
    for name, arm in (("referenceArm", "A"), ("candidateArm", "B")):
        declared = data.get(name, {})
        check(declared.get("acceptedComparedWindows") == len(accepted_pairs), f"{name} compared denominator differs")
        for key, field in (("eventOnly50ms", "callerWallNs"), ("sharedRgbEventPost50ms", "sharedRgbPrepareEventPostNs")):
            budget = declared.get(key, {})
            actual_pass = sum(p[arm].get(field, BUDGET_NS + 1) <= BUDGET_NS for p in accepted_pairs)
            check(budget.get("passedWindows") == actual_pass and budget.get("fullTimelineDenominator") == grids,
                  f"{name}.{key} numerator/denominator differs")
            expected_ratio = actual_pass / grids if grids else None
            check(budget.get("ratio") == expected_ratio, f"{name}.{key} ratio differs")
    summary = describe_pairs(accepted_pairs, grids)
    by_load = {name: {"classificationCounts": dict(Counter(r.get("status") for r in rows if isinstance(r, dict) and load_bin(r) == name)),
                      **describe_pairs([p for p in accepted_pairs if p["loadBin"] == name], bins[name])}
               for name in BIN_NAMES if bins[name]}
    return {"source": source, "sourceSha256": digest, "runId": data.get("runId"), "session": session,
            "candidate": candidate, "candidateMode": mode, "evidenceConsistent": not errors,
            "errors": errors, "warnings": warnings, "recordedRegressionAccepted": computed_acceptance and not errors,
            "reportedRecordedRegressionAccepted": data.get("recordedRegressionAccepted"),
            "receipt": data.get("receipt"), "stopLatch": stop, "completeRawAudit": full_raw,
            "decodedEvents": total, "complete50msGridDenominator": grids,
            "classificationCounts": dict(counts), "terminalPartialRawEvents": partial.get("rawEvents") if isinstance(partial, dict) else None,
            "headTensorBitExactChecks": head_checks, "maximumSelectedGpuSumErrorNs": max_gpu_sum_error,
            "thermalObserved": sorted(thermal_values), "producerTotalsNs": producer,
            "knownCallbackIntervalsNs": {"wall": known_callback_wall, "threadCpu": known_callback_cpu,
                                         "scope": "A lower bound only; warmup, validation, JSON and callback overhead remain in callback residual."},
            "timing": summary, "byNodeLoad": by_load,
            "pairedWindows": [{"windowStartUs": p["windowStartUs"], "nodes": p["nodes"], "rgbIndex": p["rgbIndex"],
                               "order": p["order"], "loadBin": p["loadBin"],
                               "aEventWallMs": p["A"].get("callerWallNs", 0) / 1e6,
                               "bEventWallMs": p["B"].get("callerWallNs", 0) / 1e6,
                               "aEventCpuMs": p["A"].get("callerThreadCpuNs", 0) / 1e6,
                               "bEventCpuMs": p["B"].get("callerThreadCpuNs", 0) / 1e6,
                               "aEventGpuMs": p["A"].get("eventGpuNs", 0) / 1e6 if p["gpuAvailable"] else None,
                               "bEventGpuMs": p["B"].get("eventGpuNs", 0) / 1e6 if p["gpuAvailable"] else None}
                              for p in accepted_pairs]}


def self_test():
    # Synthetic helper contracts only. These values are never written as device evidence.
    assert distribution([])["count"] == 0
    assert distribution([1, 3])["p50"] == 2
    assert load_bin({"status": "overflow_rejected", "nodes": None}) == "over_capacity"
    assert load_bin({"status": "compared", "nodes": 0}) == "zero_nodes"
    assert load_bin({"status": "thermal_skipped", "nodes": 100_001}) == "100001_to_150000"
    sample = {"callerWallNs": 40_000_000, "callerThreadCpuNs": 10_000_000, "eventGpuNs": 20_000_000,
              "pipelineWallNs": 39_000_000, "postWallNs": 1_000_000, "postThreadCpuNs": 1_000_000,
              "sharedRgbPrepareEventPostNs": 60_000_000,
              "stages": [{"stage": "duplicate", "occurrence": n, **dict.fromkeys(STAGE_FIELDS, 1_000_000)} for n in (0, 1)]}
    pairs = [{"A": sample, "B": copy.deepcopy(sample), "order": "AB", "gpuAvailable": True}]
    result = describe_pairs(pairs, 10)
    assert result["arms"]["A"]["eventOnly50msFullDenominator"] == {"passed": 1, "denominator": 10, "ratio": .1}
    assert result["arms"]["A"]["sharedRgbEventPost50msFullDenominator"]["passed"] == 0
    assert result["arms"]["A"]["selectedStagesMs"]["duplicate"]["gpuNs"]["mean"] == 2
    assert result["pairedBMinusA"]["eventCallerWallMs"]["mean"] == 0
    for _, first, last, grids in EXPECTED.values():
        assert (last - first) // WINDOW_US == grids
    assert original_rgb_index([0., 10., 20.], -1.) == -1
    assert original_rgb_index([0., 10., 20.], 15.) == 1
    # Exercise the full validator with one matched window, rejected windows and a
    # final partial. This is a synthetic schema fixture, not fabricated phone evidence.
    events, first, last, grids = EXPECTED["20260907_175739"]
    producer = {"bytesRead": 1_000_000_000, "decodedEvents": events,
                "rawReadWallNs": 100, "rawReadThreadCpuNs": 50,
                "decodeWallNs": 100, "decodeThreadCpuNs": 50,
                "timestampAuditWallNs": 100, "timestampAuditThreadCpuNs": 50,
                "builderOfferWallNs": 2_000_000_000, "builderExclusiveWallNs": 1_000_000_000,
                "builderExclusiveThreadCpuNs": 500_000_000, "builderCopyWallNs": 100,
                "builderCallbackWallNs": 1_000_000_000, "builderCallbackThreadCpuNs": 500_000_000}
    common = {"firstDecodeBatchId": 0, "lastDecodeBatchId": 1999,
              "producerBeforeFirstTouchingBatch": dict.fromkeys(producer, 0),
              "producerAfterLastTouchingBatch": producer}
    good_sample = {**sample, "stages": [{"stage": "block1", "occurrence": 0,
                                         "wallNs": 25_000_000, "engineWallNs": 24_000_000,
                                         "prepareNs": 1_000_000, "dispatchWallNs": 21_000_000,
                                         "gpuNs": 20_000_000, "readbackNs": 1_000_000}],
                   "observerNs": 0, "started": True, "completed": True,
                   "thermalBefore": 0, "thermalAfter": 0,
                   "callerWallBeginNs": 1_000_000, "callerWallEndNs": 41_000_000,
                   "callerCpuBeginNs": 1_000_000, "callerCpuEndNs": 11_000_000,
                   "eventOnly50ms": True, "sharedRgbEventPost50ms": False}
    tensors = [{"scale": scale, "tensor": tensor, "aElements": 4, "bElements": 4,
                "bitExactAndFinite": True, "headShapeMatches": True, "changedBits": 0,
                "nonfiniteElements": 0, "sameArrayReference": False}
               for scale in (0, 1) for tensor in ("cls", "reg", "obj")]
    compared = {**common, "windowStartUs": first, "windowEndUs": first + WINDOW_US,
                "rawEvents": 5, "modelWindowEmitted": True, "emissionBatchId": 1999,
                "producerAfterEmissionBatch": producer, "status": "compared", "nodes": 5,
                "thermalBeforeWindow": 0, "rgbTargetMs": 25.0, "rgbIndex": 0, "rgbPtsMs": 0.,
                "rgbInputPrepareWallNs": 9_000_000, "rgbCallerWallNs": 10_000_000,
                "rgbInputPrepareThreadCpuNs": 1_000_000, "rgbCallerThreadCpuNs": 1_000_000,
                "pair": 0, "order": "AB", "timingBoundaryChecksPassed": True,
                "arms": [{**copy.deepcopy(good_sample), "arm": "A", "enabled": False},
                         {**copy.deepcopy(good_sample), "arm": "B", "enabled": True}],
                "headComparison": {"aScaleCount": 2, "bScaleCount": 2, "rgbScaleCount": 2,
                                   "bitExactAndFinite": True, "tensors": tensors}}
    quotient, remainder = divmod(events - 6, grids - 1)
    rows = [compared] + [{**common, "windowStartUs": first + i * WINDOW_US,
                         "windowEndUs": first + (i + 1) * WINDOW_US,
                         "rawEvents": quotient + (i <= remainder), "status": "overflow_rejected",
                         "modelWindowEmitted": False, "nodes": None, "nodesLowerBound": 150_001,
                         "emissionBatchId": -1} for i in range(1, grids)]
    reference_declared = {"acceptedComparedWindows": 1,
                          "eventOnly50ms": {"passedWindows": 1, "fullTimelineDenominator": grids, "ratio": 1 / grids},
                          "sharedRgbEventPost50ms": {"passedWindows": 0, "fullTimelineDenominator": grids, "ratio": 0.}}
    fixture = {"benchmarkKind": "kernel_replay_acceptance", "schemaVersion": 1,
               "session": "20260907_175739", "candidate": "synthetic_schema_test_only", "runId": "synthetic",
               "windowUs": WINDOW_US, "capacity": 150_000, "roiLookup": True,
               "nativeBlockInput": True, "nativeBlockBridge": True, "deepPackedEpilogueLanes": 128,
               "detailedProfiling": False, "detailedKernelProfiling": False,
               "continuousRealtimeAccepted": False, "serialHarnessThroughputReported": False,
               "candidateMode": {"block1StaticChannels": True, "vectorizedBlockValidation": False, "vectorizedPoolEventValidation": False},
               "referenceMode": {"block1StaticChannels": False, "vectorizedBlockValidation": False, "vectorizedPoolEventValidation": False},
               "eventMinusRgbMs": 200., "rgbLastPtsTailAllowanceMs": 100, "savedRoi": "synthetic-only",
               "rgbInput": {"pts_ms": [0., 33.333]}, "anchorUs": first - 200_000,
               "firstEventUs": first, "lastEventUs": last, "decodedEvents": events,
               "expectedEvents": events, "expectedFirstEventUs": first, "expectedLastEventUs": last,
               "complete50msGridDenominator": grids, "completeRawAudit": True, "completedRawBatches": 2000,
               "rawPayloadBytesExpected": producer["bytesRead"], "timestampRegressions": 0,
               "producerTotals": producer,
               "builderStats": {"eventsOffered": events, "eventsInRoi": (grids - 1) * 150_000 + 6,
                                "eventsOutsideRoi": 0, "eventsOverflowed": events - ((grids - 1) * 150_000 + 6),
                                "invalidTimestamps": 0, "offerNs": 2_000_000_000, "emitNs": 1_000_000_000,
                                "copyNs": 100, "windowsRejected": grids - 1, "windowsEmitted": 1},
               "windows": rows, "classificationCounts": {"compared": 1, "overflow_rejected": grids - 1},
               "finalPartialWindow": {"windowStartUs": first + grids * WINDOW_US, "status": "partial_not_emitted",
                                      "modelWindowEmitted": False, "rawEvents": 1},
               "comparedWindows": 1, "nonEmptyComparedWindows": 1, "pairAttempts": 1,
               "coverageClosure": True, "allEligibleEmittedWindowsCompared": True,
               "stopLatch": {"kind": None}, "completed": True, "rawExpectationsMatched": True,
               "failure": None, "recordedRegressionAccepted": True,
               "receipt": {"accepted": True, "status": "recorded_numerical_regression_accepted"},
               "referenceArm": reference_declared, "candidateArm": reference_declared}
    valid = audit(fixture, "<synthetic>", "not-device-evidence")
    assert valid["evidenceConsistent"], valid["errors"]
    for candidate in ("layer2_fused", "pool1_validated_handoff", "static_repeat"):
        modern = copy.deepcopy(fixture)
        reference = dict(modern["referenceMode"],block1StaticChannels=True,layer2Mode=0,validatedPoolHandoff=False)
        mode = dict(reference,layer2Mode=3 if candidate == "layer2_fused" else 5 if candidate == "layer2_first_fused" else 6 if candidate == "layer2_second_fused" else 0,
                    validatedPoolHandoff=candidate == "pool1_validated_handoff")
        modern.update(schemaVersion=2,basePreset="static",candidate=candidate,referenceMode=reference,
                      candidateMode=mode,poolTapCache=False,residentPoolEvents=False)
        for row in modern["windows"]:
            for arm in row.get("arms", []): arm["actualMode"] = copy.deepcopy(mode if arm["arm"] == "B" else reference)
        result = audit(modern,"<synthetic>","not-device-evidence")
        assert result["evidenceConsistent"], result["errors"]
        broken = copy.deepcopy(modern)
        broken["windows"][0]["arms"][0]["actualMode"]["layer2Mode"] = 99
        assert not audit(broken,"<synthetic>","not-device-evidence")["evidenceConsistent"]
        broken = copy.deepcopy(modern); broken["referenceMode"]["block1StaticChannels"] = False
        assert not audit(broken,"<synthetic>","not-device-evidence")["evidenceConsistent"]
    combo = copy.deepcopy(modern)
    combo.update(schemaVersion=3,candidate="pool1_resident_validated")
    combo["referenceMode"]["residentPoolEvents"] = False
    combo["candidateMode"] = dict(combo["referenceMode"],residentPoolEvents=True,validatedPoolHandoff=True)
    for row in combo["windows"]:
        for arm in row.get("arms",[]): arm["actualMode"] = copy.deepcopy(combo["candidateMode"] if arm["arm"]=="B" else combo["referenceMode"])
    result = audit(combo,"<synthetic>","not-device-evidence")
    assert result["evidenceConsistent"],result["errors"]
    broken = copy.deepcopy(combo); broken["candidateMode"]["residentPoolEvents"] = False
    assert not audit(broken,"<synthetic>","not-device-evidence")["evidenceConsistent"]
    for name in ("pool1_taps_neon", "pool1_resident_vector", "layer2_first_fused", "layer2_second_fused"):
        newest = copy.deepcopy(combo)
        newest.update(schemaVersion=4,candidate=name,poolTapVectorized=False)
        newest["referenceMode"]["poolTapVectorized"] = False
        newest["candidateMode"] = dict(newest["referenceMode"],
            poolTapVectorized=name not in ("layer2_first_fused", "layer2_second_fused"), layer2Mode=5 if name == "layer2_first_fused" else 6 if name == "layer2_second_fused" else 0,
            residentPoolEvents=name == "pool1_resident_vector", validatedPoolHandoff=name == "pool1_resident_vector")
        for row in newest["windows"]:
            for arm in row.get("arms",[]): arm["actualMode"] = copy.deepcopy(newest["candidateMode"] if arm["arm"]=="B" else newest["referenceMode"])
        result = audit(newest,"<synthetic>","not-device-evidence")
        assert result["evidenceConsistent"],result["errors"]
        for field in ("poolTapVectorized","residentPoolEvents","layer2Mode"):
            broken = copy.deepcopy(newest); del broken["candidateMode"][field]
            assert not audit(broken,"<synthetic>","not-device-evidence")["evidenceConsistent"]
        broken = copy.deepcopy(newest); broken["schemaVersion"] = 3
        assert not audit(broken,"<synthetic>","not-device-evidence")["evidenceConsistent"]
    ahead = copy.deepcopy(newest)
    ahead_reference = dict(block1StaticChannels=True,vectorizedBlockValidation=False,vectorizedPoolEventValidation=False,
        layer2Mode=6,validatedPoolHandoff=False,residentPoolEvents=False,poolTapVectorized=False,
        combined=False,poolPrepareAheadMode=0,nativeEventValidation=False)
    ahead_mode = dict(ahead_reference,vectorizedBlockValidation=True,validatedPoolHandoff=True,residentPoolEvents=True,
        combined=True,poolPrepareAheadMode=2,nativeEventValidation=True)
    ahead.update(poolPrepareAheadStudy=True,candidate="pool_ahead_combined",referenceMode=ahead_reference,
        candidateMode=ahead_mode,residentPoolEvents=True)
    for row in ahead["windows"]:
        for arm in row.get("arms",[]):
            arm["actualMode"]=copy.deepcopy(ahead_mode if arm["arm"]=="B" else ahead_reference)
        if row.get("status")=="compared":
            row["aheadUsageBefore"]=[0]*10
            row["aheadUsageAfter"]=([1,1,1,0,0] if row["nodes"]>0 else [0]*5)+[0]*5
    result=audit(ahead,"<synthetic>","not-device-evidence")
    assert result["evidenceConsistent"],result["errors"]
    for field in ("nativeEventValidation","poolPrepareAheadMode","vectorizedBlockValidation"):
        broken=copy.deepcopy(ahead);del broken["candidateMode"][field]
        assert not audit(broken,"<synthetic>","not-device-evidence")["evidenceConsistent"]
    for value in (None,[],[True]*10,[0]*10,["0"]*10):
        broken=copy.deepcopy(ahead)
        row=next(x for x in broken["windows"] if x.get("status")=="compared" and x["nodes"]>0)
        row["aheadUsageAfter"]=value
        assert not audit(broken,"<synthetic>","not-device-evidence")["evidenceConsistent"]
    bad = copy.deepcopy(fixture)
    bad["windows"][0]["headComparison"]["tensors"][0]["changedBits"] = 1
    assert not audit(bad, "<synthetic>", "not-device-evidence")["evidenceConsistent"]
    bad = copy.deepcopy(fixture)
    bad["complete50msGridDenominator"] -= 1
    assert not audit(bad, "<synthetic>", "not-device-evidence")["evidenceConsistent"]
    hot = copy.deepcopy(fixture)
    hot["stopLatch"] = {"kind": "thermal"}
    hot["receipt"] = {"status": "not_accepted_thermal", "accepted": False}
    hot["recordedRegressionAccepted"] = False
    valid_hot = audit(hot, "<synthetic>", "not-device-evidence")
    assert valid_hot["evidenceConsistent"] and not valid_hot["recordedRegressionAccepted"], valid_hot["errors"]
    print("PASS synthetic helper/full-schema/tamper/thermal contracts; no device result generated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.input or not args.output:
        parser.error("--input and --output are required unless --self-test is used")
    receipts = []
    for path in args.input:
        raw = path.read_bytes()
        receipts.append(audit(json.loads(raw), str(path), hashlib.sha256(raw).hexdigest()))
    identity = [(x["session"], x["candidate"], x["runId"]) for x in receipts]
    duplicate = len(set(identity)) != len(identity)
    report = {"schemaVersion": 1, "analysisKind": "full_raw_kernel_replay_audit",
              "evidenceConsistent": not duplicate and all(x["evidenceConsistent"] for x in receipts),
              "duplicateReceiptIdentity": duplicate,
              "units": "Latency statistics are milliseconds; explicit *Ns producer/clock fields remain nanoseconds.",
              "method": "Each complete matched head-bit-exact A/B window contributes once. Skip/overflow/no-RAW grids remain in coverage denominators. Quantiles are descriptive; no IID inference across temporally adjacent windows. Candidate identity is read from each receipt, not inferred from filename. Sessions and repeated runs remain separate.",
              "limitations": ["No live/realtime/APP FPS claim; dual-arm serial harness elapsed is not throughput.",
                              "Event-only and shared-RGB/event/post budgets exclude producer work; producer boundary spans overlap and cannot be added per window.",
                              "Selected native GPU parents are not pure convolution/graph active cycles; do not add GPU children to parents or GPU duration to dispatch wall.",
                              "CPU means the calling thread only, not per-stage/device/process CPU.",
                              "Original RAW bytes were counted/decoded with fixed event/timestamp expectations; receipt SHA authenticates this JSON, not an absent original RAW SHA."],
              "receipts": receipts}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "evidenceConsistent": report["evidenceConsistent"],
                      "receipts": [{"session": x["session"], "candidate": x["candidate"], "accepted": x["recordedRegressionAccepted"],
                                    "grids": x["complete50msGridDenominator"], "compared": x["timing"]["comparedWindows"],
                                    "errors": len(x["errors"])} for x in receipts]}, ensure_ascii=False))
    return 0 if report["evidenceConsistent"] else 1


if __name__ == "__main__":
    sys.exit(main())
