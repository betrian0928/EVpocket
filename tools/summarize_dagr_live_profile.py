"""Summarize live DAGr diagnostic logs without adding overlapping worker clocks.

Usage: python tools/summarize_dagr_live_profile.py --log continuous-logcat.txt
       --sustained dagr-sustained.json --output live-profile-summary.json
Only observed first-to-last cumulative deltas are used. Sampled renderer snapshots
are explicitly not independent frames. This tool never infers sensor exposure latency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

TAGS = ("DAGR_LIVE_JSON", "DAGR_PROCESSOR_PROFILE_JSON", "DAGR_SESSION_PROFILE_JSON",
        "DAGR_USB_PROFILE_JSON", "DAGR_LIVE_STAGE_JSON", "DAGR_LIVE_INPUT_JSON")
MARKER = re.compile(r"\b(" + "|".join(TAGS) + r")\s+")
LIVE_PARTS = ("imagePreprocessNs", "rgbTotalNs", "stageGapNs", "eventWallNs", "postprocessNs")
PROC_PARTS = ("eventRunWallNs", "corePostWallNs", "tailWallNs")
CPU_PARTS = ("eventRunCpuNs", "corePostCpuNs", "tailCpuNs")
CPU_TOLERANCE_NS = 100_000


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def metric(values, scale=1e6):
    values = sorted(x for x in values if numeric(x))
    if not values:
        return None
    ix = (len(values) - 1) * .9
    low, high = math.floor(ix), math.ceil(ix)
    return {"samples": len(values), "mean": statistics.fmean(values) / scale,
            "p50": statistics.median(values) / scale,
            "p90Linear": (values[low] + (values[high] - values[low]) * (ix - low)) / scale,
            "min": values[0] / scale, "max": values[-1] / scale}


def metrics(rows, fields):
    return {field: metric([row.get(field) for row in rows]) for field in fields}


def parse_log(path):
    groups = {tag: [] for tag in TAGS}
    malformed = []
    previous_input = None
    decoder = json.JSONDecoder()
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1):
        match = MARKER.search(line)
        if not match:
            continue
        tag = match.group(1)
        try:
            row, _ = decoder.raw_decode(line[match.end():].lstrip())
            if not isinstance(row, dict):
                raise ValueError("record is not an object")
        except (ValueError, json.JSONDecodeError) as error:
            malformed.append({"line": line_number, "tag": tag, "error": str(error)})
            continue
        row = dict(row, _line=line_number)
        groups[tag].append(row)
        if tag == "DAGR_LIVE_INPUT_JSON":
            previous_input = row
        if tag == "DAGR_SESSION_PROFILE_JSON" and row.get("phase") == "input_cumulative":
            # Source emits this immediately after the ordinary cumulative input record.
            if previous_input is not None and line_number - previous_input["_line"] <= 10:
                previous_input["hostEndNs"] = row.get("hostEndNs")
                previous_input = None
    return groups, malformed


def unique_windows(rows):
    by_window = defaultdict(list)
    for row in rows:
        if numeric(row.get("windowStartUs")):
            by_window[row["windowStartUs"]].append(row)
    return ({key: values[0] for key, values in by_window.items() if len(values) == 1},
            {str(key): len(values) for key, values in by_window.items() if len(values) > 1})


def closure(rows, total, parts):
    deltas = []
    invalid = []
    unavailable = 0
    for row in rows:
        values = [row.get(total)] + [row.get(field) for field in parts]
        if not all(numeric(value) for value in values):
            unavailable += 1
            continue
        delta = values[0] - sum(values[1:])
        deltas.append(delta)
        if delta != 0 or min(values) < 0:
            invalid.append({"windowStartUs": row.get("windowStartUs"), "line": row.get("_line"),
                            "deltaNs": delta, "negativeComponent": min(values) < 0})
    return {"checked": len(deltas), "unavailable": unavailable, "failures": invalid,
            "maxAbsoluteResidualNs": max(map(abs, deltas), default=None)}


def cumulative_segments(rows, fields, identity=None):
    """Never sum cumulative snapshots; partition resets and subtract segment endpoints."""
    buckets = defaultdict(list)
    for row in rows:
        buckets[identity(row) if identity else "session"].append(row)
    result = []
    for owner, bucket in buckets.items():
        segments = []
        for row in bucket:
            if segments:
                previous = segments[-1][-1]
                decreases = [field for field in fields if numeric(row.get(field)) and
                             numeric(previous.get(field)) and row[field] < previous[field]]
                time_reversed = numeric(row.get("hostEndNs")) and numeric(previous.get("hostEndNs")) and row["hostEndNs"] < previous["hostEndNs"]
            else:
                decreases, time_reversed = [], False
            if not segments or decreases or time_reversed:
                segments.append([])
            segments[-1].append(row)
        for index, segment in enumerate(segments):
            first, last = segment[0], segment[-1]
            delta = {field: last[field] - first[field] for field in fields
                     if numeric(first.get(field)) and numeric(last.get(field))}
            result.append({"owner": owner, "segment": index, "snapshots": len(segment),
                           "firstHostNs": first.get("hostEndNs"), "lastHostNs": last.get("hostEndNs"),
                           "observedSpanSeconds": (last["hostEndNs"] - first["hostEndNs"]) / 1e9
                               if numeric(first.get("hostEndNs")) and numeric(last.get("hostEndNs")) else None,
                           "delta": delta, "firstLine": first["_line"], "lastLine": last["_line"],
                           "prefixBeforeFirstSnapshotExcluded": True})
    return result


def ratio(delta, numerator, denominator, scale=1e6):
    value, count = delta.get(numerator), delta.get(denominator)
    if not numeric(value) or not numeric(count) or value < 0 or count <= 0:
        return None
    return {"value": value / count / scale, "numerator": numerator,
            "denominator": denominator, "count": count}


def observed_rate(segment, field, scale=1):
    """Counter unit / observed second. Missing or zero-span intervals stay unknown."""
    span, value = segment.get("observedSpanSeconds"), segment["delta"].get(field)
    if not numeric(span) or span <= 0 or not numeric(value) or value < 0:
        return None
    return value / scale / span


def input_summary(rows, sustained_first=None, sustained_last=None):
    fields = ("dequeuedBatches", "queueAgeSumNs", "builderCalls", "builderCallWallNs",
              "builderCallCpuNs", "builderCallCpuSamples", "emitCallbacks", "emitCallbackWallNs",
              "emitCallbackCpuNs", "emitCallbackCpuSamples", "builderExclusiveCpuNs", "builderExclusiveCpuSamples")
    segments = cumulative_segments(rows, fields)
    for segment in segments:
        delta = segment["delta"]
        if all(numeric(delta.get(field)) for field in ("builderCallWallNs", "emitCallbackWallNs")):
            delta["builderExclusiveWallNs"] = delta["builderCallWallNs"] - delta["emitCallbackWallNs"]
        segment["meansMs"] = {
            "queueAgePerDequeuedBatch": ratio(delta, "queueAgeSumNs", "dequeuedBatches"),
            "builderCallWall": ratio(delta, "builderCallWallNs", "builderCalls"),
            "builderCallCpuAvailableSamples": ratio(delta, "builderCallCpuNs", "builderCallCpuSamples"),
            "builderExclusiveWall": ratio(delta, "builderExclusiveWallNs", "builderCalls"),
            "builderExclusiveCpuAvailableSamples": ratio(delta, "builderExclusiveCpuNs", "builderExclusiveCpuSamples"),
            "emitWallPerCallback": ratio(delta, "emitCallbackWallNs", "emitCallbacks"),
            "emitCpuAvailableSamples": ratio(delta, "emitCallbackCpuNs", "emitCallbackCpuSamples")}
        segment["valid"] = all(value >= 0 for value in delta.values()) and all(
            delta.get(cpu_count, 0) <= delta.get(count, 0) for cpu_count, count in (
                ("builderCallCpuSamples", "builderCalls"), ("builderExclusiveCpuSamples", "builderCalls"),
                ("emitCallbackCpuSamples", "emitCallbacks")))
        segment["ratesPerObservedSecond"] = {
            "dequeuedBatches": observed_rate(segment, "dequeuedBatches"),
            "builderCallCpuMs": observed_rate(segment, "builderCallCpuNs", 1e6),
            "builderExclusiveCpuMs": observed_rate(segment, "builderExclusiveCpuNs", 1e6),
            "emitCallbackCpuMs": observed_rate(segment, "emitCallbackCpuNs", 1e6),
            "builderExclusiveWallMs": observed_rate(segment, "builderExclusiveWallNs", 1e6)}
        segment["cpuRatesCompleteForProfiledCalls"] = delta.get("builderCallCpuSamples") == delta.get("builderCalls") and delta.get("emitCallbackCpuSamples") == delta.get("emitCallbacks")
        segment["lastSnapshotSecondsAfterSustainedStart"] = (segment["lastHostNs"] - sustained_first) / 1e9 if numeric(segment.get("lastHostNs")) and numeric(sustained_first) else None
    last_observed = max((s["lastHostNs"] for s in segments if numeric(s.get("lastHostNs"))), default=None)
    return {"segments": segments, "percentilesUnavailable": True,
            "lastObservedSnapshotNs": last_observed,
            "unobservedTailSeconds": (sustained_last - last_observed) / 1e9 if numeric(last_observed) and numeric(sustained_last) else None,
            "unobservedTailIsUnknownNotZero": True,
            "scope": "Cumulative sums permit means only. Rates use each segment's first-to-last observed span, never the full sustained-test duration. Input logs can stop during thermal pause; later input CPU/counters are unknown, not zero. Builder call includes emit callback; exclusive wall subtracts it. Queue age includes producer ring copy and starts after offerEvents lock acquisition."}


def usb_summary(rows):
    flattened = []
    interval_names = ("decode", "dispatch", "urbDirectToHeapCopy", "previewEnqueue")
    flat_fields = ["dequeuedBlocks", "staleBlocks", "queueAgeSumNs", "decodedEvents", "previewBlocksDropped"]
    for row in rows:
        flat = {key: row[key] for key in ("_line", "phase", "hostStartNs", "hostEndNs") if key in row}
        flat.update({field: row[field] for field in flat_fields if field in row})
        for phase in interval_names:
            for field, value in row.get(phase, {}).items():
                if field in ("samples", "wallNs", "threadCpuNs", "threadCpuSamples"):
                    flat[f"{phase}.{field}"] = value
        flattened.append(flat)
    fields = flat_fields + [f"{name}.{field}" for name in interval_names
                           for field in ("samples", "wallNs", "threadCpuNs", "threadCpuSamples")]
    segments = cumulative_segments(flattened, fields,
        identity=lambda row: f"{row.get('phase')}:{row.get('hostStartNs')}")
    for segment in segments:
        delta = segment["delta"]
        segment["meansMs"] = {"queueAgePerDequeuedBlock": ratio(delta, "queueAgeSumNs", "dequeuedBlocks")}
        for phase in interval_names:
            if f"{phase}.samples" not in delta:
                continue
            segment["meansMs"][phase] = {
                "wall": ratio(delta, f"{phase}.wallNs", f"{phase}.samples"),
                "cpuAvailableSamples": ratio(delta, f"{phase}.threadCpuNs", f"{phase}.threadCpuSamples")}
        segment["valid"] = all(value >= 0 for value in delta.values()) and all(
            delta.get(f"{phase}.threadCpuSamples", 0) <= delta.get(f"{phase}.samples", 0)
            for phase in interval_names)
        segment["ratesPerObservedSecond"] = {
            "decodedMillionEvents": observed_rate(segment, "decodedEvents", 1e6),
            "dequeuedBlocks": observed_rate(segment, "dequeuedBlocks"),
            "staleBlocks": observed_rate(segment, "staleBlocks"),
            "previewBlocksDropped": observed_rate(segment, "previewBlocksDropped")}
        measured_cpu = 0
        complete_cpu = True
        phase_rates = {}
        for phase in interval_names:
            if f"{phase}.samples" in delta:
                phase_rates[phase] = {
                    "wallMsPerObservedSecond": observed_rate(segment, f"{phase}.wallNs", 1e6),
                    "cpuMsPerObservedSecond": observed_rate(segment, f"{phase}.threadCpuNs", 1e6),
                    "samplesPerObservedSecond": observed_rate(segment, f"{phase}.samples"),
                    "cpuCompleteForProfiledCalls": delta.get(f"{phase}.threadCpuSamples") == delta[f"{phase}.samples"]}
                complete_cpu = complete_cpu and phase_rates[phase]["cpuCompleteForProfiledCalls"]
                measured_cpu += delta.get(f"{phase}.threadCpuNs", 0)
        segment["phaseRates"] = phase_rates
        segment["measuredDisjointCpuMsPerObservedSecond"] = measured_cpu / 1e6 / segment["observedSpanSeconds"] if numeric(segment.get("observedSpanSeconds")) and segment["observedSpanSeconds"] > 0 else None
        segment["cpuRatesCompleteForProfiledCalls"] = complete_cpu
        segment["measuredCpuExcludesUninstrumentedWorkerWork"] = True
    return {"segments": segments, "percentilesUnavailable": True,
            "scope": "Each phase and owner hostStartNs is a separate connection/worker lifetime. First-to-last deltas only; reader and preview run concurrently. Dispatch includes DAGr offerEvents and renderer ingest; do not add those children again.",
            "unmeasured": ["USB requestWait", "camera exposure to USB completion", "raw recording work", "URB requeue"]}


def usb_by_thermal(rows, samples):
    """Use only whole cumulative deltas bracketed by observed same-level samples."""
    runs = []
    for sample in samples:
        if not numeric(sample.get("hostNs")) or not numeric(sample.get("thermal")):
            continue
        if not runs or runs[-1][0].get("thermal") != sample["thermal"]:
            runs.append([])
        runs[-1].append(sample)
    output = []
    for run in runs:
        start, end = run[0]["hostNs"], run[-1]["hostNs"]
        contained = [row for row in rows if numeric(row.get("hostEndNs")) and start <= row["hostEndNs"] <= end]
        output.append({"thermal": run[0]["thermal"], "firstSameLevelSampleNs": start,
            "lastSameLevelSampleNs": end, "sameLevelObservedSpanSeconds": (end - start) / 1e9,
            "thermalSnapshots": len(run), "usb": usb_summary(contained)})
    return {"intervals": output,
            "scope": "Contiguous equal-thermal-status observations only. Each USB owner/phase subtracts its first from last cumulative snapshot wholly inside that interval; no interpolation or straddling boundary deltas. Thermal state between 500ms observations is not proven constant. Compare against actualPublications before treating a thermal interval as an inference pause; CPU values are measured USB phases only."}


def sustained_summary(document):
    samples = document.get("samples", [])
    samples = [row for row in samples if numeric(row.get("hostNs"))]
    if not samples:
        return {"samples": 0}, None, None
    first, last = samples[0]["hostNs"], samples[-1]["hostNs"]
    dwell = defaultdict(int)
    invalid_order = 0
    for a, b in zip(samples, samples[1:]):
        elapsed = b["hostNs"] - a["hostNs"]
        if elapsed < 0:
            invalid_order += 1
            continue
        dwell[str(a.get("thermal", "unavailable"))] += elapsed
    result_changes = []
    prior = None
    seen_windows = set()
    for row in samples:
        current = row.get("windowEndUs")
        if numeric(current):
            seen_windows.add(current)
            if prior is not None and current != prior:
                result_changes.append(row["hostNs"])
            prior = current
    preview = [row["preview"] for row in samples if isinstance(row.get("preview"), dict)]
    presentations = {row["lastPresentationNs"] for row in preview if numeric(row.get("lastPresentationNs")) and row["lastPresentationNs"] > 0}
    inputs = {row["latestInputUs"] for row in preview if numeric(row.get("latestInputUs"))}
    scalar_fields = ("fps", "frameWorkMs", "maxFrameGapMs", "displayLagMs", "latestBatchAgeMs", "queueDepth")
    return {"samples": len(samples), "requestedDurationSeconds": document.get("durationSeconds"),
            "observedSpanSeconds": (last - first) / 1e9, "hostOrderFailures": invalid_order,
            "thermalSamples": dict(Counter(str(row.get("thermal")) for row in samples)),
            "thermalDwellSeconds": {key: value / 1e9 for key, value in dwell.items()},
            "thermalDwellScope": "Left-held labels between adjacent 500ms snapshots; last partial interval and transition times unknown.",
            "observedDistinctResultWindowsLowerBound": len(seen_windows),
            "observedResultValueTransitions": len(result_changes),
            "resultValueTransitionsAreNotNecessarilyNewResults": True,
            "lastObservedResultChangeSecondsAfterStart": (result_changes[-1] - first) / 1e9 if result_changes else None,
            "noObservedResultChangeTailSeconds": (last - result_changes[-1]) / 1e9 if result_changes else (last - first) / 1e9,
            "preview": {"snapshots": len(preview), "observedDistinctPresentationTimestampsLowerBound": len(presentations),
                "observedDistinctLatestInputsLowerBound": len(inputs),
                "lastPresentationAgeAtFinalSnapshotMs": (last - max(presentations)) / 1e6 if presentations else None,
                "thermalTargetFpsSnapshotCounts": dict(Counter(str(row.get("thermalTargetFps")) for row in preview)),
                "snapshotMetrics": {field: metric([row.get(field) for row in preview], 1) for field in scalar_fields},
                "independentFrames": False,
                "scope": "Repeated 500ms observations of renderer rolling summaries. Counts are lower bounds; percentiles describe snapshots, not frame-latency distributions. Display lag begins after decoded renderer input, not exposure."}}, first, last


def analyze(log_path, sustained_path):
    groups, malformed = parse_log(log_path)
    sustained_document = json.loads(sustained_path.read_text(encoding="utf-8-sig"))
    sustained, first, last = sustained_summary(sustained_document)
    def in_span(row):
        return first is None or (numeric(row.get("hostEndNs")) and first <= row["hostEndNs"] <= last)
    proc_all = groups["DAGR_PROCESSOR_PROFILE_JSON"]
    proc = [row for row in proc_all if in_span(row)]
    proc_map, duplicate_proc = unique_windows(proc)
    live_map, duplicate_live = unique_windows(groups["DAGR_LIVE_JSON"])
    live = [live_map[key] for key in proc_map if key in live_map]
    session = [row for row in groups["DAGR_SESSION_PROFILE_JSON"] if in_span(row)]
    calls_map, duplicate_calls = unique_windows([row for row in session if row.get("phase") == "event_call"])
    phases = defaultdict(list)
    for row in session:
        phases[row.get("phase", "unknown")].append(row)
    session_table = {phase: {"records": len(rows), "metricsMs": metrics(rows, ("wallNs", "threadCpuNs", "lockWaitNs")),
                           "succeeded": dict(Counter(str(row.get("succeeded")) for row in rows))}
                     for phase, rows in phases.items() if phase != "input_cumulative"}
    call_deltas, call_cpu_deltas, call_failures = [], [], []
    for key in proc_map.keys() & calls_map.keys():
        p, call = proc_map[key], calls_map[key]
        delta = call["wallNs"] - p["methodWallNs"]
        call_deltas.append(delta)
        valid = call["hostStartNs"] <= p["hostStartNs"] <= p["hostEndNs"] <= call["hostEndNs"] and delta >= 0
        if numeric(call.get("threadCpuNs")) and numeric(p.get("methodCpuNs")):
            cpu_delta = call["threadCpuNs"] - p["methodCpuNs"]
            call_cpu_deltas.append(cpu_delta)
            valid = valid and cpu_delta >= -CPU_TOLERANCE_NS
        if not valid:
            call_failures.append({"windowStartUs": key, "callerMinusProcessorNs": delta})
    stage_rows = [row for row in groups["DAGR_LIVE_STAGE_JSON"] if row.get("windowStartUs") in proc_map]
    stage_groups = defaultdict(list)
    # Repeated relative_coordinates stages are summed within each sampled window.
    per_window = defaultdict(lambda: defaultdict(list))
    for row in stage_rows:
        per_window[row["windowStartUs"]][row["stage"]].append(row)
    stage_fields = ("wallNs", "threadCpuNs", "gpuNs", "engineWallNs", "prepareNs", "dispatchWallNs", "readbackNs")
    for window in per_window.values():
        for name, rows in window.items():
            stage_groups[name].append({field: sum(row[field] for row in rows) if all(numeric(row.get(field)) for row in rows) else None for field in stage_fields})
    stage_table = {name: {"sampledWindows": len(rows), "metricsMs": metrics(rows, stage_fields),
                          "overlap": "included in image_sample parent" if re.match(r"image_sample\d+_(alloc|sample)$", name) else "top-level stage"}
                   for name, rows in stage_groups.items()}
    publications = [row for row in phases.get("result_publish", []) if row.get("published") is True]
    publication_map, duplicate_publications = unique_windows(publications)
    host_latency_rows = []
    host_latency_failures = []
    for window in publication_map.keys() & proc_map.keys() & live_map.keys():
        publish, processor, legacy = publication_map[window], proc_map[window], live_map[window]
        required = (publish.get("publishedNs"), processor.get("hostStartNs"),
                    processor.get("eventRunWallNs"), processor.get("corePostWallNs"),
                    legacy.get("processingNs"), legacy.get("completedAfterArrivalNs"))
        if not all(numeric(value) for value in required):
            host_latency_failures.append({"windowStartUs": window, "reason": "missing duration/host timestamp"})
            continue
        core_end = processor["hostStartNs"] + processor["eventRunWallNs"] + processor["corePostWallNs"]
        tail_to_publish = publish["publishedNs"] - core_end
        row = {"windowStartUs": window, "coreEndNs": core_end, "publishedNs": publish["publishedNs"],
               "tailToPublishNs": tail_to_publish,
               "rgbStartToPublishNs": legacy["processingNs"] + tail_to_publish,
               "closingBatchArrivalToPublishNs": legacy["completedAfterArrivalNs"] + tail_to_publish}
        if min(row[field] for field in ("tailToPublishNs", "rgbStartToPublishNs", "closingBatchArrivalToPublishNs")) < 0:
            host_latency_failures.append(dict(row, reason="negative host interval"))
            continue
        host_latency_rows.append(row)
    host_latency_rows.sort(key=lambda row: row["publishedNs"])
    published_times = sorted(set(row["publishedNs"] for row in publications if numeric(row.get("publishedNs"))))
    interval_ns = [b - a for a, b in zip(published_times, published_times[1:])]
    counter_fields = ("batchesOffered", "batchesAccepted", "batchesRejected", "batchesDroppedByCount", "batchesDroppedByEvents", "eventsDropped", "windowsCompleted", "windowsNoImage", "windowsReplaced", "windowsStale", "windowsProcessed", "stagedReplaced", "rgbStagesPrepared", "eventsOffered", "eventsInRoi", "eventsOutsideRoi", "eventsOverflowed", "windowsEmitted", "windowsRejected")
    counters = cumulative_segments([row for row in groups["DAGR_LIVE_INPUT_JSON"] if in_span(row)], counter_fields)
    checks = {"legacyProcessingFivePartClosure": closure(live, "processingNs", LIVE_PARTS),
              "processorWallThreePartClosure": closure(proc, "methodWallNs", PROC_PARTS),
              "processorCpuThreePartClosure": closure(proc, "methodCpuNs", CPU_PARTS),
              "sessionCallCoversProcessorTail": {"matchedWindows": len(call_deltas), "failures": call_failures,
                  "callerMinusProcessorWallMs": metric(call_deltas), "callerMinusProcessorCpuMs": metric(call_cpu_deltas),
                  "scope": "Caller includes the processor's own profile-log serialization and JNI/API return overhead; processor method timer excludes its final profile log."}}
    return {"sources": {"log": {"path": str(log_path.resolve()), "sha256": hashlib.sha256(log_path.read_bytes()).hexdigest()},
                        "sustained": {"path": str(sustained_path.resolve()), "sha256": hashlib.sha256(sustained_path.read_bytes()).hexdigest()}},
            "scope": "Host monotonic sustained-snapshot interval. CPU is current-thread active time; GPU command time overlaps waiting wall. Concurrent workers and parent/child rows must not be added. Means are additive only within an explicitly closed per-window partition; medians are not.",
            "recordsParsed": {tag: len(rows) for tag, rows in groups.items()}, "malformedRecords": malformed,
            "sustained": sustained,
            "joinedWindowCoverage": {"processorInSustainedInterval": len(proc), "uniqueProcessorWindows": len(proc_map),
                "liveJoined": len(live), "missingLiveWindows": sorted(proc_map.keys() - live_map.keys()),
                "duplicateProcessorWindowsExcludedFromJoins": duplicate_proc, "duplicateLiveWindowsExcludedFromJoins": duplicate_live,
                "duplicateEventCallWindowsExcludedFromJoins": duplicate_calls},
            "checks": checks,
            "liveWindowMetricsMs": metrics(live, LIVE_PARTS + ("processingNs", "gpuNs", "eventStartAfterArrivalNs", "completedAfterArrivalNs", "rgbInferenceNs", "rgbPrepareNs", "rgbCopyNs")),
            "processorMetricsMs": metrics(proc, PROC_PARTS + CPU_PARTS + ("methodWallNs", "methodCpuNs")),
            "processorTailByExtraDiagnostics": {str(flag): {"windows": len(rows := [row for row in proc if row.get("extraDiagnostics") is flag]), "metricsMs": metrics(rows, ("tailWallNs", "tailCpuNs"))} for flag in (False, True)},
            "sessionPhases": session_table, "inputCumulative": input_summary(phases.get("input_cumulative", []), first, last),
            "usbCumulative": usb_summary([row for row in groups["DAGR_USB_PROFILE_JSON"] if in_span(row)]),
            "usbByThermalStableIntervals": usb_by_thermal(groups["DAGR_USB_PROFILE_JSON"], sustained_document.get("samples", [])),
            "detectionsObserved": {"completedInferenceWindows": len(live),
                "windowsWithDetectionCount": sum(numeric(row.get("detections")) for row in live),
                "zeroDetectionWindows": sum(row.get("detections") == 0 for row in live),
                "positiveDetectionWindows": sum(numeric(row.get("detections")) and row["detections"] > 0 for row in live),
                "firstCompletedSecondsAfterStart": min((proc_map[row["windowStartUs"]]["hostEndNs"] - first) / 1e9 for row in live) if live and numeric(first) else None,
                "lastCompletedSecondsAfterStart": max((proc_map[row["windowStartUs"]]["hostEndNs"] - first) / 1e9 for row in live) if live and numeric(first) else None,
                "scope": "Only completed inference logs in the measured interval. A paused/stale/no-result tail is not a zero-detection evaluation; no labels, calibration or accuracy claim."},
            "inputAdmissionCounterDeltas": {"segments": counters,
                "scope": "Raw counters retained with observed endpoints. No inferred total-window coverage: builder counters may reset on revision while session counters remain cumulative; discarded partial windows and gaps need separate denominators."},
            "stageSampling": {"policy": "Existing diagnostic block every 20 completed processor calls; startup and selection biases apply", "sampledWindows": len(per_window), "rows": len(stage_rows), "stages": stage_table},
            "actualPublications": {"publishedRecords": len(publications), "distinctPublishedHostTimestamps": len(published_times),
                "newResultsPerObservedSecond": len(published_times) / ((last - first) / 1e9) if published_times and first is not None and last > first else None,
                "intervalMs": metric(interval_ns),
                "lastPublicationSecondsAfterStart": (published_times[-1] - first) / 1e9 if published_times and first is not None else None,
                "tailWithoutPublicationSeconds": (last - published_times[-1]) / 1e9 if published_times and last is not None else None,
                "scope": "Published inference results from logs, not display frames or sensor windows; absent logs cannot prove zero publication."},
            "hostInputToPublication": {
                "uniquePublishedWindows": len(publication_map), "matchedValidWindows": len(host_latency_rows),
                "missingUniqueLiveOrProcessorWindows": sorted(publication_map.keys() - (proc_map.keys() & live_map.keys())),
                "duplicatePublishedWindowsExcluded": duplicate_publications, "failures": host_latency_failures,
                "metricsMs": metrics(host_latency_rows, ("tailToPublishNs", "rgbStartToPublishNs", "closingBatchArrivalToPublishNs")),
                "windows": host_latency_rows,
                "formula": "coreEnd=processor.hostStartNs+eventRunWallNs+corePostWallNs; tailToPublish=publishedNs-coreEnd; rgbStartToPublish=live.processingNs+tailToPublish; closingBatchArrivalToPublish=live.completedAfterArrivalNs+tailToPublish",
                "scope": "Joined per published window before statistics; includes tail diagnostics, processor profile log and session gap before publication. RGB start is prepareRgb start. Arrival is closing decoded batch offerEvents timestamp after session-lock acquisition; excludes upstream USB/decode, earlier batches, sensor exposure and first display/overlay presentation."},
            "limitations": ["No exposure-to-photon latency or hardware clock-synchronization measurement", "Detailed profiling changes workload; use the separate fixed-window off/on test for overhead", "Input and USB cumulative records permit weighted means, not per-call P50/P90", "Thermal pauses, dropped batches, unmatched inputs and overwritten windows must stay visible; inference logs alone are not a total sensor-window denominator", "USB wait, RGB sensor delivery, overlay draw/present and display refresh are not fully partitioned here"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--sustained", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = analyze(args.log, args.sustained)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "records": report["recordsParsed"],
                      "publications": report["actualPublications"], "checks": report["checks"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
