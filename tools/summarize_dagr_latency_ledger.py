"""Build an additive, source-backed DAGr latency ledger from fixed-window experiments.

All arithmetic closure checks use each sample's integer nanoseconds first. Means may
then be added; medians/percentiles may not. This tool does not estimate missing CPU work.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


PROFILE_NAMES = [
    "available", "jniWallNs", "jniChecksNs", "jniOutputAcquireNs", "jniOutputReleaseNs",
    "engineWallNs", "prepareWallNs", "prepareThreadCpuNs", "prepareThreadCpuAvailable",
    "eventCopyNs", "featureCopyNs", "positionsBatchCopyNs", "externalEdgesCopyNs",
    "eventValidationNs", "featureValidationNs", "positionsBatchValidationNs", "externalEdgesValidationNs",
    "tapPrepareNs", "classifyArithmeticNs", "flushNs", "fallbackCpuSampleNs", "prepareResidualNs",
    "dispatchWallNs", "readbackWallNs", "engineResidualNs", "jniResidualNs",
]
STAGE_FIELDS = ("wallNs", "engineWallNs", "prepareNs", "dispatchWallNs", "gpuNs", "readbackNs")
LEDGER_FIELDS = (
    "gpuCommandNs", "nativePrepareNs", "dispatchBeyondGpuNs", "nativeReadbackNs",
    "nativeResidualNs", "phaseOutsideNativeEngineNs", "outsideNamedPhasesNs",
)
CHILD_STAGE = re.compile(r"^(image_sample\d+)_(alloc|sample)$")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def percentile(values: list[float | int], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def metric(values: list[float | int], divisor: float = 1e6) -> dict[str, Any] | None:
    if not values:
        return None
    return {
        "samples": len(values), "mean": statistics.fmean(values) / divisor,
        "p50": statistics.median(values) / divisor,
        "p90Linear": percentile(values, .9) / divisor,
        "min": min(values) / divisor, "max": max(values) / divisor,
    }


def ns(record: dict, field: str, context: str, default: int | None = None) -> int:
    value = record.get(field, default)
    require(isinstance(value, int) and not isinstance(value, bool), f"{context}: missing/noninteger {field}")
    require(value >= 0, f"{context}: negative {field}={value}")
    return value


def cpu_value(record: dict, context: str) -> int | None:
    value = record.get("threadCpuNs")
    if value is None:
        return None
    require(isinstance(value, int) and value >= 0, f"{context}: invalid threadCpuNs")
    return value


def pool_profile(raw: Any, stage: dict, context: str) -> dict | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        require(len(raw) == len(PROFILE_NAMES), f"{context}: unexpected pool profile ABI")
        values = dict(zip(PROFILE_NAMES, raw))
    else:
        require(isinstance(raw, dict), f"{context}: invalid pool profile")
        values = {name: raw.get(name) for name in PROFILE_NAMES}
    for name in PROFILE_NAMES:
        values[name] = ns(values, name, context)
    require(values["available"] in (0, 1), f"{context}: invalid profile availability")
    require(values["prepareThreadCpuAvailable"] in (0, 1), f"{context}: invalid CPU availability")
    if values["available"] == 0:
        return values
    require(values["prepareWallNs"] == sum(values[n] for n in PROFILE_NAMES[9:21]) + values["prepareResidualNs"],
            f"{context}: pool prepare does not close")
    require(values["engineWallNs"] == values["prepareWallNs"] + values["dispatchWallNs"] + values["readbackWallNs"] + values["engineResidualNs"],
            f"{context}: pool engine does not close")
    require(values["jniWallNs"] == values["jniChecksNs"] + values["jniOutputAcquireNs"] + values["jniOutputReleaseNs"] + values["engineWallNs"] + values["jniResidualNs"],
            f"{context}: pool JNI does not close")
    require(values["jniWallNs"] <= stage["wallNs"], f"{context}: pool JNI is outside its phase")
    for profile_field, stage_field in [("engineWallNs", "engineWallNs"), ("prepareWallNs", "prepareNs"),
                                        ("dispatchWallNs", "dispatchWallNs"), ("readbackWallNs", "readbackNs")]:
        require(values[profile_field] == stage[stage_field], f"{context}: profile/coarse {profile_field} mismatch")
    if values["prepareThreadCpuAvailable"] == 0:
        require(values["prepareThreadCpuNs"] == 0, f"{context}: unavailable CPU has a numeric reading")
    return values


def normalize_sample(sample: dict, index: str) -> dict:
    event = sample.get("event", sample)
    stages_raw = event.get("stages")
    require(isinstance(stages_raw, list) and stages_raw, f"{index}: stages absent")
    event_wall = ns(event, "eventWallNs", index, event.get("pipelineWallNs", event.get("wallNs")))
    gpu = ns(event, "gpuNs", index)
    names = {s["stage"] for s in stages_raw}
    stages: dict[str, dict] = {}
    children = []
    profiles = []
    occurrence_counts: Counter[str] = Counter()
    for raw in stages_raw:
        name = raw["stage"]
        context = f"{index}/{name}"
        if "occurrence" in raw:
            require(raw["occurrence"] == occurrence_counts[name], f"{context}: inconsistent occurrence index")
        occurrence_counts[name] += 1
        match = CHILD_STAGE.match(name)
        if match:
            require(match[1] in names, f"{context}: nested stage lacks its parent")
            require(ns(raw, "gpuNs", context, 0) == 0, f"{context}: excluded child unexpectedly owns GPU time")
            children.append(name)
            continue
        values = {field: ns(raw, field, context, 0 if field != "wallNs" else None) for field in STAGE_FIELDS}
        require(values["engineWallNs"] <= values["wallNs"], f"{context}: engine exceeds phase wall")
        require(values["gpuNs"] <= values["dispatchWallNs"], f"{context}: GPU exceeds dispatch wall")
        require(values["prepareNs"] + values["dispatchWallNs"] + values["readbackNs"] <= values["engineWallNs"],
                f"{context}: native child intervals overlap")
        profile = pool_profile(raw.get("poolProfile"), values, context)
        if profile is not None:
            profiles.append({"stage": name, "fields": profile})
        cpu = cpu_value(raw, context)
        if name not in stages:
            stages[name] = {**values, "occurrences": 1, "threadCpuNs": cpu}
        else:
            combined = stages[name]
            for field in STAGE_FIELDS:
                combined[field] += values[field]
            combined["occurrences"] += 1
            combined["threadCpuNs"] = None if cpu is None or combined["threadCpuNs"] is None else combined["threadCpuNs"] + cpu
    totals = {field: sum(s[field] for s in stages.values()) for field in STAGE_FIELDS}
    require(totals["gpuNs"] == gpu, f"{index}: per-stage GPU sum differs from event total")
    require(totals["wallNs"] <= event_wall, f"{index}: named phase walls overlap/exceed event wall")
    ledger = {
        "gpuCommandNs": gpu,
        "nativePrepareNs": totals["prepareNs"],
        "dispatchBeyondGpuNs": totals["dispatchWallNs"] - gpu,
        "nativeReadbackNs": totals["readbackNs"],
        "nativeResidualNs": totals["engineWallNs"] - totals["prepareNs"] - totals["dispatchWallNs"] - totals["readbackNs"],
        "phaseOutsideNativeEngineNs": totals["wallNs"] - totals["engineWallNs"],
        "outsideNamedPhasesNs": event_wall - totals["wallNs"],
    }
    require(all(value >= 0 for value in ledger.values()), f"{index}: negative ledger residual")
    require(sum(ledger.values()) == event_wall, f"{index}: event wall does not close")
    caller_wall = None
    caller_cpu = None
    caller_residual = None
    named_stage_cpu = None
    caller_outside_stage_cpu = None
    if "callerWallNs" in sample:
        caller_wall = ns(sample, "callerWallNs", index)
        caller_cpu = ns(sample, "callerThreadCpuNs", index)
        caller_residual = caller_wall - event_wall
        require(caller_residual >= 0, f"{index}: pipeline wall exceeds caller wall")
        require(sum(ledger.values()) + caller_residual == caller_wall, f"{index}: caller wall does not close")
        if all(stage["threadCpuNs"] is not None for stage in stages.values()):
            named_stage_cpu = sum(stage["threadCpuNs"] for stage in stages.values())
            caller_outside_stage_cpu = caller_cpu - named_stage_cpu
            require(caller_outside_stage_cpu >= 0, f"{index}: named stage CPU exceeds caller CPU")
    return {
        "identity": index, "raw": sample, "eventWallNs": event_wall, "gpuNs": gpu,
        "threadCpuNs": cpu_value(event, index), "stages": stages,
        "excludedChildren": children, "poolProfiles": profiles, "ledger": ledger,
        "callerWallNs": caller_wall, "callerThreadCpuNs": caller_cpu,
        "callerOutsidePipelineNs": caller_residual,
        "namedStageThreadCpuNs": named_stage_cpu,
        "callerOutsideNamedStageThreadCpuNs": caller_outside_stage_cpu,
    }


def summarize_samples(samples: list[dict]) -> dict:
    require(bool(samples), "Empty group")
    stage_names = sorted({name for s in samples for name in s["stages"]})
    stages = []
    for name in stage_names:
        values = [s["stages"][name] for s in samples if name in s["stages"]]
        stages.append({
            "stage": name, "presentSamples": len(values),
            "occurrencesPerSample": dict(Counter(v["occurrences"] for v in values)),
            "wallMs": metric([v["wallNs"] for v in values]),
            "engineWallMs": metric([v["engineWallNs"] for v in values]),
            "prepareMs": metric([v["prepareNs"] for v in values]),
            "dispatchWallMs": metric([v["dispatchWallNs"] for v in values]),
            "gpuCommandMs": metric([v["gpuNs"] for v in values]),
            "nativeReadbackMs": metric([v["readbackNs"] for v in values]),
            "threadCpuMs": metric([v["threadCpuNs"] for v in values if v["threadCpuNs"] is not None]),
            "cpuUnavailableSamples": sum(v["threadCpuNs"] is None for v in values),
        })
    profiles = [p for s in samples for p in s["poolProfiles"]]
    profile_summary = None
    if profiles:
        successful = [p["fields"] for p in profiles if p["fields"]["available"] == 1]
        profile_summary = {
            "snapshots": len(profiles), "availableSnapshots": len(successful),
            "fields": {},
        }
        for name in PROFILE_NAMES:
            if name in ("available", "prepareThreadCpuAvailable"):
                profile_summary["fields"][name] = dict(Counter(p["fields"][name] for p in profiles))
            else:
                values = [p[name] for p in successful if name != "prepareThreadCpuNs" or p["prepareThreadCpuAvailable"] == 1]
                profile_summary["fields"][name.removesuffix("Ns") + "Ms"] = metric(values)
    result = {
        "samples": len(samples),
        "eventWallMs": metric([s["eventWallNs"] for s in samples]),
        "gpuCommandMs": metric([s["gpuNs"] for s in samples]),
        "eventThreadCpuMs": metric([s["threadCpuNs"] for s in samples if s["threadCpuNs"] is not None]),
        "meanAdditiveEventLedgerMs": {name.removesuffix("Ns") + "Ms": statistics.fmean(s["ledger"][name] for s in samples) / 1e6 for name in LEDGER_FIELDS},
        "meanEventWallMs": statistics.fmean(s["eventWallNs"] for s in samples) / 1e6,
        "checks": {"perSampleGpuSumExact": True, "perSampleEventWallClosureExact": True,
                   "poolProfilePartitionsExactWhenAvailable": True,
                   "excludedNestedImageStages": sorted({name for s in samples for name in s["excludedChildren"]})},
        "stages": sorted(stages, key=lambda s: -s["wallMs"]["mean"]),
        "poolProfile26": profile_summary,
        "thermalLevels": sorted({s["raw"][key] for s in samples for key in ("thermal", "thermalBefore", "thermalAfter") if key in s["raw"]}),
    }
    whole = [s for s in samples if s["callerWallNs"] is not None]
    if whole:
        require(len(whole) == len(samples), "Mixed availability of caller timing within a group")
        result.update({
            "callerWallMs": metric([s["callerWallNs"] for s in whole]),
            "callerThreadCpuMs": metric([s["callerThreadCpuNs"] for s in whole]),
            "callerOutsidePipelineMs": metric([s["callerOutsidePipelineNs"] for s in whole]),
            "meanAdditiveCallerLedgerMs": {
                **result["meanAdditiveEventLedgerMs"],
                "callerOutsidePipelineMs": statistics.fmean(s["callerOutsidePipelineNs"] for s in whole) / 1e6,
            },
            "meanCallerWallMs": statistics.fmean(s["callerWallNs"] for s in whole) / 1e6,
        })
        result["checks"]["perSampleCallerWallClosureExact"] = True
    cpu_ledger = [s for s in samples if s["namedStageThreadCpuNs"] is not None]
    if cpu_ledger:
        require(len(cpu_ledger) == len(samples), "Mixed availability of complete named-stage CPU within a group")
        result["meanAdditiveCallerCpuLedgerMs"] = {
            "namedStagesThreadCpuMs": statistics.fmean(s["namedStageThreadCpuNs"] for s in cpu_ledger) / 1e6,
            "outsideNamedStagesThreadCpuMs": statistics.fmean(s["callerOutsideNamedStageThreadCpuNs"] for s in cpu_ledger) / 1e6,
        }
        result["checks"]["perSampleCallerCpuClosureExact"] = True
    return result


def delta_summary(pairs: list[tuple[dict, dict]]) -> dict:
    output = {"pairs": len(pairs), "differenceDirection": "second minus first", "metrics": {}}
    for field in ("callerWallNs", "callerThreadCpuNs", "eventWallNs", "gpuNs", "threadCpuNs"):
        values = [b[field] - a[field] for a, b in pairs if a[field] is not None and b[field] is not None]
        if not values:
            output["metrics"][field.removesuffix("Ns") + "Ms"] = None
            continue
        rng = random.Random(907)
        medians = [statistics.median(rng.choices(values, k=len(values))) for _ in range(10000)]
        output["metrics"][field.removesuffix("Ns") + "Ms"] = {
            **metric(values), "pairedMedianBootstrap95Ms": [percentile(medians, .025) / 1e6, percentile(medians, .975) / 1e6],
        }
    return output


def summarize_document(document: dict) -> dict:
    if "poolProfileNames" in document and "pairedSamples" in document:
        require(document["poolProfileNames"] == PROFILE_NAMES, "Detailed pool profile field ABI mismatch")
        require(document.get("completed") is True, "Detailed profile experiment is incomplete")
        groups: dict[str, list[dict]] = {"profile_off": [], "profile_on": [], "AA_first_off": [], "AA_second_off": []}
        ab, aa = [], []
        identities = set()
        orders = Counter()
        for pair in document["pairedSamples"]:
            control = pair.get("controlAA")
            require(isinstance(control, bool), "Pair lacks explicit controlAA boolean")
            identity = (control, pair.get("pair"))
            require(identity not in identities, f"Duplicate pair identity {identity}")
            identities.add(identity)
            require(len(pair["samples"]) == 2, f"{identity}: expected two samples")
            samples = [normalize_sample(s, f"{'AA' if control else 'AB'}/pair_{pair['pair']}/sample_{i}")
                       for i, s in enumerate(pair["samples"])]
            enabled = [s.get("enabled") for s in pair["samples"]]
            if control:
                require(enabled == [False, False] and pair.get("order") == "AA", "Invalid A/A profile control")
                groups["AA_first_off"].append(samples[0]); groups["AA_second_off"].append(samples[1])
                aa.append((samples[0], samples[1]))
            else:
                require(enabled in ([False, True], [True, False]), "AB pair does not contain one off and one on")
                order = "AB" if enabled == [False, True] else "BA"
                require(pair.get("order") == order, "AB order label disagrees with sample flags")
                orders[order] += 1
                off, on = samples[enabled.index(False)], samples[enabled.index(True)]
                groups["profile_off"].append(off); groups["profile_on"].append(on)
                ab.append((off, on))
        require(len(ab) == document["expectedAbPairs"], "Completed AB pair count differs from declared count")
        require(len(aa) == document["expectedAaPairs"], "Completed AA pair count differs from declared count")
        require({identity[1] for identity in identities if not identity[0]} == set(range(document["expectedAbPairs"])), "AB pair indices are incomplete")
        require({identity[1] for identity in identities if identity[0]} == set(range(document["expectedAaPairs"])), "AA pair indices are incomplete")
        for label in ("profile_off", "AA_first_off", "AA_second_off"):
            for sample in groups[label]:
                require(all(s["threadCpuNs"] is None for s in sample["stages"].values()), f"{label}: off sample contains detailed stage CPU")
                require(not sample["poolProfiles"], f"{label}: off sample contains detailed pool profile")
        for sample in groups["profile_on"]:
            require(all(s["threadCpuNs"] is not None for s in sample["stages"].values()), "Profile-on stage CPU is missing")
            require(len(sample["poolProfiles"]) == 1 and sample["poolProfiles"][0]["stage"] == "pool1_image"
                    and sample["poolProfiles"][0]["fields"]["available"] == 1, "Profile-on lacks exactly one successful pool1 snapshot")
        overhead = delta_summary(ab)
        overhead["differenceDirection"] = "profile on minus profile off (within each AB/BA pair)"
        for field in ("callerWallNs", "callerThreadCpuNs", "eventWallNs", "gpuNs"):
            base = statistics.median(a[field] for a, _ in ab)
            on = statistics.median(b[field] for _, b in ab)
            overhead["metrics"][field.removesuffix("Ns") + "Ms"]["ratioOfMediansPercentChange"] = (on / base - 1) * 100 if base else None
        return {
            "format": "detailed_latency_ledger", "selection": "Completed fixed-window experiment; profiling and AA groups separated",
            "session": document.get("session"), "nodes": document.get("nodes"),
            "windowStartUs": document.get("windowStartUs"), "abOrderCounts": dict(orders),
            "groups": {label: summarize_samples(samples) for label, samples in groups.items()},
            "profilingOverhead": overhead, "aaVariation": delta_summary(aa),
            "bootstrapSeed": 907, "bootstrapResamples": 10000,
            "callerTimingScope": "Synchronous pipeline call, including native mode switches and return overhead; excludes comparison/JSON/file writes",
        }
    # Legacy fixed-window experiment: select exactly the shipping 128-lane candidate's
    # B arm, without mixing its baseline, other candidates, warmups or A/A controls.
    if "pairedSamples" in document and any(p.get("candidate") == "deep_epilogue128" for p in document["pairedSamples"]):
        selected = [p for p in document["pairedSamples"] if p.get("candidate") == "deep_epilogue128" and p.get("controlAA") is False]
        rows = []
        for pair in selected:
            b = [s for s in pair["samples"] if s.get("enabled") is True]
            require(len(b) == 1, "Legacy AB pair must have exactly one B sample")
            rows.append(normalize_sample(b[0], f"legacy_B/pair_{pair['pair']}"))
        return {"format": "legacy_pool_candidates", "selection": "deep_epilogue128 B; controlAA=false",
                "session": document.get("session"), "nodes": document.get("nodes"),
                "groups": {"deep128_B": summarize_samples(rows)}}
    raise ValueError("Unsupported input schema; expected legacy pairedSamples or detailed latency ledger")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.input.resolve()
    payload = source.read_bytes()
    document = json.loads(payload.decode("utf-8-sig"))
    result = summarize_document(document)
    result = {
        "summarySchemaVersion": 1, "input": str(source), "inputSha256": hashlib.sha256(payload).hexdigest(),
        "units": "ms except counts, flags and source metadata",
        "notes": [
            "Means form additive ledgers; do not sum P50/P90 values.",
            "Dispatch wall includes GPU command execution and waiting; GPU is not added to dispatch again.",
            "Native readback may include validation scans, not just bytes copied.",
            "Wall residuals are not thread CPU time; missing/unavailable CPU measurements are null.",
            "Nested image-sample allocation/sample children are excluded from totals; repeated same-name phases are combined within each sample.",
            "A/A controls and profiling off/on samples are never pooled into one latency distribution.",
            "Fixed recorded inference does not establish live sensor-to-display latency, thermal sustainability, accuracy or dropped-window coverage.",
        ],
        **result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "format": result["format"],
                      "groups": {k: v["samples"] for k, v in result["groups"].items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
