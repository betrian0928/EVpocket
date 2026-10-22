#!/usr/bin/env python3
"""Exploratory, paired bootstrap for complete fixture hybrid measurements.

Each round and each order stratum is independent. Resample complete pair
differences, never individual arm timings. These percentile intervals assume
exchangeable pairs within the selected stratum; they do not cover serial
dependence, other event windows, live capacity distributions or other devices.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics

from summarize_dagr_npu_followup import (
    DEFAULT_ROOT, FULL_HYBRID_COMPONENTS, GEOMETRY_CHILDREN,
    detection_report, load_json, quantile, read_case, require, stats, vulkan_ledger_sample,
)

DEFAULT_ROUNDS = ("full-hybrid-v1", "full-hybrid-reverse-v1", "full-hybrid-warm20-v1", "full-hybrid-warm20-reverse-v1")


def bootstrap(deltas, repetitions=20000, seed=20260908):
    require(len(deltas) > 1, "Bootstrap requires at least two pairs")
    rng = random.Random(seed)
    means, medians = [], []
    for _ in range(repetitions):
        draw = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        means.append(statistics.fmean(draw))
        medians.append(statistics.median(draw))
    def interval(values):
        low, high = quantile(values, .025) / 1e6, quantile(values, .975) / 1e6
        return {"low_ms": low, "high_ms": high, "includes_zero": low <= 0 <= high}
    return {"mean_delta_95ci": interval(means), "median_delta_95ci": interval(medians),
            "repetitions": repetitions, "seed": seed, "sampling_unit": "complete paired hybrid-minus-Vulkan difference",
            "method": "IID paired percentile bootstrap; linear 2.5%/97.5% quantiles; exploratory single-fixture interval"}


def group_stats(rows, repetitions, seed):
    vk = [row["vulkan"]["vulkanWallNs"] for row in rows]
    hybrid = [row["hybrid"]["hybridWallNs"] for row in rows]
    require(all(v > 0 for v in vk + hybrid), "Nonpositive paired wall")
    deltas = [h-v for v, h in zip(vk, hybrid)]
    saved = [(v-h)*100/v for v, h in zip(vk, hybrid)]
    ratio = [v/h for v, h in zip(vk, hybrid)]
    return {"pair_count": len(rows), "indices": [r["index"] for r in rows],
            "vulkan_wall": stats(vk), "hybrid_wall": stats(hybrid), "paired_delta": stats(deltas),
            "paired_time_saved_percent": stats(saved, "%"), "paired_speedup_factor": stats(ratio, "x"),
            "hybrid_faster_pairs": sum(delta < 0 for delta in deltas),
            "hybrid_slower_pairs": sum(delta > 0 for delta in deltas),
            "thermal_by_arm": {arm: [min(row[arm][key] for row in rows for key in ("thermalBefore", "thermalAfter")),
                                      max(row[arm][key] for row in rows for key in ("thermalBefore", "thermalAfter"))]
                               for arm in ("vulkan", "hybrid")},
            "bootstrap": bootstrap(deltas, repetitions, seed)}


def cost_decomposition(rows):
    computed = []
    for row in rows:
        h, v = row["hybrid"], row["vulkan"]
        ledger = vulkan_ledger_sample(dict(v, index=row["index"], allOriginalTimings=v["stages"]))
        prefix_h = h["inputValidationNs"] + h["prefixNs"]
        prefix_v = ledger["prefixExclusiveWallNs"]
        tail_h = sum(h[k] for k in ("geometryAndHeapPackNs", "bulkInputUploadNs", "qnnRunNs", "outputExtractNs", "outputValidationNs", "outputReleaseNs"))
        tail_v = ledger["tailExclusiveWallNs"]
        other_h = h["modeSetupNs"] + h["unattributedNs"]
        other_v = v["vulkanWallNs"] - prefix_v - tail_v
        delta = h["hybridWallNs"] - v["vulkanWallNs"]
        require(prefix_h-prefix_v+tail_h-tail_v+other_h-other_v == delta, "Paired wall decomposition does not close")
        out = dict(index=row["index"], hybridCommonPrefixNs=prefix_h, vulkanCommonPrefixNs=prefix_v,
                   hybridTailNs=tail_h, vulkanTailNs=tail_v, hybridOverheadNs=other_h, vulkanOverheadNs=other_v,
                   pairedPrefixDeltaNs=prefix_h-prefix_v, pairedTailDeltaNs=tail_h-tail_v,
                   pairedOverheadDeltaNs=other_h-other_v, pairedDeltaNs=delta,
                   hybridHostPackNs=h["hostPackNs"], hybridQnnRunNs=h["qnnRunNs"],
                   vulkanTailGpuNs=ledger.get("tailGpuNs"))
        for arm, stages in (("hybrid", h["prefixStages"]), ("vulkan", v["stages"])):
            block1 = [s for s in stages if s["stage"] == "block1"]
            require(len(block1) == 1, "Expected one original block1 stage")
            out[arm+"Block1WallNs"] = block1[0]["wallNs"]
            out[arm+"Block1GpuNs"] = block1[0]["gpuNs"]
        computed.append(out)
    keys = [k for k in computed[0] if k.endswith("Ns") and all(r[k] is not None for r in computed)]
    return {"distributions": {k: stats([r[k] for r in computed]) for k in keys}, "per_sample": computed,
            "rule": "Common prefix includes input validations and block1/pool1; hybrid mode setup belongs to remaining overhead. Tail is all post-pool1 costs through owned heads. Residual includes original Vulkan wrapper/mode setup and unattributed pipeline costs. Per-pair deltas close exactly. GPU and hostPack/QNN are diagnostic subcomponents, not extra totals."}


def analyze_case(directory, repetitions, seed):
    identity = load_json(directory.parent / "run-identity.json") or {}
    record = read_case(directory, identity, load_json(directory.parent / "run-note.json") or {})
    require(record["receipt_status"] == "completed_verified_receipt", "Cannot analyze unverified receipt: " + str(record["reasons"]))
    require(record["kind"] == "actual_fixture_full_hybrid", "Expected complete actual hybrid scope")
    device = load_json(directory / "device-result.json")
    rows = device["samples"]
    # Recompute the audit and deltas directly from the original receipt, not
    # from the device medians or generated summary distributions.
    residuals = [sum(row["hybrid"][k] for k in FULL_HYBRID_COMPONENTS)-row["hybrid"]["hybridWallNs"] for row in rows]
    require(all(value == 0 for value in residuals), "Disjoint sample ledger changed")
    usage_names = device.get("followThroughUsageNames") or []
    require("secondFusedLayer2" in usage_names, "Missing original Vulkan layer2 mode-6 usage counter mapping")
    usage_index = usage_names.index("secondFusedLayer2")
    layer2_usage = {arm: [row[arm]["followThroughUsageDelta"][usage_index] for row in rows] for arm in ("vulkan", "hybrid")}
    require(all(n > 0 for n in layer2_usage["vulkan"]) and all(n == 0 for n in layer2_usage["hybrid"]),
            "Control/candidate Vulkan layer2 execution counter mismatch")
    groups = {"all_pairs": group_stats(rows, repetitions, seed)}
    for order in ("Vulkan,hybrid", "hybrid,Vulkan"):
        selected = [r for r in rows if r["order"] == order]
        if selected:
            groups[order] = group_stats(selected, repetitions, seed)
    audits = device["generatedInputAudit"]
    detection_path = directory / "detection.json"
    detection = detection_report(detection_path, [record]) if detection_path.is_file() else None
    return {"round": directory.parent.name, "case_id": directory.name, "first_arm": device["firstArm"],
            "device_result": str(directory / "device-result.json"),
            "device_result_sha256": hashlib.sha256((directory / "device-result.json").read_bytes()).hexdigest(),
            "model_sha256": record["model_sha256"], "manifest_sha256": record["manifest_sha256"],
            "app_sha256": record["app_sha256"], "test_apk_sha256": record["test_apk_sha256"],
            "receipt_status": record["receipt_status"], "scope": device["scope"],
            "warmup_count": device["warmupCount"], "sample_count": device["sampleCount"],
            "thermal": record["thermal"], "groups": groups, "current_output_detection_report": detection,
            "cost_decomposition": cost_decomposition(rows),
            "cost_decomposition_by_order": {order: {k: v for k, v in cost_decomposition([r for r in rows if r["order"] == order]).items() if k != "per_sample"}
                                            for order in ("Vulkan,hybrid", "hybrid,Vulkan") if any(r["order"] == order for r in rows)},
            "execution_configuration": {k: device.get(k) for k in ("qnnOptions", "sessionConfig", "runtimeDependencies", "layer2ShaderMode", "deepPackedEpilogueMode", "block1StaticChannels", "contextCacheHit")},
            "audit": {"disjoint_component_residual_ns_range": [min(residuals), max(residuals)],
                      "geometry_children_are_subcomponents": True,
                      "geometry_parent_unassigned_ns": [r["hybrid"]["geometryAndHeapPackNs"]-sum(r["hybrid"][k] for k in GEOMETRY_CHILDREN) for r in rows],
                      "original_pool_topology_audits": device["poolAudits"],
                      "generated_input_count": len(audits),
                      "integer_input_words_match": all(a["integerWordsMatch"] for a in audits if "integerWordsMatch" in a),
                      "maximum_generated_float_normalized_error": max(a.get("normalizedMaxAbs", 0) for a in audits),
                      "input_reference_sha_and_completeness_checked": True,
                      "strict_qnn_and_package_identity_checked": True,
                      "vulkan_layer2_usage_by_arm": layer2_usage,
                      "all_observed_arms_below_severe": all(row[arm][key] < 3 for row in rows for arm in ("vulkan", "hybrid") for key in ("thermalBefore", "thermalAfter")),
                      "thermal_gate_reported": device["thermalGatePassed"]},
            "source_numerical_checks": record["numeric_checks"]}


def interval_text(interval):
    return f"[{interval['low_ms']:.3f}, {interval['high_ms']:.3f}]" + (" crosses zero" if interval["includes_zero"] else " excludes zero")


def markdown(report):
    lines = ["# Complete fixture hybrid: paired exploratory analysis", "", report["scope"], "", report["method"], "",
             "Delta = hybrid − Vulkan, so negative means less time. Savings use (Vulkan−hybrid)/Vulkan inside each pair. P90 is a linear quantile. Different rounds are never pooled.", ""]
    for entry in report["rounds"]:
        lines += ["## " + entry["round"], "", "First arm: " + entry["first_arm"] + "; warmups: " + str(entry["warmup_count"]) + "; measured pairs: " + str(entry["sample_count"]) + "; receipt: " + entry["receipt_status"] + ".", "",
                  "| Order group | Pairs | Δ median / mean / P90 ms | Saved time median / mean % | Mean Δ 95% CI ms | Median Δ 95% CI ms | Faster pairs |",
                  "|---|---|---|---|---|---|---|"]
        for name, group in entry["groups"].items():
            delta, saved, boot = group["paired_delta"], group["paired_time_saved_percent"], group["bootstrap"]
            values = [name, str(group["pair_count"]), " / ".join(f"{delta[k]:.3f}" for k in ("median", "mean", "p90")),
                      " / ".join(f"{saved[k]:.2f}" for k in ("median", "mean")),
                      interval_text(boot["mean_delta_95ci"]), interval_text(boot["median_delta_95ci"]),
                      str(group["hybrid_faster_pairs"]) + "/" + str(group["pair_count"])]
            lines.append("| " + " | ".join(values) + " |")
        lines += ["", "Per-arm thermal ranges: " + json.dumps(entry["groups"]["all_pairs"]["thermal_by_arm"]) + ".",
                  "All sample disjoint-ledger residuals are zero; generated inputs and original four-pool audits passed the recorded bounds.",
                  "Current output detector gate: " + (entry["current_output_detection_report"]["status"] if entry["current_output_detection_report"] else "not yet recorded") + ".",
                  "Receipt: [device-result.json](<" + Path(entry["device_result"]).as_posix() + ">).", ""]
        lines += ["Diagnostic decomposition (mean / median ms). Mean contributions may be summed because each pair closes exactly; marginal medians must not be summed.", "",
                  "| Component | Mean / median ms |", "|---|---|"]
        distributions = entry["cost_decomposition"]["distributions"]
        for key in ("hybridCommonPrefixNs", "vulkanCommonPrefixNs", "hybridTailNs", "vulkanTailNs", "hybridHostPackNs", "hybridQnnRunNs",
                    "pairedPrefixDeltaNs", "pairedTailDeltaNs", "pairedOverheadDeltaNs", "hybridBlock1GpuNs", "vulkanBlock1GpuNs", "vulkanTailGpuNs"):
            if key in distributions:
                d = distributions[key]
                lines.append(f"| {key} | {d['mean']:.3f} / {d['median']:.3f} |")
        lines += ["", entry["cost_decomposition"]["rule"], ""]
        lines += ["Order-dependent mean contributions, ms; each row's components sum to its paired mean delta.", "",
                  "| Order | Prefix Δ | Tail Δ | Remaining overhead Δ | Total Δ |", "|---|---|---|---|---|"]
        for order, decomposition in entry["cost_decomposition_by_order"].items():
            distributions = decomposition["distributions"]
            lines.append("| " + order + " | " + " | ".join(f"{distributions[k]['mean']:.3f}" for k in
                         ("pairedPrefixDeltaNs", "pairedTailDeltaNs", "pairedOverheadDeltaNs", "pairedDeltaNs")) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--rounds", nargs="+", default=list(DEFAULT_ROUNDS))
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--bootstrap", type=int, default=20000)
    args = parser.parse_args()
    require(args.bootstrap > 0, "Bootstrap count must be positive")
    entries = []
    for name in args.rounds:
        for path in sorted((args.source_root / name).glob("*/device-result.json")):
            entries.append(analyze_case(path.parent, args.bootstrap, args.seed))
    report = {"schema_version": 1, "scope": "Exploratory paired complete-event-branch comparison on one frozen fixture and one device, with original graph semantics. No live capacity, dataset-wide accuracy or multi-device claim.",
              "method": f"{args.bootstrap} paired percentile-bootstrap resamples per group, Python random.Random seed={args.seed} reset for each group; 95% linear percentile interval. Pair independence is assumed for this exploratory interval; serial dependence and clock/thermal drift are not covered.",
              "rounds_pooled": False, "seed": args.seed, "bootstrap_repetitions": args.bootstrap,
              "identity_consistency": {k: len({json.dumps(e[k], sort_keys=True) for e in entries}) == 1 for k in
                                       ("app_sha256", "test_apk_sha256", "model_sha256", "manifest_sha256", "execution_configuration")},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rounds": entries}
    destination = args.source_root / "full-hybrid-paired-analysis.json"
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    destination.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(destination), "rounds": [{"round": e["round"], "groups": {
        key: {"delta": {k: group["paired_delta"][k] for k in ("median", "mean", "p90")},
              "saved_percent_median": group["paired_time_saved_percent"]["median"], "bootstrap": group["bootstrap"]}
        for key, group in e["groups"].items()}} for e in entries]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
