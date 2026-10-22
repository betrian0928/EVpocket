#!/usr/bin/env python3
"""Summarize each Gate 0 device run independently, without imputing missing data.

Timing requires completed host/device receipts, strict HTP/fp16 evidence and
complete raw unprofiled samples after >=5 warmups. Medians/P90 use linear
interpolation, h=(n-1)*q. Device-reported nearest-rank P90 stays visible alongside
the recomputation. Separate QNN profiling runs are diagnostic, never substituted
for the unprofiled host round-trip samples. No speedups or cross-round averages.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "docs/experiments/assets/2026-09-08-npu-event-gate0"


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, dict) else {"_read_error": "JSON object required"}
    except (ValueError, OSError) as error:
        return {"_read_error": str(error)}


def quantile(values: list[float], q: float) -> float:
    if not values or not 0 <= q <= 1:
        raise ValueError("Need nonempty values and q in [0,1]")
    ordered = sorted(values)
    h = (len(ordered) - 1) * q
    lo, hi = math.floor(h), math.ceil(h)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (h - lo)


def numeric(value, *, positive=False) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and (value > 0 if positive else value >= 0)


def distribution_ns(values: list[float]) -> dict:
    return {"count": len(values), "median_ms": quantile(values, 0.5) / 1e6,
            "p90_ms": quantile(values, 0.9) / 1e6, "min_ms": min(values) / 1e6,
            "max_ms": max(values) / 1e6, "raw_ns": values}


def nested_values(value, key: str) -> list:
    found = []
    if isinstance(value, dict):
        for child_key, child in value.items():
            if child_key == key:
                found.append(child)
            found.extend(nested_values(child, key))
    elif isinstance(value, list):
        for child in value:
            found.extend(nested_values(child, key))
    return found


def numeric_range(values: list) -> list | None:
    values = [v for v in values if numeric(v)]
    return [min(values), max(values)] if values else None


def thermal_snapshot(path: Path) -> dict:
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    result = {"source": str(path)}
    status = re.search(r"Thermal Status:\s*(\d+)", text)
    if status:
        result["status"] = int(status.group(1))
    # Cached temperatures can be stale. Only parse the explicit current HAL
    # section and leave unavailable sensors unavailable.
    section = text.partition("Current temperatures from HAL:")[2]
    section = section.partition("Current cooling devices")[0]
    result["hal_celsius"] = {}
    for value, name in re.findall(r"Temperature\{mValue=([-+\d.]+),[^}]*mName=([^,}]+)", section):
        number = float(value)
        if math.isfinite(number):
            result["hal_celsius"][name] = number
    return result


def resources(result: dict, directory: Path) -> dict:
    sample_rows = result.get("samples", [])
    warmup_rows = result.get("warmups", [])
    benchmark_scope = {"memoryBefore": result.get("memoryBefore"),
                       "memoryAfterInputs": result.get("memoryAfterInputs"),
                       "memoryAfterSession": result.get("memoryAfterSession"),
                       "memoryAfterBenchmark": result.get("memoryAfterBenchmark"),
                       "warmups": warmup_rows, "samples": sample_rows}
    before, after = thermal_snapshot(directory / "thermal-before.txt"), thermal_snapshot(directory / "thermal-after.txt")
    sensors = {}
    for snapshot in (before, after):
        for name, value in snapshot.get("hal_celsius", {}).items():
            sensors.setdefault(name, []).append(value)
    hwm_bench = numeric_range(nested_values(benchmark_scope, "VmHWMBytes"))
    hwm_all = numeric_range(nested_values(result, "VmHWMBytes"))
    return {
        "thermal": {"sample_status_range": numeric_range(nested_values(sample_rows, "thermalBefore") + nested_values(sample_rows, "thermalAfter")),
                    "all_result_status_range": numeric_range(nested_values(result, "thermalBefore") + nested_values(result, "thermalAfter")),
                    "hal_boundary_celsius_ranges": {name: [min(values), max(values)] for name, values in sensors.items()},
                    "before": before, "after": after,
                    "scope": "Android thermal status is an enum; HAL temperatures are before/after snapshots, not continuous extrema."},
        "memory": {"benchmark_observed_vmhwm_max_bytes": hwm_bench[1] if hwm_bench else None,
                   "whole_result_observed_vmhwm_max_bytes": hwm_all[1] if hwm_all else None,
                   "scope": "App process lifetime RSS high-water, not DSP/HTP memory. Benchmark observations include input allocation, session compilation and warmup; whole-result observations also include the separate profiling session."},
    }


def qnn_profile(result: dict, directory: Path) -> dict:
    profile = result.get("profile", {})
    evidence = {key: profile.get(key) for key in ("requested", "status", "includedInBenchmarkTimings", "qnnProfilingLevel")}
    evidence["providers_observed"] = profile.get("ort", {}).get("providersObserved")
    evidence["cpu_provider_observed"] = profile.get("ort", {}).get("cpuProviderObserved")
    evidence["scope"] = "Separate profiled execution; diagnostic counters, not the unprofiled latency distribution. Cycles are not converted to time."
    remote = profile.get("qnnProfilePath")
    ort_remote = profile.get("ortProfilePath")

    def artifact_path(short_name: str, original):
        short_path = directory / short_name
        if short_path.is_file():
            return short_path
        if original:
            return directory / str(original).replace("\\", "/").rsplit("/", 1)[-1]
        return None

    # The collector uses short names to stay under Windows' legacy path limit.
    # Retain original remote paths as provenance, but resolve the local aliases
    # first; never select another run's arbitrary matching CSV.
    ort_path = artifact_path("ort-profile.json", ort_remote)
    evidence["ort_source"] = str(ort_path) if ort_path and ort_path.is_file() else None
    evidence["original_remote_qnn_path"] = remote
    evidence["original_remote_ort_path"] = ort_remote
    path = artifact_path("qnn-profile.csv", remote)
    if path is None:
        evidence["artifact_status"] = "not_requested_or_no_path"
        return evidence
    evidence["source"] = str(path)
    if not path.is_file():
        evidence["artifact_status"] = "missing_local_artifact"
        return evidence
    metrics, node_events = {}, []
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                name, unit = row.get("Event Identifier"), row.get("Unit of Measurement")
                if not name or not unit:
                    continue
                try:
                    value = float(row["Time"])
                except (ValueError, TypeError, KeyError):
                    continue
                if not numeric(value):
                    continue
                item = {"event": name, "value": value, "unit": unit,
                        "level": row.get("Event Level"), "message": row.get("Message")}
                if row.get("Message") == "NODE":
                    node_events.append(item)
                else:
                    key = name + " [" + unit + "]"
                    metrics.setdefault(key, {"event": name, "unit": unit, "values": []})["values"].append(value)
    except OSError as error:
        evidence.update(artifact_status="read_error", error=str(error))
        return evidence
    for entry in metrics.values():
        entry.update(count=len(entry["values"]), median=quantile(entry["values"], .5))
    evidence.update(artifact_status="parsed", metrics=metrics, node_events=node_events)
    return evidence


def read_case(round_dir: Path, case_id: str, identity: dict, run_note: dict | None = None) -> dict:
    directory = round_dir / case_id
    device = load_json(directory / "device-result.json")
    host = load_json(directory / "status.json") or {}
    local_manifest = load_json(directory / "manifest.json") or {}
    result = device or {}
    manifest = result.get("manifest") or local_manifest
    record = {"round": round_dir.name, "case_id": case_id, "source": str(directory),
              "shape": manifest.get("shape"), "variant": manifest.get("variant"), "layer": manifest.get("layer"),
              "float_io_dtype": manifest.get("float_io_dtype"), "input_bytes": manifest.get("input_bytes"),
              "output_bytes": manifest.get("output_bytes"), "strict_evidence": {}, "timing": None,
              "status": "missing", "reasons": [], "device_status": result.get("status"), "phase": result.get("phase")}
    if not record["shape"]:
        match = re.fullmatch(r"(.+)_n(\d+)_c(\d+)x(\d+)_f(\d+)_i(\d+)", case_id)
        if match:
            variant, n, cin, cout, floating, _ = match.groups()
            record.update(shape={"n": int(n), "cin": int(cin), "cout": int(cout), "k": 16}, variant=variant,
                          float_io_dtype="float" + floating, shape_source="case identifier only; no manifest receipt yet")
    record.update(resources(result, directory))
    record["profile"] = qnn_profile(result, directory)
    record["profile"]["eligible_for_interpretation"] = False
    run_note = run_note or {}
    if run_note.get("interruptedCase") == case_id:
        record.update(status="interrupted", reasons=["Host queue interrupted this case: " + str(run_note.get("reason", "No device failure implied."))])
        return record
    if case_id in run_note.get("queuedCasesNotMeasured", []):
        record.update(status="not_attempted", reasons=["Host queue stopped before this case was measured; no device failure implied."])
        return record
    log_path = directory / "instrumentation.log"
    log = log_path.read_text(encoding="utf-8-sig", errors="replace") if log_path.is_file() else ""
    if "ClassNotFoundException" in log and "Failed loading specified test class" in log:
        record.update(status="invalid_harness", reasons=["Test class unavailable during initial installation race; no NPU operator execution evidence."], error_source=str(log_path))
        return record
    if not device:
        record["reasons"] = [host.get("missingDeviceResult") or "No device-result.json; pending or missing execution receipt."]
        return record
    for label, value in (("device", result), ("host", host), ("manifest", manifest)):
        if "_read_error" in value:
            record.update(status="invalid_or_partial_json", reasons=[label + ": " + value["_read_error"]])
            return record
    if numeric(host.get("timeoutSeconds"), positive=True) and result.get("status") == "running" and result.get("phase") == "session_create":
        record.update(status="compile_timeout", timeout_seconds=host["timeoutSeconds"],
                      reasons=[f"Session creation exceeded the {host['timeoutSeconds']} s host timeout; no run latency or operator-support verdict."])
        return record
    if result.get("status") != "completed" or result.get("benchmarkCompleted") is not True:
        record.update(status=result.get("status", "incomplete"), reasons=[str(result.get("error") or result.get("failure") or "Benchmark not completed; no latency reported.")])
        return record
    if host.get("completed") is not True or host.get("instrumentationPassed") is not True:
        record.update(status="host_receipt_incomplete", reasons=["Completed passing host instrumentation receipt unavailable."])
        return record
    checks = {
        "strict": result.get("strict") is True, "cpu_fallback_disabled": result.get("cpuFallbackEnabled") is False,
        "strict_session_created": result.get("strictSessionCreated") is True,
        "qnn_actual_provider": result.get("actualProvider") == "QNNExecutionProvider",
        "htp_backend": result.get("requestedBackend") == "HTP" and result.get("qnnOptions", {}).get("backend_path") == "libQnnHtp.so",
        "fp16_execution_requested": str(result.get("qnnOptions", {}).get("enable_htp_fp16_precision")) == "1",
        "benchmark_profiling_off": result.get("qnnOptions", {}).get("profiling_level") == "off",
        "profile_not_in_benchmark": result.get("profile", {}).get("includedInBenchmarkTimings") is not True,
        "no_observed_cpu_provider": result.get("profile", {}).get("ort", {}).get("cpuProviderObserved") is not True,
        "case_id_matches": result.get("case_id") == case_id,
    }
    expected_hash = result.get("manifestSha256")
    if expected_hash:
        path = directory / "manifest.json"
        checks["manifest_sha256_matches"] = path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash
    if identity.get("installedAppUnchanged") is False:
        checks["app_unchanged"] = False
    record["strict_evidence"] = checks
    if not all(checks.values()):
        record.update(status="invalid_execution_evidence", reasons=[name for name, passed in checks.items() if not passed])
        return record
    samples, warmups = result.get("samples", []), result.get("warmups", [])
    if not isinstance(samples, list) or not isinstance(warmups, list):
        record.update(status="invalid_raw_samples", reasons=["samples/warmups must be arrays"])
        return record
    if len(warmups) < 5 or len(warmups) != result.get("warmupCount") or not samples or len(samples) != result.get("sampleCount"):
        record.update(status="incomplete_raw_samples", reasons=["Need >=5 warmups and complete nonempty raw samples matching their declared counts."])
        return record
    if any(not isinstance(row, dict) or not numeric(row.get("runNs"), positive=True) for row in samples + warmups):
        record.update(status="invalid_raw_samples", reasons=["Nonfinite, nonpositive or missing raw runNs."])
        return record
    if [row.get("index") for row in samples] != list(range(len(samples))):
        record.update(status="invalid_raw_samples", reasons=["Measured sample indices are not contiguous from zero."])
        return record
    run_values = [row["runNs"] for row in samples]
    timing = {"quantile_method": "linear interpolation: h=(n-1)*q", "warmup_count": len(warmups),
              "sample_count": len(samples), "run": distribution_ns(run_values),
              "scope": result.get("timingScope"), "device_summary": result.get("timingSummary")}
    ordered = sorted(run_values)
    nr_p90 = ordered[math.ceil(.9 * len(ordered)) - 1]
    timing["nearest_rank_p90_ms"] = nr_p90 / 1e6
    timing["linear_minus_nearest_rank_p90_ms"] = timing["run"]["p90_ms"] - nr_p90 / 1e6
    device_summary = result.get("timingSummary", {})
    device_p90 = device_summary.get("p90RunNs")
    timing["device_p90_matches_nearest_rank"] = device_p90 == nr_p90 if device_p90 is not None else None
    timing["linear_minus_device_median_ns"] = quantile(run_values, .5) - device_summary["medianRunNs"] if numeric(device_summary.get("medianRunNs")) else None
    for key, label in (("outputReleaseNs", "output_release"), ("roundTripAndReleaseNs", "round_trip_and_release")):
        values = [row.get(key) for row in samples]
        if all(numeric(value) for value in values):
            timing[label] = distribution_ns(values)
    record.update(status="completed_strict", timing=timing, started_unix_ms=result.get("startedUnixMs"),
                  session_create_ms=result.get("sessionCreateNs", 0) / 1e6,
                  numerical_acceptance=result.get("numericalAcceptance"))
    record["profile"]["eligible_for_interpretation"] = True
    return record


def summarize(source_root: Path) -> dict:
    rounds = []
    for identity_path in sorted(source_root.glob("*/run-identity.json")):
        identity = load_json(identity_path) or {}
        directory = identity_path.parent
        run_note = load_json(directory / "run-note.json") or {}
        cases = list(dict.fromkeys(identity.get("commandCases", [])))
        for case_id in [run_note.get("interruptedCase")] + run_note.get("queuedCasesNotMeasured", []):
            if case_id and case_id not in cases:
                cases.append(case_id)
        for manifest in sorted(directory.glob("*/manifest.json")):
            if manifest.parent.name not in cases:
                cases.append(manifest.parent.name)
        records = [read_case(directory, case_id, identity, run_note) for case_id in cases]
        rounds.append({"round": directory.name, "identity": identity, "run_note": run_note, "records": records,
                       "status_counts": dict(Counter(record["status"] for record in records))})
    rounds.sort(key=lambda item: (str(item["identity"].get("startedAt", "")), item["round"]))
    return {"schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(), "source_root": str(source_root),
            "quantile_method": "linear interpolation, h=(n-1)*q; warmups excluded, no sample trimming",
            "rounds_pooled": False, "gate1_numerical_acceptance": "Not evaluated by this timing summary.", "rounds": rounds}


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def cell(value):
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def metric(profile: dict, event: str, unit: str):
    return profile.get("metrics", {}).get(event + " [" + unit + "]", {}).get("median")


def render_markdown(report: dict) -> str:
    lines = ["# DAGr NPU Gate 0 device results", "", "Each round and case is independent. Unprofiled run latency includes host↔HTP transfers and host output allocation; input packing, graph construction, output extraction and session compilation are excluded.", "", "Median/P90 are recomputed from raw post-warmup samples using linear interpolation, h=(n−1)q. NR P90 is nearest rank, matching the device convention when indicated. Failed, missing or unverified executions have no latency. No numerical Gate 1 acceptance is implied.", ""]
    for round_info in report["rounds"]:
        lines += ["## " + round_info["round"], "", "Started: " + str(round_info["identity"].get("startedAt", "unavailable")) + ".", "",
                  "| Case | N × K; Cin→Cout | IO / execution | Status | Warmup / samples | Run median / P90 ms | Device NR P90 ms | Linear−NR P90 ms | Run+release median / P90 ms |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for record in round_info["records"]:
            shape, timing = record.get("shape") or {}, record.get("timing") or {}
            run, released = timing.get("run", {}), timing.get("round_trip_and_release", {})
            count = f"{timing['warmup_count']} / {timing['sample_count']}" if timing else "—"
            shape_text = f"{shape.get('n', '?')} × {shape.get('k', '?')}; {shape.get('cin', '?')}→{shape.get('cout', '?')}"
            nr = timing.get("nearest_rank_p90_ms")
            nr_text = fmt(nr) + (" (device mismatch)" if timing.get("device_p90_matches_nearest_rank") is False else "")
            values = [record["case_id"], shape_text, str(record.get("float_io_dtype") or "?") + " / " + ("HTP fp16" if timing else "unverified"), record["status"], count,
                      fmt(run.get("median_ms")) + " / " + fmt(run.get("p90_ms")), nr_text, fmt(timing.get("linear_minus_nearest_rank_p90_ms"), 6),
                      fmt(released.get("median_ms")) + " / " + fmt(released.get("p90_ms"))]
            lines.append("| " + " | ".join(map(cell, values)) + " |")
        lines += ["", "QNN counters below come from separate profiling executions. Accelerator excluding-wait microseconds are diagnostic and are not interchangeable with round-trip latency. VmHWM is app RSS high-water; benchmark/whole includes compilation, and whole additionally includes profiling.", "",
                  "| Case | Profile artifact | Accelerator cycles | Accelerator / excluding-wait / RPC µs | Thermal sample status | HAL SKIN / AP / BAT °C boundary ranges | VmHWM benchmark / whole MiB |",
                  "|---|---|---|---|---|---|---|"]
        for record in round_info["records"]:
            allowed = record["status"] == "completed_strict"
            profile = record.get("profile", {}) if allowed else {}
            thermal, memory = record["thermal"], record["memory"]
            sensor_ranges = thermal["hal_boundary_celsius_ranges"]
            temps = " / ".join("–".join(fmt(v, 1) for v in sensor_ranges[s]) if s in sensor_ranges else "—" for s in ("SKIN", "AP", "BAT"))
            thermal_range = thermal["sample_status_range"]
            status_text = "–".join(map(str, thermal_range)) if thermal_range else "—"
            values = [record["case_id"], profile.get("artifact_status", "not eligible"), fmt(metric(profile, "Accelerator (execute) time (cycles)", "CYCLES"), 0),
                      " / ".join(fmt(metric(profile, event, "US"), 1) for event in ("Accelerator (execute) time", "Accelerator (execute excluding wait) time", "RPC (execute) time")),
                      status_text, temps,
                      " / ".join(fmt(memory[k] / 2**20, 1) if memory[k] is not None else "—" for k in ("benchmark_observed_vmhwm_max_bytes", "whole_result_observed_vmhwm_max_bytes"))]
            lines.append("| " + " | ".join(map(cell, values)) + " |")
        failures = [record for record in round_info["records"] if record["reasons"]]
        if failures:
            lines.append("")
            lines.extend("- " + cell(record["case_id"]) + ": " + cell("; ".join(record["reasons"])) for record in failures)
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args()
    report = summarize(args.source_root)
    out_json = args.output_json or args.source_root / "gate0-summary.json"
    out_md = args.output_md or args.source_root / "gate0-summary.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"json": str(out_json), "markdown": str(out_md), "rounds": len(report["rounds"]),
                      "counts": {r["round"]: r["status_counts"] for r in report["rounds"]}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
