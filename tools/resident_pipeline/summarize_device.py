"""Summarize sealed resident device runs without pooling empty and active work."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def stats(values):
    values = list(values)
    assert values
    return {"n": len(values), "median": median(values), "min": min(values), "max": max(values)}


def metric(rows, field):
    return stats(row[field] / 1e6 for row in rows)


def describe(pairs):
    return {
        "pairs": len(pairs),
        "baselineServiceMs": metric((p["baseline"] for p in pairs), "serviceNs"),
        "residentServiceMs": metric((p["resident"] for p in pairs), "serviceNs"),
        "baselineCpuMs": metric((p["baseline"] for p in pairs), "cpuNs"),
        "residentCpuMs": metric((p["resident"] for p in pairs), "cpuNs"),
        "pairedServiceSavingPercent": stats(
            100 * (1 - p["resident"]["serviceNs"] / p["baseline"]["serviceNs"]) for p in pairs),
        "pairedCpuSavingPercent": stats(
            100 * (1 - p["resident"]["cpuNs"] / p["baseline"]["cpuNs"]) for p in pairs),
        "residentFasterPairs": sum(p["resident"]["serviceNs"] < p["baseline"]["serviceNs"] for p in pairs),
    }


def validate_mode(row):
    if row["mode"] != 1:
        return
    ledger = row["residentStats"]
    assert len(ledger) == 16 and ledger[0] == 1 and ledger[14:] == [0, 0]
    assert ledger[1] == (2 if row["nodes"] else 0)
    if row["nodes"]:
        assert ledger[2] > 0 and ledger[3] > 0 and ledger[13] > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--correctness", required=True, type=Path)
    ap.add_argument("--benchmark", required=True, action="append", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [args.correctness, *args.benchmark]
    identities = []
    for directory in sources:
        receipt = read(directory / "receipt.json")
        assert receipt["allRequestedCompleted"] and receipt["protectedPackagesUnchanged"]
        identities.append({k: receipt["build"][k]["sha256"] for k in ("app", "test")})
    assert all(identity == identities[0] for identity in identities)
    correctness = read(args.correctness / "dagr-resident-correctness.json")
    assert correctness["completed"] and len(correctness["checks"]) == 46
    assert "OK (1 test)" in (args.correctness / "residentCorrectnessAcrossStateTransitions.log").read_text()
    for row in correctness["checks"]:
        validate_mode(row)

    pairs, runs, warmups, all_rows = [], [], [], []
    for directory in args.benchmark:
        report = read(directory / "dagr-resident-service.json")
        assert report["completed"]
        assert "OK (1 test)" in (directory / "residentServiceAbbaIncludesAllPreparation.log").read_text()
        rows = report["rows"]
        assert len(rows) == 52 and len({(r["round"], r["mode"], r["step"]) for r in rows}) == 52
        for row in rows:
            validate_mode(row)
            assert row["thermalBefore"] < 3 and row["thermalAfter"] < 3
        all_rows.extend(rows)
        by_key = {(r["round"], r["mode"], r["step"]): r for r in rows}
        run_pairs = []
        for round_id in (0, 1):
            for step in range(13):
                baseline = by_key[round_id, 0, step]
                resident = by_key[round_id, 1, step]
                for key in ("phase", "beginUs", "endUs", "nodes", "added", "expired", "rgbRefresh"):
                    assert baseline[key] == resident[key], (report["runId"], round_id, step, key)
                pair = {"runId": report["runId"], "round": round_id, "step": step,
                        "baseline": baseline, "resident": resident}
                pairs.append(pair)
                run_pairs.append(pair)
        runs.append({"runId": report["runId"], "scope": report["scope"], "rounds": [
            {"round": r, "order": "AB" if r == 0 else "BA",
             "fullWindow": describe([p for p in run_pairs if p["round"] == r and p["resident"]["nodes"] == 70773]),
             "fullWindowExpiry": describe([p for p in run_pairs if p["round"] == r and p["resident"]["phase"] == "expiry"])}
            for r in (0, 1)]})
        assert len(report["warmups"]) == 4 and all(len(w["rows"]) == 2 for w in report["warmups"])
        warmups.extend({"runId": report["runId"], **w} for w in report["warmups"])

    full_pairs = [p for p in pairs if p["resident"]["nodes"] == 70773]
    resident_full = [p["resident"] for p in full_pairs]
    by_step = [{"step": i, "phase": pairs[i]["resident"]["phase"], "nodes": pairs[i]["resident"]["nodes"],
                **describe([p for p in pairs if p["step"] == i])} for i in range(13)]
    summary = {
        "schemaVersion": 1, "buildSha256": identities[0],
        "correctness": {"runId": correctness["runId"], "statePathCalls": 46,
                        "byMode": dict(Counter(r["mode"] for r in correctness["checks"])),
                        "sixHeadsRawBitEqual": True,
                        "goldenNote": "Original full execution also passed exported Torch/NumPy relative max-error < 1e-4; golden values are not asserted bit-identical."},
        "benchmark": {"serviceCalls": len(all_rows), "nonemptyCalls": sum(r["nodes"] > 0 for r in all_rows),
                      "emptyCalls": sum(r["nodes"] == 0 for r in all_rows), "warmupCalls": sum(len(w["rows"]) for w in warmups),
                      "sixHeadsRawBitEqualAfterTiming": True,
                      "thermalStatuses": sorted({r[k] for r in all_rows for k in ("thermalBefore", "thermalAfter")}),
                      "runs": runs, "byStep": by_step, "fullWindow": describe(full_pairs),
                      "fullWindowExpiry": describe([p for p in full_pairs if p["resident"]["phase"] == "expiry"])},
        "residentFullWindowLedger": {str(index): stats(r["residentStats"][index] / (1e6 if index < 11 else 1) for r in resident_full)
                                     for index in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)},
        "warmups": warmups,
        "limits": ["Paired saving is computed per matching run/round/step, then summarized; it is not a ratio of marginal medians.",
                   "Only four observations per mode/step across two AB/BA invocations; no significance or tail-latency claim.",
                   "Empty, RGB refresh, first nonempty, capacity transitions and recovery are distinct service conditions.",
                   "Thermal status 0 does not prove identical clocks, CPU scheduling or allocation state.",
                   "Cached RGB maps, repeated recorded timestamps and synthetic queue/refresh cases; no camera/CNN/arrival pacing or target-onset labels.",
                   "Ledger 6 includes geometry readback, CPU RGB sampling and B preparation; it is not a sampling-only timer.",
                   "Ledger 12 measures logical feature-stage upload writes and excludes A graph queue uploads; it is not physical bus traffic.",
                   "Two GPU submissions do not imply incremental computation; this candidate recomputes the entire nonempty graph."]}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# Resident phase 1: device measurements", "", "Positive paired saving means the resident candidate is faster. Empty conditions remain separate.", "",
             "| Step | Condition | Nodes | Pairs | Baseline median ms | Resident median ms | Median paired saving | Faster pairs |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in by_step:
        lines.append(f"| {row['step']} | {row['phase']} | {row['nodes']} | {row['pairs']} | {row['baselineServiceMs']['median']:.3f} | {row['residentServiceMs']['median']:.3f} | {row['pairedServiceSavingPercent']['median']:+.2f}% | {row['residentFasterPairs']}/{row['pairs']} |")
    lines += ["", "## Full window, separated by run and order", "",
              "| Run | Order | Baseline median ms | Resident median ms | Median paired saving |", "| --- | --- | ---: | ---: | ---: |"]
    for run in runs:
        for row in run["rounds"]:
            data = row["fullWindow"]
            lines.append(f"| {run['runId']} | {row['order']} | {data['baselineServiceMs']['median']:.3f} | {data['residentServiceMs']['median']:.3f} | {data['pairedServiceSavingPercent']['median']:+.2f}% |")
    lines += ["", "## Measurement limits", "", *["- " + limit for limit in summary["limits"]], ""]
    (args.output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {"inputs": [{"directory": directory.name, "files": [
        {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        for path in sorted(directory.iterdir()) if path.is_file()]} for directory in sources],
        "analyzerSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / "analysis-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"correctnessCalls": 46, "serviceCalls": len(all_rows), "output": str(args.output),
                      "fullWindow": summary["benchmark"]["fullWindow"],
                      "residentFullWindowLedger": summary["residentFullWindowLedger"]}, indent=2))


if __name__ == "__main__":
    main()
