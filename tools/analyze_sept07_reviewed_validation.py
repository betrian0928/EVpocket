"""Summarize raw device evidence; never converts test success into a realtime claim."""
import argparse
import collections
import datetime as dt
import json
from pathlib import Path
import re
import statistics as st


def stats(values):
    values = sorted(values)
    if not values:
        return None
    return {"n": len(values), "median": st.median(values),
            "p90_nearest_rank": values[max(0, (9 * len(values) + 9) // 10 - 1)],
            "min": values[0], "max": values[-1]}


def sample_stats(samples):
    return {"event_wall_ms": stats([s["wallNs"] / 1e6 for s in samples]),
            "gpu_ms": stats([s["gpuNs"] / 1e6 for s in samples]),
            "pool_wall_ms": stats([sum(t["wallNs"] for t in s["stages"]
                if t["stage"] in {"pool1", "pool1_image", "pool2", "pool3", "pool4"}) / 1e6
                for s in samples])}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def analyze(root):
    out = {"evidence": str(root.resolve()), "sustained_realtime_accepted": False}
    pool_path = root / "dagr-pool-output-regions-abba.json"
    if pool_path.exists():
        raw = load(pool_path)
        legs = raw["legs"]
        if len(legs) != 4 or [l["poolOutputRegions"] for l in legs] != [False, True, True, False]:
            raise ValueError("Incomplete/non-ABBA report")
        if any(len(l["samples"]) != 5 for l in legs):
            raise ValueError("Expected five raw samples in each leg")
        a = legs[0]["samples"] + legs[3]["samples"]
        b = legs[1]["samples"] + legs[2]["samples"]
        sa, sb = sample_stats(a), sample_stats(b)
        thermal = [x for l in legs for x in (l["thermalBefore"], l["thermalAfter"])]
        out["pool"] = {"nodes": raw["nodeCount"], "thermal_levels": thermal,
            "thermal_comparable": len(set(thermal)) == 1 and thermal[0] < 3,
            "A": sa, "B": sb,
            "legs": [{"leg": l["leg"], "candidate": l["poolOutputRegions"],
                      "process_cpu_ms": l["processCpuMs"], **sample_stats(l["samples"])} for l in legs],
            "B_event_wall_median_change_pct": 100 * (sb["event_wall_ms"]["median"] / sa["event_wall_ms"]["median"] - 1),
            "caveat": "One fixed-fixture small-sample ABBA; stable thermal tier does not establish equal clocks or sustained benefit."}
    sustained_path = root / "dagr-sustained.json"
    if sustained_path.exists():
        raw = load(sustained_path)
        samples = raw["samples"]
        spans = collections.Counter()
        longest_unchanged = 0.0
        last_change = samples[0]["hostNs"]
        previous_window = samples[0].get("windowEndUs")
        changed = 0
        for i, sample in enumerate(samples):
            now = sample["hostNs"]
            if i:
                spans[str(samples[i - 1]["thermal"])] += (now - samples[i - 1]["hostNs"]) / 1e9
            if sample.get("windowEndUs") != previous_window:
                longest_unchanged = max(longest_unchanged, (now - last_change) / 1e9)
                last_change = now
                previous_window = sample.get("windowEndUs")
                changed += 1
        longest_unchanged = max(longest_unchanged, (samples[-1]["hostNs"] - last_change) / 1e9)
        out["physical_observations"] = {"requested_seconds": raw["durationSeconds"], "samples": len(samples),
            "covered_seconds": (samples[-1]["hostNs"] - samples[0]["hostNs"]) / 1e9,
            "thermal_seconds_left_endpoint": dict(spans),
            "observed_window_changes": changed, "longest_same_window_or_empty_seconds": longest_unchanged,
            "status_examples_top8": dict(collections.Counter(s.get("status", "<missing>") for s in samples).most_common(8)),
            "status_unique_count": len({s.get("status", "<missing>") for s in samples}),
            "caveat": "500 ms snapshots; observed window changes are not total completions, and gaps are sampling-limited."}
    log_path = root / "physical-logcat-continuous.txt"
    if log_path.exists():
        records, bad = [], 0
        pattern = re.compile(r"^(\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\s+.*? (DAGR_[A-Z_]+JSON) (\{.*\})\s*$")
        for line in log_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
            match = pattern.match(line)
            if not match:
                continue
            try:
                record = json.loads(match[3])
            except json.JSONDecodeError:
                bad += 1
                continue
            stamp = dt.datetime.strptime("2026-" + match[1], "%Y-%m-%d %H:%M:%S.%f")
            records.append((stamp, match[2], record))
        live = [(t, r) for t, tag, r in records if tag == "DAGR_LIVE_JSON"]
        inputs = [(t, r) for t, tag, r in records if tag == "DAGR_LIVE_INPUT_JSON"]
        live_summary = {"valid_processing_log_rows": len(live), "invalid_json_rows": bad}
        if live:
            elapsed = (live[-1][0] - live[0][0]).total_seconds()
            live_summary.update({"first_log": str(live[0][0]), "last_log": str(live[-1][0]),
                "between_first_last_seconds": elapsed,
                "logged_processing_cadence_hz": (len(live) - 1) / elapsed if elapsed > 0 else None,
                "max_inter_log_gap_seconds": max(((b[0] - a[0]).total_seconds() for a, b in zip(live, live[1:])), default=0),
                "nodes": stats([r["nodes"] for _, r in live])})
            for key in ("processingNs", "eventWallNs", "gpuNs", "rgbTotalNs", "completedAfterArrivalNs", "stageGapNs"):
                live_summary[key.replace("Ns", "Ms")] = stats([r[key] / 1e6 for _, r in live if r.get(key) is not None])
            bins = collections.defaultdict(list)
            for t, r in live:
                bins[int((t - live[0][0]).total_seconds() // 60)].append(r)
            live_summary["minute_bins_from_first_log"] = {str(k): {"rows": len(rows),
                "nodes": stats([r["nodes"] for r in rows]),
                "event_wall_ms": stats([r["eventWallNs"] / 1e6 for r in rows])} for k, rows in bins.items()}
        live_summary["caveat"] = "Processor logs precede publication and may include warm-up/teardown; cadence is not UI FPS or an accuracy metric."
        if inputs:
            live_summary["last_input_counters"] = inputs[-1][1]
        out["physical_processing_logs"] = live_summary
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    result = analyze(args.evidence)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    (args.evidence / "analysis-summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
