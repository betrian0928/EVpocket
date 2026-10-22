"""Read-only stage attribution for the two complete September 7 direct-input replays.

The source windows and coverage are unchanged. This descriptive audit does not compare
optimization arms and cannot separate DVFS drift from scene complexity across clips.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/experiments/assets/2026-09-06-device-acceptance/190537-sept07-recorded-direct"
DESTINATION = ROOT / "docs/experiments/assets/2026-09-07-followup-gpu-stage-audit.json"


def metrics(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    x = (len(ordered) - 1) * .9
    lo, hi = math.floor(x), math.ceil(x)
    return {
        "median": statistics.median(ordered),
        "p90Linear": ordered[lo] + (ordered[hi] - ordered[lo]) * (x - lo),
        "mean": statistics.mean(ordered),
        "min": ordered[0], "max": ordered[-1],
    }


def summarize(rows: list[dict]) -> dict:
    stage_values: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        stages: dict[str, list[float]] = {}
        for stage in row["stages"]:
            pair = stages.setdefault(stage["stage"], [0., 0.])
            pair[0] += stage["wallNs"] / 1e6
            pair[1] += stage["gpuNs"] / 1e6
        for name, pair in stages.items():
            stage_values.setdefault(name, []).append(tuple(pair))
    stages = []
    for name, pairs in stage_values.items():
        stages.append({
            "name": name,
            "overlapsParent": name.rsplit("_", 1)[-1] in ("alloc", "sample"),
            "windowCount": len(pairs),
            "wallMs": metrics([v[0] for v in pairs]),
            "gpuMs": metrics([v[1] for v in pairs]),
            "wallMinusGpuMs": metrics([v[0] - v[1] for v in pairs]),
        })
    return {
        "windowCount": len(rows),
        "nodes": metrics([r["nodes"] for r in rows]),
        "eventWallMs": metrics([r["eventWallNs"] / 1e6 for r in rows]),
        "gpuMs": metrics([r["gpuNs"] / 1e6 for r in rows]),
        "wallMinusGpuMs": metrics([(r["eventWallNs"] - r["gpuNs"]) / 1e6 for r in rows]),
        "rgbInputPrepareMs": metrics([r["inputPrepareNs"] / 1e6 for r in rows]),
        "stages": sorted(stages, key=lambda s: -s["wallMs"]["median"]),
    }


def main() -> None:
    files = []
    for path in sorted(SOURCE.glob("dagr-recorded-*-direct.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["completeRawAudit"] and not data["thermalStopped"]
        rows = data["rows"]
        warm = rows[5:]
        bins = []
        for lo, hi in [(0, 50000), (50000, 80000), (80000, 110000), (110000, 150001)]:
            selected = [r for r in warm if lo <= r["nodes"] < hi]
            if selected:
                bins.append({"nodesMinInclusive": lo, "nodesMaxExclusive": hi, **summarize(selected)})
        files.append({
            "source": path.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "session": data["session"],
            "coverage": {k: data[k] for k in ("decodedEvents", "emittedWindows", "overflowWindows", "unpairedWindows", "thermalSkippedWindows")},
            "allInferredWindows": summarize(rows),
            "excludingFirstFiveInferredWindows": summarize(warm),
            "nodeBinsExcludingFirstFive": bins,
        })
    assert len(files) == 2
    report = {
        "scope": "Descriptive attribution of existing complete serial offline replays, not a new phone measurement",
        "units": "milliseconds except node/count fields",
        "notes": [
            "Both all-window and first-five-excluded summaries are preserved; exclusion only isolates warm execution and never changes coverage.",
            "Same-name relative_coordinates occurrences are added within each window before quantiles.",
            "image_sample*_alloc and image_sample*_sample overlap the unsuffixed parent; do not sum both.",
            "Wall minus GPU includes JNI, validation, preparation, allocation, scheduling, synchronization and readback; it is not CPU active time.",
            "Medians are not additive. Cross-clip load bins remain confounded by GPU clocks and test order.",
            "Original stage JSON retained only wallNs/gpuNs, so JNI copies cannot be separated from native prepare/dispatch/readback with these files.",
        ],
        "files": files,
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(DESTINATION)


if __name__ == "__main__":
    main()
