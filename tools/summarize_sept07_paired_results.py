"""Summarize 40 alternating AB pairs and 15 AA controls on one fixed window.

The bootstrap describes this run's paired variation, not generalization across scenes/devices.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/experiments/assets/2026-09-06-device-acceptance/190128-sept07-block-direct/dagr-recorded-candidates.json"
q = json.loads(SOURCE.read_text(encoding="utf-8-sig"))
pairs = [p for p in q["pairedSamples"] if not p["controlAA"]]
controls = [p for p in q["pairedSamples"] if p["controlAA"]]
assert len(pairs) == 40 and len(controls) == 15
a, b = [], []
for p in pairs:
    assert sorted(s["enabled"] for s in p["samples"]) == [False, True]
    a.append(next(s["wallNs"] for s in p["samples"] if not s["enabled"]) / 1e6)
    b.append(next(s["wallNs"] for s in p["samples"] if s["enabled"]) / 1e6)
a, b = np.array(a), np.array(b)
delta = b - a
rng = np.random.default_rng(901)
bootstrap = np.median(rng.choice(delta, size=(10000, len(delta)), replace=True), axis=1)
aa = [(p["samples"][1]["wallNs"] - p["samples"][0]["wallNs"]) / 1e6 for p in controls]
legs = []
for leg in q["legs"]:
    legs.append({k: leg[k] for k in ("candidate", "enabled", "leg", "cpuMs", "gcCount", "thermalBefore", "thermalAfter")})
    legs[-1].update({"sample_count": len(leg["samples"]),
        "wall_median_ms": float(np.median([s["wallNs"] for s in leg["samples"]]) / 1e6),
        "gpu_median_ms": float(np.median([s["gpuNs"] for s in leg["samples"]]) / 1e6)})
result = {
    "source": str(SOURCE.relative_to(ROOT)),
    "session": q["session"], "window_start_us": q["windowStartUs"], "nodes": q["nodes"],
    "scope": "Repeated same recorded window on one phone; not whole-clip, end-to-end latency, power, or accuracy validation",
    "pairs": len(pairs), "aa_pairs": len(controls),
    "ab_order_pairs": sum(not p["samples"][0]["enabled"] for p in pairs),
    "a_wall_median_ms": float(np.median(a)), "b_wall_median_ms": float(np.median(b)),
    "median_reduction_percent": float((1 - np.median(b) / np.median(a)) * 100),
    "paired_b_minus_a_median_ms": float(np.median(delta)),
    "paired_bootstrap_95ci_ms": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
    "bootstrap_seed": 901, "bootstrap_resamples": 10000,
    "b_faster_pairs": int(np.sum(delta < 0)),
    "aa_second_minus_first_median_ms": float(np.median(aa)),
    "aa_second_minus_first_range_ms": [min(aa), max(aa)],
    "thermal_levels": sorted({s["thermal"] for p in q["pairedSamples"] for s in p["samples"]}),
    "block1_bits_match": q["block1BitsMatch"], "topology_and_counts_match": q["topologyAndCountsMatch"],
    "maximum_feature_absolute_difference": max(c["values"]["maxAbs"] for c in q["comparisons"]),
    "maximum_position_absolute_difference": max(c["positions"]["maxAbs"] for c in q["comparisons"]),
    "abba_legs": legs,
}
target = ROOT / "docs/experiments/assets/2026-09-07-recorded-review/paired-direct-summary.json"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
