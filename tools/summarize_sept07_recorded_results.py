"""Recompute phone metrics from complete raw reports, keeping rejected windows visible."""
import json
import pathlib
import argparse
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--direct", action="store_true", help="Summarize complete direct-input replays, not the baseline")
args=parser.parse_args()
EVIDENCE=ROOT/"docs/experiments/assets/2026-09-06-device-acceptance"/(
    "190537-sept07-recorded-direct" if args.direct else "182613-sept07-recorded-baseline")
result={"clips":[],"real_time_window_ms":50,"accuracy_claim":False,
        "source":str(EVIDENCE.relative_to(ROOT)),"native_block_direct":args.direct,
        "causal_before_after_claim":False,
        "comparison_limit":"Full clips ran in different orders; GPU clocks and thermal history were not controlled. Use paired same-window evidence for optimization attribution."}
for p in sorted(EVIDENCE.glob("dagr-recorded-2026*.json")):
    q=json.loads(p.read_text(encoding="utf-8-sig")); rows=q["rows"]
    assert q["completeRawAudit"] and not q["thermalStopped"], p
    windows=q["emittedWindows"]+q["overflowWindows"]
    clip={k:q[k] for k in ("session","decodedEvents","firstEventUs","lastEventUs","timestampRegressions","overflowWindows","emittedWindows","unpairedWindows","thermalSkippedWindows")}
    clip.update({"complete_windows":windows,"inferred_windows":len(rows),"coverage":len(rows)/windows,
                 "overflow_fraction":q["overflowWindows"]/windows,"elapsed_s":q["elapsedNs"]/1e9,
                 "inferred_windows_per_wall_second":len(rows)/(q["elapsedNs"]/1e9),
                 "event_windows_le_50ms":sum(r["eventWallNs"]<=50e6 for r in rows),
                 "serial_windows_le_50ms":sum(r["serialComputeNs"]<=50e6 for r in rows),
                 "decode_s":q["decodeNs"]/1e9,"builder_s":q["builderNs"]/1e9,
                 "thermal_levels":sorted(set(r["thermal"] for r in rows))})
    for key in ("nodes","rgbNs","eventWallNs","gpuNs","serialComputeNs","inputPrepareNs"):
        values=np.array([r[key] for r in rows],dtype=np.float64)/(1 if key=="nodes" else 1e6)
        clip[key]={"median":float(np.median(values)),"p90":float(np.percentile(values,90)),"min":float(values.min()),"max":float(values.max())}
    result["clips"].append(clip)
target=ROOT/"docs/experiments/assets/2026-09-07-recorded-review"
target.mkdir(parents=True,exist_ok=True)
(target/("replay-direct-summary.json" if args.direct else "replay-summary.json")).write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
