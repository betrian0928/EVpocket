"""Exploratory offset test; agreement across held-out time segments is required."""
import json
import pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
for session in ("20260907_175621", "20260907_175739"):
    path = ROOT / ".dagr-runs/user-recordings-sept07" / session / "analysis"
    event = np.load(path / "event-spatial-time-bins.npz")["counts"].astype(np.float64)
    rgb = np.load(path / "rgb-motion-time-bins.npz")
    pts = rgb["pts_ms"]
    # Stored images are sideways. Rotate motion maps to the inspected upright view.
    motion = np.rot90(rgb["motion"], k=1, axes=(1,2))
    signals = {"screen": motion[:, 10:112, 24:90].mean((1,2)),
               "road": motion[:, 54:112, 26:90].mean((1,2))}
    ev_signals = {"screen": event[:, :, :].sum((1,2)), "road": event[:, 17:44, :].sum((1,2))}
    offsets = np.arange(-1000, 1001, 10)
    rows = []
    for name, signal in signals.items():
        cumulative = np.r_[0, np.cumsum(ev_signals[name])]
        times = np.arange(len(cumulative))*10.0
        for segment in range(3):
            select = (pts >= max(1000, pts[-1]*segment/3)) & (pts < min(pts[-1]-1000, pts[-1]*(segment+1)/3))
            index = np.flatnonzero(select); index = index[index > 0]
            a = np.log1p(signal[index])
            correlations = []
            for offset in offsets:
                energy = np.interp(pts[index]+offset, times, cumulative) - np.interp(pts[index-1]+offset, times, cumulative)
                # Rate normalizes variable RGB frame intervals (33/67 ms in clip 1).
                b = np.log1p(energy / (pts[index]-pts[index-1]))
                correlations.append(float(np.corrcoef(a,b)[0,1]))
            best = int(np.nanargmax(correlations))
            rows.append({"region": name, "segment": segment, "best_offset_ms": int(offsets[best]),
                         "best_correlation": correlations[best], "zero_correlation": correlations[100],
                         "offset_ms": offsets.tolist(), "correlation": correlations})
    report = {"session": session, "definition": "event-relative time = RGB PTS + offset; offsets include exposure/startup/USB anchor uncertainty",
              "method": "log event-rate / log RGB absolute-difference correlation, three disjoint time thirds, two inspected screen masks",
              "scope": "exploratory content timing only; no LED, per-frame capture timestamps, or hardware trigger recorded",
              "rows": rows}
    (path / "temporal-offset-curves.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(session, [{k:v for k,v in r.items() if k not in ("offset_ms","correlation")} for r in rows])
