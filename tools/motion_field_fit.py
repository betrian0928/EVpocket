#!/usr/bin/env python3
"""Feasibility experiment for the motion-field rule (EVENT_STREAM_EDITING_RESEARCH.md §9.4):
fit camera / object motions per window by contrast maximisation on the events alone, write them as
`motion_field` rules into a copy of the recording's auto-layer sidecar, and measure what the
"background = explained by the camera motion" layer does to the existing layers.

    python tools/motion_field_fit.py <prefix> --raw <events.raw> --out <outprefix>
        [--window-us 40000] [--vmax 6000] [--fit-events 250000] [--taus 2,3,4,6,8] [--tau 3]
        [--gain 1.5] [--models 2] [--ego-prior slow] [--ego-max-speed 600] [--gate-coverage 0.5]
        [--chunk 4] [--no-noise]

<prefix> is an auto-layering harness prefix (<prefix>_segment.json / _layers.json / _windows.csv as
RealRecordingHarnessTest writes them): the segment and its windows are reused, and the auto layers
(flicker, hot pixels, noise, objects) give the cross-tabulation "how much of each layer is explained
by which motion". Outputs under <outprefix>:

    _fit.csv       per window: events, largest time gap, coverage, the dominant motion (model 1) and the
                   motion of its residual (model 2) with their focus gains, which one was taken as the
                   camera (ego) and which as an object, the share of events explained by each and by
                   neither, fit time
    _crosstab.csv  per existing layer: events, share explained by the ego motion / by the object motion /
                   by neither (whole segment)
    _layers.json   the auto sidecar plus a BACKGROUND layer (ego motion_field rule, lowest priority) and an
                   "对象（运动场）" MOTION layer (object motion_field rule, after the tracks), with
                   _segment.json / _windows.csv alongside so render_layers_demo.py can colour them
    _report.txt    the console summary

Model: `translation2` only (one image-plane velocity per window), the first-order approximation of a
rotating hand-held camera; the objective is the mean IWE support per event (sum of squared counts / N,
one of the CMax focus functions), searched coarse-to-fine on a padded, downsampled accumulator with a
subsample of the window's events, then refined at full resolution.

Two models by greedy peeling (--models 2): model 1 on all events; the events it does not sharpen
(support under it < max(tau, gain x static support)) are fitted again for model 2 (a residual that
cannot be sharpened counts as motion 0). Which motion is the camera is NOT observable from events alone
when the scene is static (§9.1), so two priors decide, and they are what an IMU would replace: a window
whose coverage (share of 32 px cells with >= 5 events) is below --gate-coverage has no observable camera
motion (ego none, model 1 = object); otherwise (--ego-prior slow) the camera is the better-supported
motion not faster than --ego-max-speed, or "held still" (0, 0) when both are faster, and the fastest
motion above that limit is the object. s4 was recorded with the phone held still and a hand waving in
front of it, which is exactly the case the slow prior encodes; for a panning camera it would be wrong.

Per-event tests written into the rules: background `iwe_support` (support under the ego motion >= tau);
object `iwe_gain` (support under the object motion >= tau and >= --gain x the support under zero motion).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evt3_layers as EL  # noqa: E402

try:
    from numba import njit
except Exception:  # pragma: no cover
    njit = None

FP_BITS = 24
BACKGROUND_COLOR = "#FF5B7C99"
OBJECT_COLOR = "#FFFF8C42"


# ──────────────────────────────────────────────────────────────────────────
# focus function
# ──────────────────────────────────────────────────────────────────────────

def _focus_py(xs, ys, dt, vx, vy, inv_ds, gw, gh, pad, acc):
    acc[:] = 0
    ix = np.floor((xs - vx * dt) * inv_ds).astype(np.int64) + pad
    iy = np.floor((ys - vy * dt) * inv_ds).astype(np.int64) + pad
    ok = (ix >= 0) & (ix < gw) & (iy >= 0) & (iy < gh)
    key = iy[ok] * gw + ix[ok]
    c = np.bincount(key, minlength=gw * gh)
    n = int(ok.sum())
    return float((c.astype(np.float64) ** 2).sum()) / max(n, 1)


if njit is not None:
    @njit(cache=True)
    def _focus_nb(xs, ys, dt, vx, vy, inv_ds, gw, gh, pad, acc):  # pragma: no cover (compiled)
        acc[:] = 0
        s = 0.0
        n = 0
        for i in range(xs.size):
            ix = int(math.floor((xs[i] - vx * dt[i]) * inv_ds)) + pad
            iy = int(math.floor((ys[i] - vy * dt[i]) * inv_ds)) + pad
            if 0 <= ix < gw and 0 <= iy < gh:
                k = iy * gw + ix
                s += 2.0 * acc[k] + 1.0          # (c+1)^2 - c^2
                acc[k] += 1
                n += 1
        return s / max(n, 1)
    focus = _focus_nb
else:
    focus = _focus_py


class Fitter:
    """Coarse-to-fine search of (vx, vy) in px/s maximising the focus of a window's events."""

    def __init__(self, width: int, height: int, vmax: float, half_us: int):
        self.W, self.H, self.vmax = width, height, vmax
        self.pad_px = int(math.ceil(1.15 * vmax * half_us * 1e-6)) + 2   # refinement may overshoot vmax a little
        self._acc = {}

    def grid(self, ds: int):
        pad = -(-self.pad_px // ds)
        gw = -(-self.W // ds) + 2 * pad
        gh = -(-self.H // ds) + 2 * pad
        key = (ds, gw, gh)
        if key not in self._acc:
            self._acc[key] = np.zeros(gw * gh, dtype=np.int32)
        return gw, gh, pad, self._acc[key]

    def eval(self, xs, ys, dt, vx, vy, ds):
        gw, gh, pad, acc = self.grid(ds)
        return focus(xs, ys, dt, vx, vy, 1.0 / ds, gw, gh, pad, acc)

    def search(self, xs, ys, dt, n_coarse: int, n_fine: int):
        """xs, ys float64 px; dt float64 seconds from the window midpoint. Returns (vx, vy, F0, F*)."""
        def pick(a, n):
            if a.size <= n:
                return a
            return a[np.linspace(0, a.size - 1, n).astype(np.int64)]
        sub_c = pick(np.arange(xs.size), n_coarse)
        sub_f = pick(np.arange(xs.size), n_fine)
        xc, yc, tc = xs[sub_c], ys[sub_c], dt[sub_c]
        xf, yf, tf = xs[sub_f], ys[sub_f], dt[sub_f]
        best, bv = -1.0, (0.0, 0.0)
        step = 200.0
        vs = np.arange(-self.vmax, self.vmax + 1e-9, step)
        for vx in vs:
            for vy in vs:
                f = self.eval(xc, yc, tc, vx, vy, 8)
                if f > best:
                    best, bv = f, (float(vx), float(vy))
        for span, st, ds in ((250.0, 50.0, 4), (60.0, 12.0, 2), (15.0, 3.0, 1), (4.0, 1.0, 1)):
            cx, cy = bv
            best = -1.0
            for vx in np.arange(cx - span, cx + span + 1e-9, st):
                for vy in np.arange(cy - span, cy + span + 1e-9, st):
                    f = self.eval(xf, yf, tf, vx, vy, ds)
                    if f > best:
                        best, bv = f, (float(vx), float(vy))
        f0 = self.eval(xf, yf, tf, 0.0, 0.0, 1)
        return bv[0], bv[1], f0, best


# ──────────────────────────────────────────────────────────────────────────
# per-window measurements
# ──────────────────────────────────────────────────────────────────────────

def coverage(x, y, width, height, cell=32, min_events=5) -> float:
    cols, rows = -(-width // cell), -(-height // cell)
    c = np.bincount((y // cell) * cols + (x // cell), minlength=cols * rows)
    return float((c >= min_events).sum()) / float(cols * rows)


def to_fp(v_px_s: float) -> int:
    return int(round(v_px_s * 1e-6 * (1 << FP_BITS)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix")
    ap.add_argument("--raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window-us", type=int)
    ap.add_argument("--vmax", type=float, default=6000.0, help="search range, px/s")
    ap.add_argument("--fit-events", type=int, default=250000, help="events per window used by the fine stages")
    ap.add_argument("--coarse-events", type=int, default=60000)
    ap.add_argument("--taus", default="2,3,4,6,8")
    ap.add_argument("--tau", type=int, default=3, help="threshold written into the rules and used for the cross-tab")
    ap.add_argument("--gain", type=float, default=1.5, help="iwe_gain test: support must reach this x the static support")
    ap.add_argument("--tau-mode", default="fixed", choices=("fixed", "density"),
                    help="density: per-window thresholds max(--tau, round(--tau-kappa x the window's mean support under "
                         "zero velocity)), written as the rules' `thresholds`; fixed: one --tau for every window")
    ap.add_argument("--tau-kappa", type=float, default=1.5)
    ap.add_argument("--bg-test", default="support", choices=("support", "contrast", "gain"),
                    help="background rule's test: iwe_support, or iwe_contrast (support must also stand "
                         "--contrast-kappa x above the mean of its (2r+1)^2 neighbourhood in the counts image: thin "
                         "scene structure passes, a moving object's filled blur does not), or iwe_gain (support must also "
                         "reach --bg-gain x the support under zero motion: the camera motion must sharpen the event, so a "
                         "dense but differently moving object is not taken as background)")
    ap.add_argument("--bg-gain", type=float, default=None, help="gain of the background's iwe_gain test (default: --gain)")
    ap.add_argument("--contrast-radius", type=int, default=4)
    ap.add_argument("--contrast-kappa", type=float, default=1.5)
    ap.add_argument("--tau-density-on", default="bg", choices=("bg", "both"),
                    help="density mode: per-window thresholds for the background rule only (the object rule's gain "
                         "test already normalises by the static support), or for both rules")
    ap.add_argument("--models", type=int, default=2, choices=(1, 2))
    ap.add_argument("--ego-prior", default="slow", choices=("slow", "first"),
                    help="slow: the camera is the better-supported fitted motion not faster than --ego-max-speed, "
                         "else 'held still' (0, 0), and a faster motion is an object; first: model 1 is the camera")
    ap.add_argument("--ego-max-speed", type=float, default=600.0, help="px/s; the 'slow' prior's camera speed limit")
    ap.add_argument("--min-residual", type=int, default=50000, help="events needed to fit model 2")
    ap.add_argument("--chunk", type=int, default=4, help="windows decoded per pass")
    ap.add_argument("--decode-chunk-words", type=int, default=1 << 22,
                    help="EVT3 tokens per decoder pass (bounds the transient memory; the tool's default is 1 << 24)")
    ap.add_argument("--gate-coverage", type=float, default=0.5)
    ap.add_argument("--no-noise", action="store_true", help="drop the noise rule from the cross-tab (faster)")
    ap.add_argument("--polarity-aware", action="store_true")
    ap.add_argument("--background-after-tracks", action="store_true",
                    help="write the background rule after the track rules, so the camera motion reclaims the scene "
                         "texture inside an object's box (the object motion-field rule still follows it)")
    ap.add_argument("--max-windows", type=int)
    a = ap.parse_args()
    EL.CHUNK_WORDS = int(a.decode_chunk_words)

    prefix = a.prefix
    seg = json.loads(Path(prefix + "_segment.json").read_text(encoding="utf-8"))
    doc = json.loads(Path(prefix + "_layers.json").read_text(encoding="utf-8"))
    if a.no_noise:
        doc["rules"] = [r for r in doc["rules"] if r.get("type") != "noise"]
    raw = Path(a.raw) if a.raw else Path(prefix).parent / seg["raw"]
    if not raw.is_file():
        sys.exit(f"RAW not found: {raw} (pass --raw)")
    layers = EL.Layers(int(doc.get("base_event_ts_us", 0)), bool(doc.get("base_visible", True)),
                       {int(l["id"]): bool(l.get("visible", True)) for l in doc["layers"]}, list(doc["rules"]))
    idx = EL.load_index(raw.with_suffix(".idx"), raw)
    width, height = EL.sensor_geometry(EL.read_header(raw)[0])
    win = a.window_us or int(seg["window_us"])
    start, end = int(seg["start_us"]), int(seg["end_us"])
    base = int(doc.get("base_event_ts_us", 0))
    n_win = (end - start) // win
    if a.max_windows:
        n_win = min(n_win, a.max_windows)
    taus = [int(s) for s in a.taus.split(",")]
    bg_gain = a.bg_gain if a.bg_gain is not None else a.gain
    names = {0: "底层"}
    names.update({int(l["id"]): l["name"] for l in doc["layers"]})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    fitter = Fitter(width, height, a.vmax, win // 2)
    rows = []
    ego_params = [None] * n_win
    obj_params = [None] * n_win
    taus_w = [None] * n_win          # per-window thresholds in density mode
    cross = {}          # layer id -> [events, by ego, by object, by neither]
    t_all = time.time()
    print(f"{raw.name}: {n_win} windows of {win} us from {start} ({width}x{height}), "
          f"{len(doc['rules'])} auto rules{' (noise dropped)' if a.no_noise else ''}, models {a.models}, "
          f"ego prior {a.ego_prior}, coverage gate {a.gate_coverage}", flush=True)

    def fit(xw, yw, tw, tmid):
        dt_s = (tw - tmid).astype(np.float64) * 1e-6
        return fitter.search(xw.astype(np.float64), yw.astype(np.float64), dt_s, a.coarse_events, a.fit_events)

    def sup(tw, xw, yw, pw, tmid, v):
        if v is None:
            return np.zeros(tw.size, dtype=np.int64)
        return EL.motion_field_support(tw - tmid, xw, yw, pw, to_fp(v[0]), to_fp(v[1]), FP_BITS, width, height, a.polarity_aware)

    for c0 in range(0, n_win, a.chunk):
        ws = list(range(c0, min(c0 + a.chunk, n_win)))
        cs, ce = start + ws[0] * win, start + (ws[-1] + 1) * win
        t0 = time.time()
        t, x, y, p, layer = EL.assign_between(raw, cs, ce, idx, layers, width, height)
        t_dec = time.time() - t0
        x = x.astype(np.int64)
        y = y.astype(np.int64)
        for w in ws:
            s0 = start + w * win
            sel = (t >= s0) & (t < s0 + win)
            tw, xw, yw, pw, lw = t[sel], x[sel], y[sel], p[sel], layer[sel]
            n = int(tw.size)
            tmid = s0 + win // 2
            gap = int(np.diff(tw).max()) if n > 1 else win
            cov = coverage(xw, yw, width, height) if n else 0.0
            t1 = time.time()
            v1 = v2 = None
            g1 = g2 = 0.0
            s_static = sup(tw, xw, yw, pw, tmid, (0.0, 0.0)) if n else np.zeros(0, np.int64)
            if n >= 1000:
                vx, vy, f0, f1 = fit(xw, yw, tw, tmid)
                v1, g1 = (vx, vy), (f1 / f0 if f0 else 0.0)
                if a.models == 2:
                    s1 = sup(tw, xw, yw, pw, tmid, v1)
                    resid = ~((s1 >= a.tau) & (s1 >= a.gain * s_static))
                    if int(resid.sum()) >= a.min_residual:
                        vx2, vy2, f02, f12 = fit(xw[resid], yw[resid], tw[resid], tmid)
                        v2, g2 = (vx2, vy2), (f12 / f02 if f02 else 0.0)
            # which motion is the camera: events alone cannot tell (§9.1), these are the priors an IMU replaces
            gated = cov < a.gate_coverage
            if v2 is not None and g2 < 1.02:
                v2 = (0.0, 0.0)                 # the residual cannot be sharpened: it (almost) does not move
            if v1 is None:
                ego, obj = None, None
            elif gated:
                ego, obj = None, v1             # no scene-wide events: nothing the camera could have caused
            elif a.ego_prior == "first":
                ego, obj = v1, v2
            else:
                cands = [v for v in (v1, v2) if v is not None]
                slow = [v for v in cands if math.hypot(*v) <= a.ego_max_speed]
                fast = [v for v in cands if math.hypot(*v) > a.ego_max_speed]
                ego = slow[0] if slow else (0.0, 0.0)   # the better-supported slow motion, else "held still"
                obj = fast[0] if fast else None
            fit_ms = (time.time() - t1) * 1000.0
            ego_params[w] = [to_fp(ego[0]), to_fp(ego[1])] if ego is not None else None
            obj_params[w] = [to_fp(obj[0]), to_fp(obj[1])] if obj is not None else None
            # this window's threshold: fixed, or scaled with the window's density (mean support under zero velocity)
            tau_w = a.tau
            if a.tau_mode == "density" and n:
                tau_w = max(a.tau, int(round(a.tau_kappa * float(s_static.mean()))))
                taus_w[w] = tau_w
            # exact rule semantics (integer warp): background = support under ego >= tau (and, with the contrast
            # test, above its neighbourhood); object = gain test
            if a.bg_test == "contrast" and ego is not None and n:
                s_ego, box_sum, box_area = EL.motion_field_contrast(tw - tmid, xw, yw, pw, to_fp(ego[0]), to_fp(ego[1]), FP_BITS,
                                                                    width, height, a.polarity_aware, a.contrast_radius)
                ego_contrast = s_ego * box_area * 100 >= int(round(a.contrast_kappa * 100)) * box_sum
            elif a.bg_test == "gain" and ego is not None and n:
                s_ego = sup(tw, xw, yw, pw, tmid, ego)
                ego_contrast = s_ego * 100 >= int(round(bg_gain * 100)) * s_static
            else:
                s_ego = sup(tw, xw, yw, pw, tmid, ego) if ego is not None else np.zeros(n, np.int64)
                ego_contrast = np.ones(n, dtype=bool)
            s_obj = sup(tw, xw, yw, pw, tmid, obj) if obj is not None else np.zeros(n, np.int64)
            tau_obj = tau_w if a.tau_density_on == "both" else a.tau
            by_obj = (s_obj >= tau_obj) & (s_obj >= a.gain * s_static)
            by_ego = (s_ego >= tau_w) & ego_contrast & ~by_obj
            neither = ~(by_obj | by_ego)
            expl_ego = {tau: float(((s_ego >= tau) & ~by_obj).mean()) if n else 0.0 for tau in taus}
            for lid in np.unique(lw).tolist():
                m = lw == lid
                c = cross.setdefault(int(lid), [0, 0, 0, 0])
                c[0] += int(m.sum())
                c[1] += int(by_ego[m].sum())
                c[2] += int(by_obj[m].sum())
                c[3] += int(neither[m].sum())
            rows.append({"w": w, "start_us": s0, "events": n, "max_gap_us": gap, "coverage": round(cov, 3),
                         "gated": int(gated), "tau": tau_w, "static_mean": round(float(s_static.mean()), 3) if n else 0.0,
                         "v1x": round(v1[0], 1) if v1 else "", "v1y": round(v1[1], 1) if v1 else "", "gain1": round(g1, 3),
                         "v2x": round(v2[0], 1) if v2 else "", "v2y": round(v2[1], 1) if v2 else "", "gain2": round(g2, 3),
                         "ego_x": round(ego[0], 1) if ego else "", "ego_y": round(ego[1], 1) if ego else "",
                         "obj_x": round(obj[0], 1) if obj else "", "obj_y": round(obj[1], 1) if obj else "",
                         "by_ego": round(float(by_ego.mean()) if n else 0.0, 4),
                         "by_obj": round(float(by_obj.mean()) if n else 0.0, 4),
                         "neither": round(float(neither.mean()) if n else 0.0, 4),
                         **{f"ego_t{tau}": round(expl_ego[tau], 4) for tau in taus},
                         "fit_ms": round(fit_ms, 1)})
            def fmt(v):
                return f"({v[0]:6.0f},{v[1]:6.0f})" if v else "      -      "
            print(f"w{w:03d} {n:>9,} ev gap {gap/1000:5.1f} ms cov {cov:.2f} m1 {fmt(v1)} x{g1:.2f} m2 {fmt(v2)} x{g2:.2f} "
                  f"ego {fmt(ego)} obj {fmt(obj)} by ego {by_ego.mean() if n else 0:.3f} obj {by_obj.mean() if n else 0:.3f} "
                  f"none {neither.mean() if n else 0:.3f} {'GATED ' if gated else ''}{fit_ms:6.0f} ms", flush=True)
        print(f"  chunk {ws[0]}..{ws[-1]} decoded+assigned in {t_dec:.1f} s", flush=True)
        del t, x, y, p, layer

    # ── outputs ────────────────────────────────────────────────────────────
    keys = list(rows[0].keys())
    with open(str(out) + "_fit.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    lines = []
    total = sum(r["events"] for r in rows)
    lines.append(f"{raw.name}: {n_win} windows x {win} us, {total:,} events, {width}x{height}, model translation2, "
                 f"tau {a.tau}, gain {a.gain}, models {a.models}, ego prior {a.ego_prior}, coverage gate {a.gate_coverage}, "
                 f"fp_bits {FP_BITS}, {'polarity-aware' if a.polarity_aware else 'polarity-blind'} IWE, {time.time() - t_all:.0f} s wall")
    with_ego = [r for r in rows if r["ego_x"] != ""]
    with_obj = [r for r in rows if r["obj_x"] != ""]
    gated = [r for r in rows if r["gated"]]
    lines.append(f"windows with a camera motion: {len(with_ego)}, with an object motion: {len(with_obj)}, gated (no observable camera motion): {len(gated)}")
    if with_ego:
        sp = np.array([math.hypot(r["ego_x"], r["ego_y"]) for r in with_ego])
        lines.append(f"camera speed px/s: median {np.median(sp):.0f}, p10 {np.percentile(sp, 10):.0f}, p90 {np.percentile(sp, 90):.0f}, max {sp.max():.0f}")
    if with_obj:
        sp = np.array([math.hypot(r["obj_x"], r["obj_y"]) for r in with_obj])
        lines.append(f"object speed px/s: median {np.median(sp):.0f}, p10 {np.percentile(sp, 10):.0f}, p90 {np.percentile(sp, 90):.0f}, max {sp.max():.0f}")
    g1 = np.array([r["gain1"] for r in rows if r["gain1"]])
    if g1.size:
        lines.append(f"focus gain of model 1: median {np.median(g1):.2f} (p10 {np.percentile(g1, 10):.2f}, p90 {np.percentile(g1, 90):.2f})")
    ev = np.array([r["events"] for r in rows], dtype=np.float64)
    for key, label in (("by_ego", "explained by the camera motion (background)"), ("by_obj", "explained by the object motion"), ("neither", "explained by neither")):
        v = np.array([r[key] for r in rows])
        lines.append(f"{label}: {100 * float((v * ev).sum() / max(ev.sum(), 1)):5.1f}% of all events")
    for tau in taus:
        v = np.array([r[f"ego_t{tau}"] for r in rows])
        lines.append(f"  background at tau={tau}: {100 * float((v * ev).sum() / max(ev.sum(), 1)):5.1f}%")
    fm = np.array([r["fit_ms"] for r in rows if r["events"]])
    if fm.size:
        lines.append(f"fit time per window: median {np.median(fm):.0f} ms (numba={'yes' if njit is not None else 'no'})")
    holes = [r for r in rows if r["max_gap_us"] > 2000]
    lines.append(f"windows with a time gap > 2 ms: {len(holes)} ({', '.join(str(r['w']) for r in holes[:20])}{'…' if len(holes) > 20 else ''})")
    lines.append(f"cross-tab (share of each existing layer explained by the camera motion / the object motion / neither):")
    with open(str(out) + "_crosstab.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["layer", "name", "events", "by_ego", "by_obj", "neither", "frac_ego", "frac_obj", "frac_neither"])
        for lid in sorted(cross):
            n_l, e, o, z = cross[lid]
            wr.writerow([lid, names.get(lid, f"layer {lid}"), n_l, e, o, z,
                         round(e / n_l, 4) if n_l else 0, round(o / n_l, 4) if n_l else 0, round(z / n_l, 4) if n_l else 0])
            lines.append(f"  {names.get(lid, f'layer {lid}'):<10} {n_l:>12,} events  camera {100*e/max(n_l,1):5.1f}%  object {100*o/max(n_l,1):5.1f}%  neither {100*z/max(n_l,1):5.1f}%")
    report = "\n".join(lines)
    print(report)
    Path(str(out) + "_report.txt").write_text(report + "\n", encoding="utf-8")

    # sidecar: BACKGROUND layer first (lowest priority), object motion-field layer after the tracks
    ids = [int(l["id"]) for l in doc["layers"]] + [0]
    bg_id, obj_id = max(ids) + 1, max(ids) + 2
    rule_id = max([int(r.get("id", 0)) for r in doc["rules"]] + [0])
    doc2 = json.loads(json.dumps(doc, ensure_ascii=False))
    doc2["layers"].insert(0, {"id": bg_id, "name": "背景（运动场）", "color": BACKGROUND_COLOR, "visible": True, "kind": "BACKGROUND"})
    doc2["layers"].append({"id": obj_id, "name": "对象（运动场）", "color": OBJECT_COLOR, "visible": True, "kind": "MOTION"})
    common = {"model": "translation2", "window_us": win, "t0_us": start - base, "fp_bits": FP_BITS,
              "polarity_aware": bool(a.polarity_aware), "source": "cmax_translation2_pc", "enabled": True}
    bg_rule = dict(common, type="motion_field", id=rule_id + 1, layer=bg_id, params=ego_params,
                   test={"contrast": "iwe_contrast", "gain": "iwe_gain"}.get(a.bg_test, "iwe_support"), threshold=a.tau,
                   badge="prior:" + (a.ego_prior if a.models == 2 else "single") + f"<={a.ego_max_speed:g}px/s")
    if a.bg_test == "contrast":
        bg_rule["contrast_radius"] = a.contrast_radius
        bg_rule["contrast_x100"] = int(round(a.contrast_kappa * 100))
    if a.bg_test == "gain":
        bg_rule["gain_x100"] = int(round(bg_gain * 100))
    obj_rule = dict(common, type="motion_field", id=rule_id + 2, layer=obj_id, params=obj_params,
                    test="iwe_gain", threshold=a.tau, gain_x100=int(round(a.gain * 100)), badge="approx")
    if a.tau_mode == "density":
        bg_rule["thresholds"] = list(taus_w)
        bg_rule["source"] = f"cmax_translation2_pc;tau=density*{a.tau_kappa:g}"
        if a.tau_density_on == "both":
            obj_rule["thresholds"] = list(taus_w)
            obj_rule["source"] = bg_rule["source"]
    # Rule order (last match wins). Default: background lowest of all, then the auto rules, the object
    # motion-field rule right after the tracks, noise and hot pixels on top. With --background-after-tracks
    # the background rule follows the tracks instead, reclaiming the scene texture a box tube swallows.
    last_track = max([i for i, r in enumerate(doc2["rules"]) if r.get("type") == "track"] + [-1])
    if a.background_after_tracks and last_track >= 0:
        doc2["rules"].insert(last_track + 1, bg_rule)
        doc2["rules"].insert(last_track + 2, obj_rule)
    else:
        doc2["rules"].insert(0, bg_rule)
        doc2["rules"].insert(last_track + 2, obj_rule)      # +1 for the background rule now in front
    Path(str(out) + "_layers.json").write_text(json.dumps(doc2, ensure_ascii=False), encoding="utf-8")
    seg2 = dict(seg)
    seg2["raw"] = raw.name
    seg2["end_us"] = start + n_win * win
    seg2["motion_field"] = {"model": "translation2", "tau": a.tau, "gain": a.gain, "models": a.models,
                            "ego_prior": a.ego_prior, "fit_csv": Path(str(out) + "_fit.csv").name}
    Path(str(out) + "_segment.json").write_text(json.dumps(seg2, ensure_ascii=False), encoding="utf-8")
    with open(str(out) + "_windows.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["w", "start_us", "input", "kept"])
        for r in rows:
            wr.writerow([r["w"], r["start_us"], r["events"], r["events"]])
    print(f"wrote {out}_fit.csv, _crosstab.csv, _report.txt, _layers.json (+_segment.json, _windows.csv)")


if __name__ == "__main__":
    main()
