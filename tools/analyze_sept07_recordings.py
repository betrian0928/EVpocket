"""Read-only EVT3/MP4 timeline audit. Spatial bins are for diagnostics, not model input."""
import json
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".dagr-runs/research-python"))
import cv2


def decoded_chunks(path, anchor):
    """Vectorized port of Evt3Decoder; preserve event order and source coordinates."""
    high = low = epoch = y = bx = bp = 0
    seen = False
    with path.open("rb") as f:
        while f.readline().strip() != b"% end":
            if f.tell() > 4096:
                raise ValueError("Missing EVT3 header terminator")
        while data := f.read(200_000):
            words = np.frombuffer(data, dtype="<u2")
            typ = words >> 12
            val = (words & 4095).astype(np.int64)
            indices = np.arange(len(words))

            def forward(mask, values, previous):
                pos = np.maximum.accumulate(np.where(mask, indices + 1, 0))
                return np.concatenate(([previous], values))[pos]

            hi_idx = np.flatnonzero(typ == 8)
            hi_values = val[hi_idx]
            if len(hi_idx):
                if not seen:
                    epoch = ((anchor - (int(hi_values[0]) << 12) + (1 << 23)) // (1 << 24)) * (1 << 24)
                    high = int(hi_values[0])
                wraps = np.cumsum(hi_values < np.concatenate(([high], hi_values[:-1])))
                hi_times = epoch + (wraps << 24) + (hi_values << 12)
                hi_full = np.zeros(len(words), dtype=np.int64)
                hi_full[hi_idx] = hi_times
                th = forward(typ == 8, hi_full, epoch + (high << 12))
                valid = indices >= (hi_idx[0] if not seen else 0)
                high = int(hi_values[-1]); epoch += int(wraps[-1]) << 24; seen = True
            else:
                th = np.full(len(words), epoch + (high << 12), dtype=np.int64)
                valid = np.full(len(words), seen)
            tl = forward(typ == 6, val, low); low = int(tl[-1])
            yy = forward(typ == 0, val & 2047, y); y = int(yy[-1])
            inc = np.cumsum(np.where(typ == 4, 12, np.where(typ == 5, 8, 0)))
            base_inc = forward(typ == 3, inc, 0)
            base = forward(typ == 3, val & 2047, bx)
            base_pol = forward(typ == 3, val >> 11, bp)
            xbase = base + inc - base_inc - np.where(typ == 4, 12, np.where(typ == 5, 8, 0))
            bx = int(base[-1] + inc[-1] - base_inc[-1]); bp = int(base_pol[-1])
            selected = np.flatnonzero(valid & ((typ == 2) | (typ == 4) | (typ == 5)))
            if not len(selected):
                continue
            kinds = typ[selected]
            payload = val[selected]
            bits = np.arange(12)
            masks = (payload[:, None] >> bits) & 1
            masks[kinds == 2] = 0; masks[kinds == 2, 0] = 1
            masks[(kinds == 5), 8:] = 0
            row, bit = np.nonzero(masks)
            src = selected[row]
            direct = typ[src] == 2
            x = np.where(direct, val[src] & 2047, xbase[src] + bit)
            p = np.where(direct, (val[src] >> 11) & 1, base_pol[src])
            yield x, yy[src], p, th[src] + tl[src]


def analyze(session):
    folder = ROOT / ".dagr-runs/user-recordings-sept07" / session
    meta = json.loads((folder / "meta.json").read_text())
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    anchor = meta["event_ts_at_start_us"]
    # 10 ms x 16 px spatial cells retain position for later common-view masking.
    grids = np.zeros((int(meta["duration_ms"] / 10) + 500, 45, 80), dtype=np.uint32)
    first = last = None
    backwards = total = invalid = 0
    snapshots = np.zeros((5, 180, 320), dtype=np.uint32)
    centers = np.linspace(2, meta["duration_ms"] / 1000 - 2, 5)
    for x, y, p, t in decoded_chunks(folder / "events.raw", anchor):
        if first is None: first = int(t[0])
        backwards += int(np.count_nonzero(np.diff(t) < 0)) + int(last is not None and t[0] < last)
        last = int(t[-1]); total += len(t)
        valid = (x < 1280) & (y < 720) & (x >= 0) & (y >= 0)
        invalid += int(np.count_nonzero(~valid))
        b = (t - anchor) // 10000
        keep = valid & (b >= 0) & (b < len(grids))
        np.add.at(grids, (b[keep], y[keep] // 16, x[keep] // 16), 1)
        for i, center in enumerate(centers):
            sel = valid & (abs(t - anchor - int(center * 1e6)) < 25000)
            np.add.at(snapshots[i], (y[sel] // 4, x[sel] // 4), 1)
    np.savez_compressed(out / "event-spatial-time-bins.npz", counts=grids, bin_us=10000, cell_px=16, anchor_us=anchor)
    cap = cv2.VideoCapture(str(folder / "rgb.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rgb_signals = []; pts = []; frames = []
    frame_id = 0
    previous = None
    while True:
        ok, bgr = cap.read()
        if not ok: break
        t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 90))
        diff = np.zeros_like(small, dtype=np.float32) if previous is None else abs(small.astype(np.float32) - previous.astype(np.float32))
        rgb_signals.append(diff); pts.append(t_ms); previous = small
        for i, center in enumerate(centers):
            if abs(t_ms - center * 1000) <= 500 / fps:
                cv2.imwrite(str(out / f"rgb-{i}.jpg"), bgr)
        frame_id += 1
    cap.release()
    np.savez_compressed(out / "rgb-motion-time-bins.npz", motion=np.array(rgb_signals), pts_ms=pts)
    for i, counts in enumerate(snapshots):
        image = (255 * np.log1p(counts) / max(1, np.log1p(counts.max()))).astype(np.uint8)
        cv2.imwrite(str(out / f"event-{i}.png"), image)
    report = {"session": session, "recording_duration_ms": meta["duration_ms"], "event_anchor_us": anchor,
              "first_event_us": first, "last_event_us": last, "raw_span_ms": (last - first) / 1000,
              "first_event_minus_anchor_ms": (first - anchor) / 1000, "decoded_events": total,
              "backward_event_timestamps": backwards, "invalid_coordinates": invalid,
              "rgb_frames": frame_id, "rgb_fps": fps, "rgb_first_pts_ms": pts[0], "rgb_last_pts_ms": pts[-1],
              "rgb_frame_interval_ms": {q: float(np.percentile(np.diff(pts), int(q))) for q in ("0", "50", "90", "100")},
              "metadata_rgb_offset_ms": meta["rgb_offset_ms"], "hardware_clock_offset_present": "clock_offset_us" in meta,
              "legacy_decoder_epoch_loss_us": (first // (1 << 24)) * (1 << 24),
              "note": "rgb_offset_ms is the difference between API invocation wall times, not measured camera exposure skew"}
    (out / "timeline-summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    for session in (sys.argv[1:] or ["20260907_175621", "20260907_175739"]): analyze(session)
