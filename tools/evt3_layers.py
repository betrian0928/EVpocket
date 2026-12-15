#!/usr/bin/env python3
"""PC-side reader for HandyEvent recordings: EVT3 RAW + `layers.json` -> events, stats, HDF5.

This is the phone's playback predicate re-implemented in numpy, so that an edit made on the
phone can be reproduced bit-for-bit on the PC and checked against it:

  * the EVT3 decoder mirrors `Evt3Decoder.kt` token for token (Y / ADDR_X / VECT_BASE_X /
    VECT_12 / VECT_8 / TIME_LOW / TIME_HIGH, 24-bit wrap tracking, no events before the first
    TIME_HIGH, vector base advancing by 12 / 8 even before the time base exists);
  * the phone's `events.idx` sidecar (written by `Evt3TimeIndex.kt`) is understood, so a
    segment can be decoded without reading the whole file;
  * `layers.json` is applied exactly as the phone's assignment pass does: rules in order, the
    last enabled matching rule wins, layer 0 is the base, visibility per layer. The stateless
    rules (box_time, pixel_set, track) are vectorised; the stateful one (noise = the quantized
    MLPF verdict, `LayerRule.Noise` / `LayerAssigner.kt`) is a sequential pass over the stream
    (numba when available) fed with one MLPF memory of events before the segment, which is the
    same warm-up the phone does after a seek, so the verdicts are identical to the phone's.
    A track keyframe may carry a pixel shape (`[t, x0, y0, x1, y1, runs]`, run lengths of
    clear / set pixels over the box); the shape of the nearer keyframe is resampled onto the
    interpolated box by nearest neighbour, as `LayerRule.Track.matches` does.
    Model `translation_grid` (2026-11-14) stores one velocity per cell of a `grid` of `cell_px`
    raw pixels per window instead (the camera field of MOTION_FIELD_V2_DESIGN.md §3.5); an event
    takes the velocity of its pixel's cell and is warped with the same formula.
    The `motion_field` rule (2026-11-07, PC reference semantics; no phone implementation yet) is
    the window-stateful rule of EVENT_STREAM_EDITING_RESEARCH.md §9.4: per window of `window_us`
    from `t0_us` it stores the camera motion `params[w]` (model `translation2`: [vx, vy] in
    px/us as fixed point with `fp_bits` fractional bits), warps every event of the window to the
    window midpoint with integer arithmetic (x' = x - ((vx * (t - tmid)) >> fp_bits)), counts the
    warped events per pixel (the IWE) and matches an event when the count at its own warped pixel
    reaches `threshold`, or the window's entry of an optional `thresholds` array ("explained by that motion"). Windows are evaluated on the events handed
    in, so a segment must be cut on the rule's window grid for exact results (cmd_frames does).

Usage:
    python tools/evt3_layers.py info  <events.raw>
    python tools/evt3_layers.py stats <events.raw> --layers layers.json [--start US --end US]
                                      [--window-us 40000] [--anchor-us US] [--csv out.csv]
    python tools/evt3_layers.py h5    <events.raw> --out events.h5 [--layers layers.json]
                                      [--start US --end US] [--keep-hidden]
    python tools/evt3_layers.py parity <prefix>
        reads <prefix>_segment.json, <prefix>_layers.json and <prefix>_windows.csv as written
        by RealRecordingHarnessTest on the phone-side code, re-decodes the same segment here
        and compares per-window input / kept counts.
    python tools/evt3_layers.py selftest [--fixtures core/build/layer-fixtures]
        checks the MLPF port against the reference vectors of MlpfEventDenoiserTest and, with
        --fixtures, the rule predicate against the (t, x, y, p, layer) points the JVM unit tests
        wrote there (TrackMaskTest), so the masked tracks agree without a recording.

Times are sensor microseconds as the phone sees them (`Evt3Decoder` keeps them monotonic across
the 24-bit wrap); rule times in layers.json are relative to `base_event_ts_us`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WRAP_US = 1 << 24
END_MARKER = b"% end\n"
CHUNK_WORDS = 1 << 24          # 32 MB of tokens per numpy pass


# ──────────────────────────────────────────────────────────────────────────
# Header and index
# ──────────────────────────────────────────────────────────────────────────

def read_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as fh:
        head = fh.read(4096)
    idx = head.find(END_MARKER)
    data_offset = idx + len(END_MARKER) if idx >= 0 else 0
    meta = {}
    for line in head[:data_offset].split(b"\n"):
        if line.startswith(b"% "):
            parts = line[2:].decode("latin1").split(" ", 1)
            meta[parts[0]] = parts[1] if len(parts) > 1 else ""
    return meta, data_offset


@dataclass
class State:
    """Decoder state before one token, as `Evt3DecoderState` stores it."""
    y: int = 0
    base_x: int = 0
    base_pol: int = 0
    th: int = 0
    tl: int = 0
    epoch: int = 0
    has_tb: bool = False


@dataclass
class Index:
    raw_length: int
    data_offset: int
    step_us: int
    first_us: int
    last_us: int
    event_count: int
    labels: np.ndarray
    offsets: np.ndarray
    state_ts: np.ndarray
    packed: np.ndarray

    def locate(self, target_us: int) -> tuple[int, State]:
        """Largest label <= target; (file offset, decoder state before that token)."""
        i = int(np.searchsorted(self.labels, target_us, side="right")) - 1
        if i < 0:
            return self.data_offset, State()
        p = int(self.packed[i])
        ts = int(self.state_ts[i])
        return int(self.offsets[i]), State(
            y=p & 0x7FF,
            base_x=(p >> 11) & 0xFFF,
            base_pol=(p >> 23) & 1,
            th=(ts >> 12) & 0xFFF,
            tl=ts & 0xFFF,
            epoch=ts - (ts & (WRAP_US - 1)),
            has_tb=bool((p >> 24) & 1),
        )


def load_index(path: Path, raw: Path) -> Index | None:
    if not path.is_file():
        return None
    with path.open("rb") as fh:
        magic, version = struct.unpack(">ii", fh.read(8))
        if magic != 0x48454958 or version != 1:
            return None
        raw_length, data_offset, step_us, first, last, count = struct.unpack(">qqqqqq", fh.read(48))
        if raw_length != raw.stat().st_size:
            return None
        (n,) = struct.unpack(">i", fh.read(4))
        entries = np.frombuffer(fh.read(n * 28), dtype=np.dtype([("label", ">i8"), ("offset", ">i8"), ("ts", ">i8"), ("packed", ">i4")]))
    return Index(raw_length, data_offset, step_us, first, last, count,
                 entries["label"].astype(np.int64), entries["offset"].astype(np.int64),
                 entries["ts"].astype(np.int64), entries["packed"].astype(np.int64))


# ──────────────────────────────────────────────────────────────────────────
# Vectorised EVT3 decode
# ──────────────────────────────────────────────────────────────────────────

def _ffill(mask: np.ndarray, values: np.ndarray, carried, ar: np.ndarray):
    """Value of the last `mask` position at or before each index; `carried` before the first."""
    last = np.maximum.accumulate(np.where(mask, ar + 1, 0))
    out = values[np.maximum(last - 1, 0)].copy()
    out[last == 0] = carried
    return out


def decode_chunk(words: np.ndarray, s: State):
    """Decode one word chunk with state `s`; returns (t, x, y, p) int64 arrays and the new state."""
    n = words.size
    ar = np.arange(n, dtype=np.int64)
    typ = (words >> 12).astype(np.uint8)
    pl = (words & 0xFFF).astype(np.int64)

    is_y, is_ax, is_b = typ == 0x0, typ == 0x2, typ == 0x3
    is_v12, is_v8, is_tl, is_th = typ == 0x4, typ == 0x5, typ == 0x6, typ == 0x8

    y_f = _ffill(is_y, pl & 0x7FF, s.y, ar)
    tl_f = _ffill(is_tl, pl, s.tl, ar)

    # TIME_HIGH with wrap tracking: a decrease (once a time base exists) adds one epoch.
    th_pos = np.flatnonzero(is_th)
    th_vals = pl[th_pos]
    if th_vals.size:
        prev = np.empty_like(th_vals)
        prev[1:] = th_vals[:-1]
        prev[0] = s.th if s.has_tb else -1
        wraps = (prev >= 0) & (th_vals < prev)
        epochs = s.epoch + np.cumsum(wraps) * WRAP_US
        th_full = np.zeros(n, dtype=np.int64)
        th_full[th_pos] = th_vals
        ep_full = np.zeros(n, dtype=np.int64)
        ep_full[th_pos] = epochs
        th_f = _ffill(is_th, th_full, s.th, ar)
        ep_f = _ffill(is_th, ep_full, s.epoch, ar)
        last_th = np.maximum.accumulate(np.where(is_th, ar + 1, 0))
        has_tb = (last_th > 0) | s.has_tb
        new_th, new_epoch, new_has_tb = int(th_vals[-1]), int(epochs[-1]), True
    else:
        th_f = np.full(n, s.th, dtype=np.int64)
        ep_f = np.full(n, s.epoch, dtype=np.int64)
        has_tb = np.full(n, s.has_tb, dtype=bool)
        new_th, new_epoch, new_has_tb = s.th, s.epoch, s.has_tb
    ts_f = ep_f + ((th_f << 12) | tl_f)

    # Vector base: value at the last VECT_BASE_X plus 12 / 8 per vector token since then.
    c12 = np.cumsum(is_v12, dtype=np.int64)
    c8 = np.cumsum(is_v8, dtype=np.int64)
    bval_f = _ffill(is_b, pl & 0x7FF, s.base_x, ar)
    bpol_f = _ffill(is_b, (pl >> 11) & 1, s.base_pol, ar)
    c12b_f = _ffill(is_b, c12, 0, ar)
    c8b_f = _ffill(is_b, c8, 0, ar)
    base_eff = bval_f + 12 * ((c12 - is_v12) - c12b_f) + 8 * ((c8 - is_v8) - c8b_f)

    new_state = State(
        y=int(y_f[-1]), base_x=int(bval_f[-1] + 12 * (c12[-1] - c12b_f[-1]) + 8 * (c8[-1] - c8b_f[-1])),
        base_pol=int(bpol_f[-1]), th=new_th, tl=int(tl_f[-1]), epoch=new_epoch, has_tb=bool(new_has_tb),
    )

    # Single-address events.
    m_ax = is_ax & has_tb
    tok_parts = [ar[m_ax]]
    bit_parts = [np.zeros(int(m_ax.sum()), dtype=np.int64)]
    x_parts = [pl[m_ax] & 0x7FF]
    p_parts = [(pl[m_ax] >> 11) & 1]

    # Vector events, bit-major; a stable sort by (token, bit) restores file order.
    m_v = (is_v12 | is_v8) & has_tb
    vec_tok = ar[m_v]
    vec_pl = pl[m_v]
    vec_is12 = is_v12[m_v]
    for bit in range(12):
        sel = ((vec_pl >> bit) & 1).astype(bool)
        if bit >= 8:
            sel &= vec_is12
        t = vec_tok[sel]
        if t.size == 0:
            continue
        tok_parts.append(t)
        bit_parts.append(np.full(t.size, bit, dtype=np.int64))
        x_parts.append(base_eff[t] + bit)
        p_parts.append(bpol_f[t])

    tok = np.concatenate(tok_parts)
    bit = np.concatenate(bit_parts)
    order = np.lexsort((bit, tok))
    tok, x, p = tok[order], np.concatenate(x_parts)[order], np.concatenate(p_parts)[order]
    return ts_f[tok], x, y_f[tok], p, new_state


def iter_events(raw: Path, offset: int, state: State | None = None, chunk_words: int | None = None):
    """Yield (t, x, y, p) chunks from byte `offset` with decoder `state` (file order); a pass decodes
    `chunk_words` tokens (module CHUNK_WORDS when None, settable at run time to bound memory)."""
    chunk_words = chunk_words or CHUNK_WORDS
    s = state or State()
    size = raw.stat().st_size
    with raw.open("rb") as fh:
        fh.seek(offset)
        pos = offset
        while pos + 1 < size:
            want = min(chunk_words * 2, (size - pos) & ~1)
            buf = fh.read(want)
            if len(buf) < 2:
                break
            words = np.frombuffer(buf[: len(buf) & ~1], dtype="<u2")
            pos += len(buf)
            t, x, y, p, s = decode_chunk(words, s)
            yield t, x, y, p


def events_between(raw: Path, start_us: int | None, end_us: int | None, index: Index | None):
    """Concatenated (t, x, y, p) with start <= t < end, seeking through the index when present."""
    offset, state = (index.locate(start_us) if (index is not None and start_us is not None) else (read_header(raw)[1], State()))
    parts = []
    for t, x, y, p in iter_events(raw, offset, state):
        keep = np.ones(t.size, dtype=bool)
        if start_us is not None:
            keep &= t >= start_us
        if end_us is not None:
            keep &= t < end_us
        if keep.any():
            parts.append((t[keep], x[keep], y[keep], p[keep]))
        if end_us is not None and t.size and t[-1] >= end_us:
            break
    if not parts:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, z
    return tuple(np.concatenate([q[i] for q in parts]) for i in range(4))


# ──────────────────────────────────────────────────────────────────────────
# MLPF verdict: the stateful rule ("noise", model mlpf_7x7_q4)
# ──────────────────────────────────────────────────────────────────────────
#
# `LayerRule.Noise` marks an event as noise when the phone's quantized MLPF (MlpfEventDenoiser.kt,
# weights from SensorsINI/dnd_hls, CERN-OHL-W-2.0) gives it a logit below the rule's threshold.
# The verdict reads the 7×7 patch of last-event ticks (µs >> 10) and polarities around the event
# and every event then updates that surface, so it is a sequential state machine over the stream:
# numba runs it at tens of Mev/s, pure Python at tens of kev/s. Nothing older than MLPF_MEMORY_US
# can influence a verdict (64 ticks of 1,024 µs plus one tick of phase), so a segment is judged
# exactly by feeding that much of the stream before it, as the phone does after a seek.

MLPF_MODEL = "mlpf_7x7_q4"
MLPF_MEMORY_US = (64 + 1) * 1024              # MlpfEventDenoiser.MEMORY_US
MLPF_NOT_JUDGED = 2 ** 31 - 1                  # events outside the sensor: never below a threshold
# The Kotlin source the phone compiles: in the shared core module since 2026-11-15, under app/ before (older checkouts).
_MLPF_WEIGHTS_KT = next(
    (p for p in (Path(__file__).resolve().parent.parent / m / "src" / "main" / "java" / "com" / "example" / "handyevent"
                 / "MlpfModelWeights.kt" for m in ("core", "app")) if p.is_file()),
    Path(__file__).resolve().parent.parent / "core" / "src" / "main" / "java" / "com" / "example" / "handyevent"
    / "MlpfModelWeights.kt")
_mlpf_weights_cache = None


def load_mlpf_weights(path: Path | None = None):
    """(dense[98, 10], hidden_bias[10], output_weight[10], output_bias), all in eighths, from the Kotlin source."""
    global _mlpf_weights_cache
    if _mlpf_weights_cache is not None and path is None:
        return _mlpf_weights_cache
    import re
    src_path = Path(path or os.environ.get("HANDYEVENT_MLPF_WEIGHTS") or _MLPF_WEIGHTS_KT)
    src = src_path.read_text(encoding="utf-8")

    def ints(name):
        m = re.search(name + r"\s*=\s*intArrayOf\(([^)]*)\)", src)
        return np.array([int(v) for v in m.group(1).split(",")], dtype=np.int64)

    hb = ints("hiddenBiasEighths")
    ow = ints("outputWeightEighths")
    ob = int(re.search(r"OUTPUT_BIAS_EIGHTHS\s*=\s*(-?\d+)", src).group(1))
    tail = src[src.index("HIDDEN_WEIGHT_NIBBLES"):]
    nibbles = "".join(re.findall(r'"([0-9a-fA-F]+)"', tail))
    if len(nibbles) != 98 * 10:
        sys.exit(f"MLPF weights: expected 980 nibbles, found {len(nibbles)} in {src_path}")
    dense = np.array([(v - 16 if v >= 8 else v) for v in (int(c, 16) for c in nibbles)], dtype=np.int64).reshape(98, 10)
    if int((dense != 0).sum()) != 589:
        sys.exit("MLPF weights: unexpected sparsity (expected 589 non-zero weights)")
    weights = (dense, hb, ow, ob)
    if path is None:
        _mlpf_weights_cache = weights
    return weights


def _mlpf_logits_impl(t, x, y, p, width, height, dense, hb, ow, ob, out):
    """Sequential MLPF over events in stream order; `out[i]` = logit in 1/128 (MlpfEventDenoiser.classifyEvent)."""
    ticks = np.full(width * height, -1, np.int64)
    pol = np.zeros(width * height, np.int8)
    acc = np.zeros(10, np.int64)
    for i in range(t.shape[0]):
        xi = x[i]
        yi = y[i]
        if xi < 0 or yi < 0 or xi >= width or yi >= height:
            out[i] = MLPF_NOT_JUDGED
            continue
        tick = (t[i] & 0xFFFFFFFF) >> 10
        cur_pol8 = 7 if p[i] == 1 else -8
        for h in range(10):
            acc[h] = hb[h] * 8
        patch = 0
        for dx in range(-3, 4):
            px = xi + dx
            for dy in range(-3, 4):
                py = yi + dy
                age8 = 0
                pol8 = 0
                if px >= 0 and py >= 0 and px < width and py < height:
                    si = py * width + px
                    prev = ticks[si]
                    delta = tick - prev
                    recent = prev >= 0 and delta >= 0 and delta < 64
                    if recent:
                        # quantized_bits(4, 0): round (64 - delta) * 8 / 64 half to even, clip to 0..7
                        num = (64 - delta) * 8
                        q = num // 64
                        r2 = (num % 64) * 2
                        if r2 > 64 or (r2 == 64 and (q & 1) == 1):
                            q += 1
                        age8 = q if q < 7 else 7
                        if patch == 24:
                            pol8 = cur_pol8
                        elif pol[si] > 0:
                            pol8 = 7
                        elif pol[si] < 0:
                            pol8 = -8
                    elif patch == 24:
                        pol8 = cur_pol8
                if age8 != 0:
                    for h in range(10):
                        acc[h] += age8 * dense[patch, h]
                if pol8 != 0:
                    for h in range(10):
                        acc[h] += pol8 * dense[49 + patch, h]
                patch += 1
        logit = ob * 16
        for h in range(10):
            a = acc[h]
            if a <= 0:
                h16 = 0
            else:
                # quantized_relu(4, 0): sixteenths, round half to even, clip to 15
                q = a // 4
                r2 = (a % 4) * 2
                if r2 > 4 or (r2 == 4 and (q & 1) == 1):
                    q += 1
                h16 = q if q < 15 else 15
            logit += h16 * ow[h]
        out[i] = logit
        si = yi * width + xi
        ticks[si] = tick
        pol[si] = 1 if p[i] == 1 else -1


try:
    from numba import njit as _njit
    _mlpf_logits_fast = _njit(cache=True, nogil=True)(_mlpf_logits_impl)
except Exception:          # numba missing or unusable: pure Python, correct but slow
    _mlpf_logits_fast = None


BAF_MODEL = "baf"


def _baf_support_impl(t, x, y, width, height, radius, dt, out):
    """Sequential background-activity filter over events in stream order on the MLPF's tick surface:
    `out[i]` = neighbours within `radius` (centre excluded) that fired at most `dt` ticks (1,024 us)
    earlier; −1 for an event outside the sensor (MlpfEventDenoiser.neighbourSupport)."""
    ticks = np.full(width * height, -1, np.int64)
    for i in range(t.shape[0]):
        xi = x[i]
        yi = y[i]
        if xi < 0 or yi < 0 or xi >= width or yi >= height:
            out[i] = -1
            continue
        tick = (t[i] & 0xFFFFFFFF) >> 10
        n = 0
        for dy in range(-radius, radius + 1):
            py = yi + dy
            if py < 0 or py >= height:
                continue
            for dx in range(-radius, radius + 1):
                if dx == 0 and dy == 0:
                    continue
                px = xi + dx
                if px < 0 or px >= width:
                    continue
                prev = ticks[py * width + px]
                if prev >= 0:
                    delta = tick - prev
                    if delta >= 0 and delta <= dt:
                        n += 1
        out[i] = n
        ticks[yi * width + xi] = tick


try:
    from numba import njit as _njit2
    _baf_support_fast = _njit2(cache=True, nogil=True)(_baf_support_impl)
except Exception:
    _baf_support_fast = None


def baf_support(t, x, y, width, height, radius=1, dt=8) -> np.ndarray:
    """BAF support per event (int64), the surface starting empty at the first event given."""
    out = np.empty(t.size, dtype=np.int64)
    if t.size == 0:
        return out
    fn = _baf_support_fast or _baf_support_impl
    fn(np.ascontiguousarray(t, dtype=np.int64), np.ascontiguousarray(x, dtype=np.int64),
       np.ascontiguousarray(y, dtype=np.int64), int(width), int(height), int(radius), int(dt), out)
    return out


def mlpf_logits(t, x, y, p, width, height, weights=None) -> np.ndarray:
    """Logit per event (int64), the surface starting empty at the first event given."""
    dense, hb, ow, ob = weights or load_mlpf_weights()
    out = np.empty(t.size, dtype=np.int64)
    if t.size == 0:
        return out
    fn = _mlpf_logits_fast or _mlpf_logits_impl
    if _mlpf_logits_fast is None and t.size > 200_000:
        print("warning: numba not available, the MLPF verdict runs in pure Python (slow)", file=sys.stderr)
    fn(t.astype(np.int64), x.astype(np.int64), y.astype(np.int64), p.astype(np.int64),
       int(width), int(height), dense, hb, ow, int(ob), out)
    return out


def mlpf_logit_of_features(features98, weights=None) -> int:
    """The dense model on one quantized feature vector (MlpfEventDenoiser.classifyQuantizedFeatures)."""
    dense, hb, ow, ob = weights or load_mlpf_weights()
    acc = hb * 8 + np.asarray(features98, dtype=np.int64) @ dense
    q = acc // 4
    r2 = (acc % 4) * 2
    q = q + ((r2 > 4) | ((r2 == 4) & (q % 2 == 1)))
    h16 = np.where(acc <= 0, 0, np.minimum(q, 15))
    return int(ob * 16 + (h16 * ow).sum())


def sensor_geometry(meta: dict) -> tuple[int, int]:
    """`% geometry WxH` from the RAW header, IMX636 by default."""
    g = meta.get("geometry", "")
    try:
        w, h = g.lower().split("x")
        return int(w), int(h)
    except ValueError:
        return 1280, 720


# ──────────────────────────────────────────────────────────────────────────
# layers.json
# ──────────────────────────────────────────────────────────────────────────

def mask_from_runs(runs, width: int, height: int) -> np.ndarray:
    """A keyframe's pixel shape from its run lengths (clear, set, clear, …, row-major) as a (height, width) bool array."""
    runs = np.asarray(runs, dtype=np.int64)
    if runs.sum() != width * height or (runs < 0).any():
        raise ValueError(f"mask runs cover {int(runs.sum())} pixels, the box has {width * height}")
    values = (np.arange(runs.size) % 2) == 1
    return np.repeat(values, runs).reshape(height, width)


MOTION_FIELD_MODELS = ("translation2", "translation_grid")


def motion_field_support(dt, x, y, p, vx_fp, vy_fp, fp_bits: int, width: int, height: int,
                         polarity_aware: bool = False) -> np.ndarray:
    """IWE support per event of ONE window: dt = t - tmid (us, signed), vx_fp / vy_fp the window's
    motion in px/us * 2**fp_bits (ints, or one int per event for a velocity grid). Warped pixel
    x' = x - ((vx_fp * dt) >> fp_bits) (arithmetic shift = floor, as Kotlin `shr` on Long); events
    warped outside the sensor get support 0."""
    dt = np.asarray(dt, dtype=np.int64)
    xw = np.asarray(x, dtype=np.int64) - ((np.asarray(vx_fp, dtype=np.int64) * dt) >> fp_bits)
    yw = np.asarray(y, dtype=np.int64) - ((np.asarray(vy_fp, dtype=np.int64) * dt) >> fp_bits)
    ok = (xw >= 0) & (xw < width) & (yw >= 0) & (yw < height)
    key = yw[ok] * width + xw[ok]
    bins = width * height
    if polarity_aware:
        key = key + (np.asarray(p, dtype=np.int64)[ok] != 0) * bins
        bins *= 2
    iwe = np.bincount(key, minlength=bins)
    support = np.zeros(dt.size, dtype=np.int64)
    support[ok] = iwe[key]
    return support


def motion_field_contrast(dt, x, y, p, vx_fp, vy_fp, fp_bits: int, width: int, height: int,
                          polarity_aware: bool, radius: int):
    """(support, box_sum, box_area) per event of ONE window: support as motion_field_support; box_sum = the
    counts image summed over the (2r+1)^2 box around the warped pixel, clipped at the sensor border (same
    polarity plane when polarity-aware), box_area = the clipped box's pixel count. Off-sensor events: 0, 0, 1."""
    dt = np.asarray(dt, dtype=np.int64)
    xw = np.asarray(x, dtype=np.int64) - ((np.asarray(vx_fp, dtype=np.int64) * dt) >> fp_bits)
    yw = np.asarray(y, dtype=np.int64) - ((np.asarray(vy_fp, dtype=np.int64) * dt) >> fp_bits)
    ok = (xw >= 0) & (xw < width) & (yw >= 0) & (yw < height)
    planes = 2 if polarity_aware else 1
    plane = (np.asarray(p, dtype=np.int64) != 0).astype(np.int64) if polarity_aware else np.zeros(dt.size, dtype=np.int64)
    key = plane[ok] * (width * height) + yw[ok] * width + xw[ok]
    iwe = np.bincount(key, minlength=planes * width * height).reshape(planes, height, width)
    ii = np.zeros((planes, height + 1, width + 1), dtype=np.int64)
    ii[:, 1:, 1:] = iwe.cumsum(1).cumsum(2)
    support = np.zeros(dt.size, dtype=np.int64)
    box_sum = np.zeros(dt.size, dtype=np.int64)
    box_area = np.ones(dt.size, dtype=np.int64)
    support[ok] = iwe.reshape(-1)[key]
    y0 = np.clip(yw[ok] - radius, 0, height); y1 = np.clip(yw[ok] + radius + 1, 0, height)
    x0 = np.clip(xw[ok] - radius, 0, width); x1 = np.clip(xw[ok] + radius + 1, 0, width)
    pl = plane[ok]
    box_sum[ok] = ii[pl, y1, x1] - ii[pl, y0, x1] - ii[pl, y1, x0] + ii[pl, y0, x0]
    box_area[ok] = (y1 - y0) * (x1 - x0)
    return support, box_sum, box_area


def motion_field_matches(trel, x, y, p, r: dict, width: int, height: int):
    """Mask of events explained by a `motion_field` rule, or None when the rule is not understood
    (unknown model / test: skipped on load, like an unknown rule type)."""
    test = r.get("test", "iwe_support")
    if r.get("model") not in MOTION_FIELD_MODELS or test not in ("iwe_support", "iwe_gain", "iwe_contrast"):
        return None
    radius = int(r.get("contrast_radius", 4))
    contrast = int(r.get("contrast_x100", 150))
    raw_params = list(r.get("params", []))          # an entry may be null: no motion in that window
    if r.get("model") == "translation_grid":
        # one [vx, vy] per cell of `cell_px` raw pixels, cells row-major; an event takes its cell's
        # velocity, cx = min(x // cell_px, cols - 1) (LayerRule.MotionField.velIndex)
        cols, rows = (int(v) for v in r["grid"])
        cell_px = int(r["cell_px"])
        if cols <= 0 or rows <= 0 or cell_px <= 0:
            return None
        if any(prm is not None and len(prm) != 2 * cols * rows for prm in raw_params):
            return None
    else:
        cols = rows = cell_px = 0
    win, t0 = int(r["window_us"]), int(r.get("t0_us", 0))
    bits, tau = int(r.get("fp_bits", 24)), int(r.get("threshold", 2))
    gain = int(r.get("gain_x100", 100))
    pol = bool(r.get("polarity_aware", False))
    taus = r.get("thresholds")                     # optional per-window thresholds, null = the rule's
    out = np.zeros(trel.size, dtype=bool)
    if not raw_params or win <= 0:
        return out
    w = (trel - t0) // win
    inside = (trel >= t0) & (w < len(raw_params))
    idx_all = np.flatnonzero(inside)
    if idx_all.size == 0:
        return out
    # Group the events by window with one stable sort (stream order kept inside a window), so a
    # segment of many windows costs O(N log N) once rather than O(N) per window.
    order = np.argsort(w[idx_all], kind="stable")
    idx_sorted = idx_all[order]
    w_sorted = w[idx_sorted]
    bounds = np.flatnonzero(np.diff(w_sorted)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [w_sorted.size]))
    for s0, e0 in zip(starts, ends):
        wi = int(w_sorted[s0])
        prm = raw_params[wi]
        if prm is None:
            continue
        sel = idx_sorted[s0:e0]
        tmid = t0 + wi * win + win // 2
        if cols:
            v = np.asarray(prm, dtype=np.int64).reshape(-1, 2)
            k = (np.minimum(y[sel] // cell_px, rows - 1) * cols + np.minimum(x[sel] // cell_px, cols - 1)).astype(np.int64)
            vx, vy = v[k, 0], v[k, 1]
        else:
            vx, vy = int(prm[0]), int(prm[1])
        if test == "iwe_contrast":
            support, box_sum, box_area = motion_field_contrast(trel[sel] - tmid, x[sel], y[sel], p[sel],
                                                               vx, vy, bits, width, height, pol, radius)
        else:
            support = motion_field_support(trel[sel] - tmid, x[sel], y[sel], p[sel],
                                           vx, vy, bits, width, height, pol)
        tau_w = tau if (taus is None or wi >= len(taus) or taus[wi] is None) else int(taus[wi])
        hit = support >= tau_w
        if test == "iwe_contrast":
            # thin structure in the counts image: the pixel stands above its neighbourhood's mean
            hit &= support * box_area * 100 >= contrast * box_sum
        if test == "iwe_gain":
            # also sharper than no motion: support * 100 >= gain_x100 * support under zero velocity
            static = motion_field_support(trel[sel] - tmid, x[sel], y[sel], p[sel], 0, 0, bits, width, height, pol)
            hit &= support * 100 >= gain * static
        out[sel] = hit
    return out


@dataclass
class Layers:
    base_us: int
    base_visible: bool
    visible: dict          # layer id -> bool
    rules: list            # dicts, in file order

    @staticmethod
    def load(path: Path) -> "Layers":
        doc = json.loads(path.read_text(encoding="utf-8"))
        visible = {int(l["id"]): bool(l.get("visible", True)) for l in doc.get("layers", [])}
        return Layers(int(doc.get("base_event_ts_us", 0)), bool(doc.get("base_visible", True)), visible, list(doc.get("rules", [])))

    @property
    def stateful(self) -> bool:
        return any(r.get("enabled", True) and r.get("type") == "noise" and r.get("model") in (MLPF_MODEL, BAF_MODEL) for r in self.rules)

    @property
    def warm_up_us(self) -> int:
        """Stream to feed before a segment so stateful verdicts are exact (0 for a stateless set)."""
        return MLPF_MEMORY_US if self.stateful else 0

    def layer_of(self, t, x, y, p, width: int = 1280, height: int = 720) -> np.ndarray:
        """Layer id per event: rules in order, the last enabled matching rule wins (LayerAssigner.assign)."""
        trel = t - self.base_us
        layer = np.zeros(t.size, dtype=np.int64)
        logits = None
        for r in self.rules:
            if not r.get("enabled", True):
                continue
            kind = r.get("type")
            if kind == "noise":
                model = r.get("model")
                if model == BAF_MODEL:
                    sup = baf_support(t, x, y, width, height, int(r.get("radius", 1)), int(r.get("dt_ticks", 8)))
                    m = (sup >= 0) & (sup < int(r.get("min_support", 1))) & (trel >= int(r.get("t0_us", 0)))
                elif model == MLPF_MODEL:
                    if logits is None:
                        logits = mlpf_logits(t, x, y, p, width, height)
                    m = (logits < int(r.get("threshold_logit128", 0))) & (trel >= int(r.get("t0_us", 0)))
                else:
                    continue                      # unknown model: skipped on load, as the phone does
                if r.get("t1_us") is not None:
                    m &= trel < int(r["t1_us"])
            elif kind == "box_time":
                m = ((x >= r["x0"]) & (x < r["x1"]) & (y >= r["y0"]) & (y < r["y1"])
                     & (trel >= r["t0_us"]) & (trel < r["t1_us"]))
                if r.get("polarity") is not None:
                    m &= p == int(r["polarity"])
            elif kind == "pixel_set":
                cell, cols, rows = int(r["cell"]), int(r["cols"]), int(r["rows"])
                lut = np.zeros(cols * rows, dtype=bool)
                cells = np.asarray(r.get("cells", []), dtype=np.int64)
                lut[cells[(cells >= 0) & (cells < cols * rows)]] = True
                cx, cy = x // cell, y // cell
                inside = (cx < cols) & (cy < rows)
                m = np.zeros(t.size, dtype=bool)
                m[inside] = lut[cy[inside] * cols + cx[inside]]
                m &= (trel >= r["t0_us"]) & (trel < r["t1_us"])
                if r.get("polarity") is not None:
                    m &= p == int(r["polarity"])
            elif kind == "track":
                # A key is [t, x0, y0, x1, y1] or, with a pixel shape, [t, x0, y0, x1, y1, runs].
                keys = np.asarray([k[:5] for k in r["keys"]], dtype=np.int64).reshape(-1, 5)
                masks = [mask_from_runs(k[5], k[3] - k[1], k[4] - k[2]) if len(k) > 5 and k[5] is not None else None
                         for k in r["keys"]]
                kt = keys[:, 0]
                hold = int(r.get("hold_us", 40000))
                lead = int(r.get("lead_us", 0))
                m = (trel >= kt[0] - lead) & (trel < kt[-1] + hold)
                if not m.any():
                    continue
                tt = trel[m]
                # Segment = last keyframe at or before t (the first one before it); integer
                # interpolation with floor division, exactly as LayerRule.Track does; before the
                # first keyframe and after the last the box holds.
                seg = np.searchsorted(kt, tt, side="right") - 1
                before = seg < 0
                seg = np.maximum(seg, 0)
                nxt = np.minimum(seg + 1, len(kt) - 1)
                a = keys[seg]
                b = keys[nxt]
                den = np.where(nxt > seg, kt[nxt] - kt[seg], 1)
                num = np.where(before, 0, tt - kt[seg])
                def edge(i):
                    return a[:, i] + ((b[:, i] - a[:, i]) * num) // den
                x0, y0, x1, y1 = edge(1), edge(2), edge(3), edge(4)
                xs, ys = x[m], y[m]
                hit = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
                if any(mk is not None for mk in masks):
                    # The shape of the nearer keyframe (ties to the later), resampled onto the
                    # interpolated box by nearest neighbour: mx = (x - x0) * mw // (x1 - x0).
                    use_b = (nxt > seg) & ~before & (num >= den - num)
                    which = np.where(use_b, nxt, seg)
                    for ki, mk in enumerate(masks):
                        if mk is None:
                            continue
                        sel = hit & (which == ki)
                        if not sel.any():
                            continue
                        mh, mw = mk.shape
                        mx = (xs[sel] - x0[sel]) * mw // (x1[sel] - x0[sel])
                        my = (ys[sel] - y0[sel]) * mh // (y1[sel] - y0[sel])
                        hit[np.flatnonzero(sel)] = mk[my, mx]
                mm = np.zeros(t.size, dtype=bool)
                mm[np.flatnonzero(m)[hit]] = True
                m = mm
            elif kind == "motion_field":
                m = motion_field_matches(trel, x, y, p, r, width, height)
                if m is None:
                    continue
            else:
                continue
            layer[m] = int(r["layer"])
        return layer

    def is_visible(self, layer: np.ndarray) -> np.ndarray:
        out = np.full(layer.size, self.base_visible, dtype=bool)
        for lid, vis in self.visible.items():
            out[layer == lid] = vis
        unknown = (layer != 0) & ~np.isin(layer, list(self.visible.keys()))
        out[unknown] = True            # LayerSet.isLayerVisible: an unknown layer id counts as visible
        return out


# ──────────────────────────────────────────────────────────────────────────
# Commands
# ──────────────────────────────────────────────────────────────────────────

def cmd_info(args):
    raw = Path(args.raw)
    meta, off = read_header(raw)
    print(f"{raw}  {raw.stat().st_size:,} bytes, data at {off}")
    for k, v in meta.items():
        print(f"  % {k} {v}")
    idx = load_index(raw.with_suffix(".idx"), raw)
    if idx:
        print(f"  index: {idx.event_count:,} events, {(idx.last_us - idx.first_us) / 1e6:.2f} s, {idx.labels.size} entries, step {idx.step_us} us")
    else:
        print("  index: none (run the phone or RealRecordingHarnessTest to create <name>.idx)")


def assign_between(raw: Path, start_us, end_us, index, layers: Layers | None, width: int, height: int):
    """(t, x, y, p, layer) for start <= t < end; a stateful set is warmed up from start - warm_up_us."""
    warm = layers.warm_up_us if (layers is not None and start_us is not None) else 0
    t, x, y, p = events_between(raw, None if start_us is None else start_us - warm, end_us, index)
    layer = layers.layer_of(t, x, y, p, width, height) if layers is not None else np.zeros(t.size, dtype=np.int64)
    if warm:
        keep = t >= start_us
        t, x, y, p, layer = t[keep], x[keep], y[keep], p[keep], layer[keep]
    return t, x, y, p, layer


def cmd_stats(args):
    raw = Path(args.raw)
    idx = load_index(raw.with_suffix(".idx"), raw)
    layers = Layers.load(Path(args.layers)) if args.layers else None
    width, height = sensor_geometry(read_header(raw)[0])
    t0 = time.time()
    t, x, y, p, layer = assign_between(raw, args.start, args.end, idx, layers, width, height)
    print(f"decoded and assigned {t.size:,} events in {time.time() - t0:.1f} s"
          + (f" (warm-up {layers.warm_up_us} us for the stateful rule)" if layers and layers.stateful else ""))
    if t.size == 0:
        return
    anchor = args.anchor if args.anchor is not None else (args.start if args.start is not None else int(t[0]))
    w = (t - anchor) // args.window_us
    kept = layers.is_visible(layer) if layers else np.ones(t.size, dtype=bool)
    print(f"kept {int(kept.sum()):,} / {t.size:,} ({100.0 * kept.sum() / t.size:.2f}%)")
    if layers:
        ids, counts = np.unique(layer, return_counts=True)
        print("per layer: " + ", ".join(f"{int(i)}: {int(c):,}" for i, c in zip(ids, counts)))
    if args.csv:
        ws, counts = np.unique(w, return_counts=True)
        kept_counts = np.bincount((w - ws.min()).astype(np.int64), weights=kept.astype(np.int64))
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["w", "start_us", "input", "kept"])
            for wi, c in zip(ws, counts):
                wr.writerow([int(wi), int(anchor + wi * args.window_us), int(c), int(kept_counts[wi - ws.min()])])
        print(f"wrote {args.csv}")


def cmd_h5(args):
    import h5py
    raw = Path(args.raw)
    idx = load_index(raw.with_suffix(".idx"), raw)
    meta, _ = read_header(raw)
    width, height = sensor_geometry(meta)
    layers = Layers.load(Path(args.layers)) if args.layers else None
    t, x, y, p, layer = assign_between(raw, args.start, args.end, idx, layers, width, height)
    if layers is None:
        layer = None
    elif not args.keep_hidden:
        keep = layers.is_visible(layer)
        t, x, y, p, layer = t[keep], x[keep], y[keep], p[keep], layer[keep]
    with h5py.File(args.out, "w") as h5:
        g = h5.create_group("events")
        g.create_dataset("t", data=t.astype(np.int64), compression="gzip")
        g.create_dataset("x", data=x.astype(np.uint16), compression="gzip")
        g.create_dataset("y", data=y.astype(np.uint16), compression="gzip")
        g.create_dataset("p", data=p.astype(np.uint8), compression="gzip")
        if layer is not None:
            g.create_dataset("layer", data=layer.astype(np.int16), compression="gzip")
        h5.attrs["source"] = str(raw.name)
        h5.attrs["geometry"] = meta.get("geometry", "")
        h5.attrs["time_unit"] = "us"
        if args.layers:
            h5.attrs["layers_json"] = Path(args.layers).read_text(encoding="utf-8")
    print(f"wrote {args.out}: {t.size:,} events")


def cmd_parity(args):
    prefix = args.prefix
    seg = json.loads(Path(prefix + "_segment.json").read_text(encoding="utf-8"))
    layers = Layers.load(Path(prefix + "_layers.json"))
    phone = {}
    with open(prefix + "_windows.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            phone[int(row["w"])] = (int(row["input"]), int(row["kept"]))
    raw = Path(args.raw) if args.raw else Path(prefix).parent / seg["raw"]
    if not raw.is_file():
        sys.exit(f"RAW not found: {raw} (pass --raw)")
    idx = load_index(raw.with_suffix(".idx"), raw)
    start, end, win = int(seg["start_us"]), int(seg["end_us"]), int(seg["window_us"])
    width, height = sensor_geometry(read_header(raw)[0])
    phone_warm = int(seg.get("warm_up_us", 0))
    if phone_warm != layers.warm_up_us:
        print(f"note: phone warmed up {phone_warm} us, this tool {layers.warm_up_us} us (from the rules)")
    if getattr(args, "decode_chunk_words", None):
        global CHUNK_WORDS
        CHUNK_WORDS = int(args.decode_chunk_words)
    # Window-aligned chunks of the segment, each decoded with its own warm-up: bounds the memory and
    # keeps every motion-field window whole (the rules' grid starts at the segment start).
    chunk = max(1, int(getattr(args, "chunk_windows", 10) or 10))
    n_w = int(-(-(end - start) // win))
    inp = np.zeros(n_w, dtype=np.int64)
    kp = np.zeros(n_w, dtype=np.int64)
    total = 0
    t0 = time.time()
    for c0 in range(0, n_w, chunk):
        cs = start + c0 * win
        ce = min(end, start + (c0 + chunk) * win)
        t, x, y, p, layer = assign_between(raw, cs, ce, idx, layers, width, height)
        if t.size == 0:
            continue
        total += t.size
        kept = layers.is_visible(layer)
        w = ((t - start) // win).astype(np.int64)
        inp += np.bincount(w, minlength=n_w)[:n_w]
        kp += np.bincount(w, weights=kept, minlength=n_w)[:n_w].astype(np.int64)
        del t, x, y, p, layer, kept, w
    print(f"PC decode + assignment: {total:,} events in [{start}, {end}) in {time.time() - t0:.1f} s"
          f" (phone: {seg['input']:,}; warm-up {layers.warm_up_us} us; {chunk} windows per pass)")
    mismatches = 0
    for wi in sorted(set(phone) | set(np.flatnonzero(inp).tolist())):
        pi, pk = phone.get(wi, (0, 0))
        ci, ck = (int(inp[wi]), int(kp[wi])) if wi < n_w else (0, 0)
        if (pi, pk) != (ci, ck):
            mismatches += 1
            if mismatches <= 10:
                print(f"  window {wi}: phone input/kept {pi}/{pk}  pc {ci}/{ck}")
    total_ok = (int(inp.sum()) == int(seg["input"])) and (int(kp.sum()) == int(seg["kept"]))
    print(f"windows compared: {len(phone)}   mismatching: {mismatches}   totals {'match' if total_ok else 'DIFFER'} "
          f"(pc input {int(inp.sum()):,} kept {int(kp.sum()):,}; phone input {seg['input']:,} kept {seg['kept']:,})")
    sys.exit(0 if (mismatches == 0 and total_ok) else 1)


def cmd_selftest(args):
    """The MLPF port against MlpfEventDenoiserTest's reference vectors, as features and as a stream."""
    weights = load_mlpf_weights()
    checks = []
    zero = np.zeros(98, dtype=np.int64)
    checks.append(("zero input", mlpf_logit_of_features(zero, weights), -282))
    all_on = np.zeros(98, dtype=np.int64)
    all_on[:49] = 7
    all_on[49 + 24] = 7
    checks.append(("all ages 7, centre on", mlpf_logit_of_features(all_on, weights), 358))
    centre_off = np.zeros(98, dtype=np.int64)
    centre_off[49 + 24] = -8
    checks.append(("centre off", mlpf_logit_of_features(centre_off, weights), -197))
    # The stream kernel against the dense model on the feature vector the surface implies: a 7×7
    # patch of ON events at tick 9, its centre again at tick 10 (every age 7, every polarity on,
    # centre on), then an isolated OFF event (centre off only, the third reference vector).
    xs, ys, ps, ts = [], [], [], []
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            xs.append(200 + dx); ys.append(200 + dy); ps.append(1); ts.append(10_000)
    xs.append(200); ys.append(200); ps.append(1); ts.append(10_500)
    xs.append(600); ys.append(400); ps.append(0); ts.append(20_000)
    logits = mlpf_logits(np.array(ts), np.array(xs), np.array(ys), np.array(ps), 1280, 720, weights)
    all_seven = mlpf_logit_of_features(np.full(98, 7, dtype=np.int64), weights)
    checks.append(("stream: centre with its patch recent", int(logits[49]), all_seven))
    checks.append(("stream: isolated OFF event", int(logits[50]), -197))
    checks.append(("stream: supported event is signal", int(logits[49] >= 0), 1))
    ok = True
    for name, got, want in checks:
        flag = "ok " if got == want else "BAD"
        ok &= got == want
        print(f"  {flag} {name}: {got} (expected {want})")
    print("numba:", "yes" if _mlpf_logits_fast is not None else "no (pure Python)")
    if args.fixtures:
        ok &= check_fixtures(Path(args.fixtures))
    sys.exit(0 if ok else 1)


def check_fixtures(folder: Path) -> bool:
    """Every `<name>_layers.json` + `<name>_points.csv` pair: our layer_of against the JVM's answers."""
    pairs = sorted(folder.glob("*_layers.json"))
    if not pairs:
        print(f"  no fixtures in {folder} (run the JVM unit tests first)")
        return False
    ok = True
    for lp in pairs:
        pp = Path(str(lp)[:-len("_layers.json")] + "_points.csv")
        if not pp.is_file():
            continue
        layers = Layers.load(lp)
        rows = np.loadtxt(pp, delimiter=",", skiprows=1, dtype=np.int64).reshape(-1, 5)
        got = layers.layer_of(rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3])
        bad = int((got != rows[:, 4]).sum())
        ok &= bad == 0
        print(f"  {'ok ' if bad == 0 else 'BAD'} {lp.name}: {rows.shape[0]} points, {bad} disagree")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest"); s.add_argument("--fixtures"); s.set_defaults(fn=cmd_selftest)
    s = sub.add_parser("info"); s.add_argument("raw"); s.set_defaults(fn=cmd_info)
    s = sub.add_parser("stats"); s.add_argument("raw"); s.add_argument("--layers"); s.add_argument("--start", type=int); s.add_argument("--end", type=int)
    s.add_argument("--window-us", type=int, default=40000); s.add_argument("--anchor-us", dest="anchor", type=int); s.add_argument("--csv"); s.set_defaults(fn=cmd_stats)
    s = sub.add_parser("h5"); s.add_argument("raw"); s.add_argument("--out", required=True); s.add_argument("--layers"); s.add_argument("--start", type=int)
    s.add_argument("--end", type=int); s.add_argument("--keep-hidden", action="store_true"); s.set_defaults(fn=cmd_h5)
    s = sub.add_parser("parity"); s.add_argument("prefix"); s.add_argument("--raw")
    s.add_argument("--chunk-windows", type=int, default=10, help="windows decoded per pass (memory bound)")
    s.add_argument("--decode-chunk-words", type=int, default=1 << 22, help="EVT3 tokens per decoder pass")
    s.set_defaults(fn=cmd_parity)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
