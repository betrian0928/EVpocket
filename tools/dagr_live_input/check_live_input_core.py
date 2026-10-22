# -*- coding: utf-8 -*-
"""Desktop conformance check of dagr_live_input_core.h against a float32 port of the Kotlin
reference (DagrLiveWindowBuilder / DagrLiveRoi.eventToPackedModel / EventTimestampUnwrapper).

Two independent ports of the same Kotlin code must agree bit for bit on random streams that
cover: 32-bit timestamp wrap, backward/duplicate timestamps, batch splits, window boundaries,
out-of-ROI events, all four rotations, empty windows, overflowing windows, reset (stream break /
source change). The device test (DagrLiveInputDeviceTest) then compares Kotlin vs JNI on the
phone with a fixed stream; this script is the part that runs without a phone.

    g++ -std=c++20 -O3 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -Wno-unknown-pragmas \
        -shared -fPIC -I app/src/main/cpp -o tools/dagr_live_input/libdagr_live_core.so \
        tools/dagr_live_input/core_shim.cpp
    python3 tools/dagr_live_input/check_live_input_core.py
"""
import ctypes
import os
import struct
import sys

import numpy as np

f32 = np.float32
lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libdagr_live_core.so"))
lib.dagr_live_advance.restype = ctypes.c_int32
lib.dagr_live_advance.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                                  ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                  ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.dagr_live_map.restype = ctypes.c_int32
lib.dagr_live_map.argtypes = [ctypes.c_float] * 4 + [ctypes.c_int32] * 3

WINDOW = 50_000
MASK = 0xffffffff
STATE = 11
(LAST_LOW, LAST_UNWRAPPED, START, COUNT, OVERFLOW, CAPACITY, STATUS, NEXT_START, IN_ROI, OUTSIDE, OVERFLOWED) = range(11)


def kotlin_to_int(v):
    """Kotlin Float.toInt(): NaN -> 0, saturating truncation toward zero."""
    v = float(v)
    if v != v:
        return 0
    if v >= 2147483648.0:
        return 2147483647
    if v <= -2147483648.0:
        return -2147483648
    return int(v)


def ref_map(roi, rot, x, y):
    x1, y1, x2, y2 = (f32(c) for c in roi)
    fx, fy = f32(x), f32(y)
    if fx < x1 or fx >= x2 or fy < y1 or fy >= y2:
        return -1
    with np.errstate(all="ignore"):
        u = f32(f32(fx - x1) / f32(x2 - x1))
        v = f32(f32(fy - y1) / f32(y2 - y1))
        if rot == 0:
            a, b = u, v
        elif rot == 90:
            a, b = f32(f32(1) - v), u
        elif rot == 180:
            a, b = f32(f32(1) - u), f32(f32(1) - v)
        else:
            a, b = v, f32(f32(1) - u)
        ax = min(max(kotlin_to_int(f32(a * f32(320))), 0), 319)
        by = min(max(kotlin_to_int(f32(b * f32(215))), 0), 214)
    return (ax << 8) | by


class RefUnwrapper:
    def __init__(self):
        self.last_low = None
        self.last = 0

    def unwrap(self, bits):
        low = bits & MASK
        if self.last_low is None:
            nxt = low
        else:
            delta = (low - self.last_low) & MASK
            if delta >= (1 << 31):
                return None
            nxt = self.last + delta
            if nxt > (1 << 63) - 1:
                return None
        self.last_low = low
        self.last = nxt
        return nxt


class RefBuilder:
    """Line-for-line port of DagrLiveWindowBuilder.offer (Kotlin path)."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.unwrap = RefUnwrapper()
        self.start = None
        self.count = 0
        self.overflow = False
        self.pos = np.zeros(capacity * 3, f32)
        self.pol = np.zeros(capacity, f32)
        self.windows = []
        self.rejected = 0
        self.invalid = 0
        self.in_roi = self.outside = self.overflowed = 0

    def discard(self):
        self.start = None; self.count = 0; self.overflow = False

    def offer(self, xyp, ts, roi, rot):
        for i in range(len(xyp)):
            t = self.unwrap.unwrap(int(ts[i]))
            if t is None:
                self.invalid += 1; self.discard(); continue
            if self.start is None:
                self.start = t
            begin = self.start
            if t - begin >= WINDOW:
                if self.overflow:
                    self.rejected += 1
                else:
                    self.windows.append((begin, begin + WINDOW, self.pos[:self.count * 3].copy(),
                                         self.pol[:self.count].copy()))
                begin += ((t - begin) // WINDOW) * WINDOW
                self.start = begin; self.count = 0; self.overflow = False
            packed = int(xyp[i]) & MASK
            xy = ref_map(roi, rot, packed >> 11, (packed >> 1) & 0x3ff)
            if xy < 0:
                self.outside += 1; continue
            if self.count == self.capacity:
                self.overflow = True; self.overflowed += 1; continue
            c = self.count
            self.pos[3 * c] = f32(f32(xy >> 8) / f32(320))
            self.pos[3 * c + 1] = f32(f32(xy & 255) / f32(215))
            self.pos[3 * c + 2] = f32(f32(t - begin) / f32(1_000_000))
            self.pol[c] = f32(1) if packed & 1 else f32(-1)
            self.count += 1; self.in_roi += 1


class CoreBuilder:
    """The Kotlin policy loop around the C++ advance(), exactly as DagrLiveWindowBuilder does it."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.state = np.zeros(STATE, np.int64)
        self.state[LAST_LOW] = -1; self.state[START] = -1; self.state[CAPACITY] = capacity
        self.pos = np.zeros(capacity * 3, f32)
        self.pol = np.zeros(capacity, f32)
        self.windows = []
        self.rejected = 0
        self.invalid = 0

    def discard(self):
        self.state[START] = -1; self.state[COUNT] = 0; self.state[OVERFLOW] = 0

    def offer(self, xyp, ts, roi, rot):
        xyp = np.ascontiguousarray(xyp, np.int32); ts = np.ascontiguousarray(ts, np.int32)
        i, end = 0, len(xyp)
        while i < end:
            stop = lib.dagr_live_advance(xyp.ctypes.data, ts.ctypes.data, i, end,
                                         *(float(c) for c in roi), rot,
                                         self.state.ctypes.data, self.pos.ctypes.data, self.pol.ctypes.data)
            status = int(self.state[STATUS])
            if status == 0:
                assert stop == end
                i = end
            elif status == 1:
                c = int(self.state[COUNT]); begin = int(self.state[START])
                if self.state[OVERFLOW]:
                    self.rejected += 1
                else:
                    self.windows.append((begin, begin + WINDOW, self.pos[:c * 3].copy(), self.pol[:c].copy()))
                self.state[START] = self.state[NEXT_START]; self.state[COUNT] = 0; self.state[OVERFLOW] = 0
                i = stop
            else:
                self.invalid += 1; self.discard(); i = stop + 1

    @property
    def in_roi(self): return int(self.state[IN_ROI])
    @property
    def outside(self): return int(self.state[OUTSIDE])
    @property
    def overflowed(self): return int(self.state[OVERFLOWED])


def same_windows(a, b):
    if len(a) != len(b):
        return f"window count {len(a)} vs {len(b)}"
    for k, (wa, wb) in enumerate(zip(a, b)):
        if wa[0] != wb[0] or wa[1] != wb[1]:
            return f"window {k} bounds {wa[:2]} vs {wb[:2]}"
        if wa[2].shape != wb[2].shape or wa[2].view(np.uint32).tolist() != wb[2].view(np.uint32).tolist():
            return f"window {k} positions differ"
        if wa[3].shape != wb[3].shape or wa[3].view(np.uint32).tolist() != wb[3].view(np.uint32).tolist():
            return f"window {k} polarity differ"
    return None


def packed(x, y, p):
    return ((x << 11) | (y << 1) | p) & MASK


def to_i32(v):
    return struct.unpack("<i", struct.pack("<I", v & MASK))[0]


def stream(rng, n, t0, rate_us, wrap_prob=0.0, back_prob=0.0, dup_prob=0.0, gap_prob=0.0):
    """Timestamps mostly increasing (int32 bit patterns), with optional backward/duplicate
    steps and >50 ms gaps; coordinates over the full 1280x720 sensor plus out-of-range ones."""
    t = t0
    ts, xyp = [], []
    for _ in range(n):
        r = rng.random()
        if r < back_prob:
            t_emit = t - int(rng.integers(1, 3_000_000_000))  # backward: rejected
        elif r < back_prob + dup_prob:
            t_emit = t
        else:
            if rng.random() < gap_prob:
                t += int(rng.integers(WINDOW, 4 * WINDOW))
            else:
                t += int(rng.integers(0, rate_us + 1))
            t_emit = t
        ts.append(to_i32(t_emit))
        x = int(rng.integers(0, 1300)) if rng.random() < 0.02 else int(rng.integers(0, 1280))
        y = int(rng.integers(0, 760)) if rng.random() < 0.02 else int(rng.integers(0, 720))
        xyp.append(to_i32(packed(x, y, int(rng.integers(0, 2)))))
    return np.array(xyp, np.int32), np.array(ts, np.int32)


def main():
    rng = np.random.default_rng(20260905)
    # 1. mapEvent on boxes/rotations incl. degenerate and extreme boxes
    boxes = [(0, 0, 1280, 720), (100.5, 50.25, 900.75, 700.5), (0, 0, 1, 1), (1279, 719, 1280, 720),
             (300, 300, 300, 300), (0, 0, 1e-30, 720), (-5, -5, 1285, 725), (640, 360, 640.001, 360.001)]
    checked = 0
    for box in boxes:
        for rot in (0, 90, 180, 270):
            pts = [(x, y) for x in (0, 1, 99, 100, 299, 300, 301, 639, 640, 641, 899, 900, 901, 1279, 1280, 1281)
                   for y in (0, 1, 49, 50, 51, 299, 300, 301, 359, 360, 361, 699, 700, 719, 720, 721)]
            pts += [(int(rng.integers(0, 2048)), int(rng.integers(0, 1024))) for _ in range(2000)]
            for x, y in pts:
                a = ref_map(box, rot, x, y)
                b = lib.dagr_live_map(*(float(c) for c in box), rot, x, y)
                assert a == b, (box, rot, x, y, a, b)
                checked += 1
    print(f"mapEvent: {checked} points x boxes x rotations identical ✅")

    # 2. streams through both builders, same batch splits, several ROIs/rotations/capacities
    scenarios = [
        dict(n=200_000, t0=0, rate_us=2, cap=150_000, roi=(0, 0, 1280, 720), rot=0),
        dict(n=200_000, t0=0xFFFF_0000 - 20_000, rate_us=3, cap=150_000, roi=(100.5, 50.25, 900.75, 700.5), rot=90),
        dict(n=120_000, t0=0x7FFF_F000, rate_us=1, cap=4096, roi=(0, 0, 1280, 720), rot=180, back_prob=0.001, dup_prob=0.05),
        dict(n=120_000, t0=123, rate_us=40, cap=2048, roi=(640, 360, 700, 400), rot=270, gap_prob=0.0005),
        dict(n=60_000, t0=0, rate_us=1, cap=7, roi=(0, 0, 1280, 720), rot=0, back_prob=0.01),
        dict(n=60_000, t0=0xFFFF_FF00, rate_us=25, cap=150_000, roi=(0, 0, 2, 2), rot=90, gap_prob=0.01),
    ]
    for sc in scenarios:
        xyp, ts = stream(rng, sc["n"], sc["t0"], sc["rate_us"], back_prob=sc.get("back_prob", 0),
                         dup_prob=sc.get("dup_prob", 0), gap_prob=sc.get("gap_prob", 0))
        for split in ("one", "random", "tiny"):
            ref, core = RefBuilder(sc["cap"]), CoreBuilder(sc["cap"])
            cuts = [0]
            if split == "one":
                cuts.append(len(xyp))
            elif split == "random":
                while cuts[-1] < len(xyp):
                    cuts.append(min(len(xyp), cuts[-1] + int(rng.integers(1, 30_000))))
            else:
                while cuts[-1] < len(xyp):
                    cuts.append(min(len(xyp), cuts[-1] + int(rng.integers(1, 5))))
            # a stream break in the middle: both sides reset the same way
            half = len(cuts) // 2
            for k in range(len(cuts) - 1):
                a, b = cuts[k], cuts[k + 1]
                if k == half:
                    ref.unwrap = RefUnwrapper(); ref.discard()
                    core.state[LAST_LOW] = -1; core.state[LAST_UNWRAPPED] = 0; core.discard()
                ref.offer(xyp[a:b], ts[a:b], sc["roi"], sc["rot"])
                core.offer(xyp[a:b], ts[a:b], sc["roi"], sc["rot"])
            problem = same_windows(ref.windows, core.windows)
            assert problem is None, (sc, split, problem)
            assert (ref.rejected, ref.invalid, ref.in_roi, ref.outside, ref.overflowed) == \
                   (core.rejected, core.invalid, core.in_roi, core.outside, core.overflowed), (sc, split)
            empty = sum(1 for w in ref.windows if len(w[3]) == 0)
            print(f"  n={sc['n']:6d} rot={sc['rot']:3d} cap={sc['cap']:6d} split={split:6s}: "
                  f"{len(ref.windows):5d} windows ({empty} empty), rejected {ref.rejected}, invalid {ref.invalid}, "
                  f"inRoi {ref.in_roi}, outside {ref.outside}, overflowed {ref.overflowed} ✅ identical")
    print("live input core ≡ Kotlin reference port on every scenario ✅")


if __name__ == "__main__":
    main()
