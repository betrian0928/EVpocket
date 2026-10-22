# -*- coding: utf-8 -*-
"""Desktop conformance check of dagr_image_sampling_core.h.

1. sampleInto() (channel-last, strided direct write) must be BIT-IDENTICAL to sampleReference()
   (the shipped loop that the phone verified bit-for-bit against the Kotlin reference), on random
   shapes, on borders/out-of-range/degenerate axes, and on the real 114,696-node window.
2. Both must match torch's grid_sample golden (aecv_audit/golden_image_feat) within the same
   normalized tolerance the device tests use (max_abs_diff / max(1, max_abs(ref)) < 1e-4).
3. A -mavx2 build of the same code must give the same bits (vectorization is layout-only).

    for v in "" "-mavx2"; do g++ -std=c++20 -O3 $v -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
        -Wno-unknown-pragmas -shared -fPIC -I app/src/main/cpp \
        -o tools/dagr_image_sampling/libdagr_image_core${v:+_avx2}.so tools/dagr_image_sampling/shim.cpp; done
    DAGR_IMAGE_GOLDEN=/path/to/aecv_audit/golden_image_feat python3 tools/dagr_image_sampling/check_image_sampling_core.py

The golden is produced by aegnn-master/paf/export_image_feat_maps.py (official dagr_s_50, DSEC
zurich_city_13_b index 40, 50 ms window, 114,696 nodes).
"""
import ctypes
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
f32 = np.float32


def load(name):
    lib = ctypes.CDLL(os.path.join(HERE, name))
    lib.dagr_sample_reference.restype = None
    lib.dagr_sample_reference.argtypes = [ctypes.c_int32] * 5 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p]
    lib.dagr_sample_into.restype = None
    lib.dagr_sample_into.argtypes = [ctypes.c_int32] * 5 + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
                                     ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
    return lib


def reference(lib, feat, C, H, W, pos, mh=215, mw=320):
    n = len(pos) // 3
    out = np.zeros(n * C, f32)
    lib.dagr_sample_reference(C, H, W, mh, mw, feat.ctypes.data, pos.ctypes.data, n, out.ctypes.data)
    return out.reshape(n, C)


def into(lib, feat, C, H, W, pos, event=None, ev_ch=0, offset=None, stride=None, mh=215, mw=320, poison=True):
    n = len(pos) // 3
    if offset is None:
        offset = ev_ch
    if stride is None:
        stride = offset + C
    out = np.full(n * stride, np.nan if poison else 0, f32)   # dirty buffer: every owned cell must be written
    lib.dagr_sample_into(C, H, W, mh, mw, feat.ctypes.data, pos.ctypes.data, n,
                         event.ctypes.data if event is not None else None, ev_ch, out.ctypes.data, stride, offset)
    return out.reshape(n, stride)


def bits_equal(a, b):
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def main():
    lib = load("libdagr_image_core.so")
    avx = load("libdagr_image_core_avx2.so")
    rng = np.random.default_rng(0xDA61)
    # 1. random shapes incl. N = 0/1/tails, channels 1..65, positions inside/outside/at borders
    shapes = [(1, 1, 1), (3, 1, 7), (5, 9, 1), (7, 2, 2), (17, 7, 11), (16, 108, 160), (64, 54, 80), (65, 3, 5)]
    counts = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 1000]
    checked = 0
    for C, H, W in shapes:
        feat = ((rng.random(C * H * W, dtype=np.float32) - 0.5) * 31).astype(f32)
        for n in counts:
            pos = rng.random(n * 3, dtype=np.float32) * 1.6 - 0.3
            pos[2::3] = rng.random(n, dtype=np.float32)
            pos = pos.astype(f32)
            ev_ch = int(rng.integers(0, 20))
            event = ((rng.random(n * ev_ch, dtype=np.float32) - 0.5) * 5).astype(f32)
            ref = reference(lib, feat, C, H, W, pos, 217, 321)
            got = into(lib, feat, C, H, W, pos, event if ev_ch else None, ev_ch, mh=217, mw=321)
            assert bits_equal(got[:, ev_ch:], ref), (C, H, W, n)
            if ev_ch:
                assert bits_equal(got[:, :ev_ch], event.reshape(n, ev_ch))
            # image block in the middle of a wider row (block1 layout: polarity | image | x y)
            got2 = into(lib, feat, C, H, W, pos, None, 0, offset=1, stride=C + 3, mh=217, mw=321)
            assert bits_equal(got2[:, 1:1 + C], ref)
            assert np.all(np.isnan(got2[:, 0])) and np.all(np.isnan(got2[:, C + 1:]))   # untouched columns
            assert bits_equal(into(avx, feat, C, H, W, pos, None, 0, mh=217, mw=321), ref)
            checked += 1
    print(f"random: {checked} (shape, N) cases bit-identical (reference vs into vs into[avx2]) ✅")

    # 2. borders, degenerate axes, extreme coordinates (mirrors DagrImageNativeDeviceTest)
    xs = np.array([-2, -0.25, -np.finfo(f32).tiny, -0.0, 0.0, np.finfo(f32).tiny, 0.4, 0.8, np.nextafter(f32(1), f32(0)),
                   1.0, np.nextafter(f32(1), f32(2)), 2.0], f32)
    ys = np.array([-2, -0.25, -0.0, 0.0, 0.5, 0.75, 1.0, 2.0], f32)
    pos = np.array([[x, y, k] for k, (x, y) in enumerate((x, y) for x in xs for y in ys)], f32).reshape(-1)
    vals = np.array([-0.0, 0.0, np.finfo(f32).tiny, -np.finfo(f32).tiny, 1.25, -2.75], f32)
    for H, W in [(1, 1), (1, 5), (4, 1), (4, 5)]:
        feat = np.array([vals[i % len(vals)] for i in range(3 * H * W)], f32)
        assert bits_equal(into(lib, feat, 3, H, W, pos, mh=4, mw=5), reference(lib, feat, 3, H, W, pos, 4, 5))
        assert bits_equal(into(lib, feat, 3, H, W, np.zeros(0, f32), mh=4, mw=5), reference(lib, feat, 3, H, W, np.zeros(0, f32), 4, 5))
    extremes = np.array([np.finfo(f32).max, np.finfo(f32).max, 0, -np.finfo(f32).max, -np.finfo(f32).max, 0, np.finfo(f32).max, .5, 0], f32)
    for H, W in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        feat = np.ones(H * W, f32)
        a = reference(lib, feat, 1, H, W, extremes); b = into(lib, feat, 1, H, W, extremes)
        assert a.shape == b.shape and all((np.isnan(x) and np.isnan(y)) or x.view(np.uint32) == y.view(np.uint32)
                                          for x, y in zip(a.reshape(-1), b.reshape(-1)))
    print("borders / degenerate axes / overflowed coordinates bit-identical ✅")

    # 3. the real window against the torch golden
    gdir = os.path.abspath(os.environ.get("DAGR_IMAGE_GOLDEN", "/root/aegnn-master/aecv_audit/golden_image_feat"))
    if not os.path.isfile(os.path.join(gdir, "manifest.json")):
        print(f"(golden {gdir} missing: real-window check skipped)")
        return
    man = json.load(open(os.path.join(gdir, "manifest.json")))
    S = man["streams"]
    def stream(name):
        return np.fromfile(os.path.join(gdir, name + ".bin"), np.dtype(S[name]["dtype"])).reshape(S[name]["shape"])
    mh, mw = man["model_height"], man["model_width"]
    for k in range(5):
        feat = np.ascontiguousarray(stream(f"image_feat_{k}"))
        C, H, W = feat.shape
        pos = np.ascontiguousarray(stream(f"pos_{k}")).reshape(-1)
        torch_ref = stream(f"img_feat_at_nodes_{k}")
        n = len(pos) // 3
        ref = reference(lib, feat.reshape(-1), C, H, W, pos, mh, mw)
        ev_ch = 16 if k >= 1 else 0
        event = (rng.random(n * ev_ch, dtype=np.float32)).astype(f32)
        got = into(lib, feat.reshape(-1), C, H, W, pos, event if ev_ch else None, ev_ch, mh=mh, mw=mw)
        assert bits_equal(got[:, ev_ch:], ref)
        assert bits_equal(into(avx, feat.reshape(-1), C, H, W, pos, None, 0, mh=mh, mw=mw), ref)
        err = np.abs(ref - torch_ref).max() / max(1.0, np.abs(torch_ref).max())
        print(f"  injection {k}: N={n:6d} C={C:2d} map {H}x{W}: into ≡ reference ≡ avx2 bitwise ✅ ; "
              f"vs torch grid_sample normalized max err {err:.3e} {'✅' if err < 1e-4 else '❌'}")
        assert err < 1e-4
    print("real 114,696-node window: bitwise identical, torch golden within 1e-4 ✅")


if __name__ == "__main__":
    main()
