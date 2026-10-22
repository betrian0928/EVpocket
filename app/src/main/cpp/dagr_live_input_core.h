// DAGr live input: per-event unwrap + ROI/rotation mapping + 50 ms window fill.
//
// This is the hot loop that DagrLiveWindowBuilder ran in Kotlin (DagrLiveInput.kt). It is
// kept free of JNI so the desktop conformance check (paf/check_live_input_core.py) can drive
// the very same code against an independent float32 port of the Kotlin reference. Every
// float operation mirrors the Kotlin expression it replaces, in the same order; the window
// policy (emit / reject / discard on invalid timestamp) stays in Kotlin, which is why
// advance() STOPS at a window boundary or an invalid timestamp instead of handling them.
#pragma once

#include <cstdint>
#include <limits>

#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif

namespace dagr_live {

constexpr int64_t kWindowUs = 50000;
constexpr int64_t kNone = -1;

enum Status : int64_t { kDone = 0, kBoundary = 1, kInvalid = 2 };

// Index layout of the Kotlin LongArray that carries builder state across calls.
enum StateIndex : int32_t {
    kLastLow = 0,        // last accepted low 32 timestamp bits, kNone before the first
    kLastUnwrapped = 1,  // last accepted unwrapped timestamp (us)
    kStart = 2,          // current window start (us), kNone when no window is open
    kCount = 3,          // nodes written so far in the open window
    kOverflow = 4,       // 1 once the open window exceeded capacity
    kCapacity = 5,       // node capacity of pos/pol
    kStatus = 6,         // out: Status of the last advance()
    kNextStart = 7,      // out: start of the window the stopping event belongs to (kBoundary)
    kInRoi = 8,          // out, cumulative: nodes written
    kOutsideRoi = 9,     // out, cumulative: events mapped outside the ROI
    kOverflowed = 10,    // out, cumulative: events dropped by capacity
    kStateSize = 11,
};

struct Roi {
    float x1, y1, x2, y2;  // AlgorithmBox of the event sensor, as floats like Kotlin
    int32_t rotation;      // 0 / 90 / 180 / 270
};

// Kotlin: (a * 320).toInt().coerceIn(0, hi). Float.toInt() truncates toward zero, maps NaN
// to 0 and saturates; a C++ cast of NaN/out-of-range is undefined, so decide first.
inline int32_t clampIndex(float v, int32_t hi) {
    if (!(v > 0.0f)) return 0;                             // NaN, -0, negatives, (-1, 0)
    if (v >= static_cast<float>(hi + 1)) return hi;         // saturate, includes +inf
    return static_cast<int32_t>(v);
}

// Mirror of DagrLiveRoi.eventToPackedModel: -1 outside the ROI, else (x << 8) | y in the
// 320x215 model plane. Kotlin promotes the Int coordinates to Float before every operation.
inline int32_t mapEvent(const Roi& r, int32_t x, int32_t y) {
    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    if (fx < r.x1 || fx >= r.x2 || fy < r.y1 || fy >= r.y2) return -1;
    const float u = (fx - r.x1) / (r.x2 - r.x1);
    const float v = (fy - r.y1) / (r.y2 - r.y1);
    float a, b;
    switch (r.rotation) {
        case 0: a = u; b = v; break;
        case 90: a = 1.0f - v; b = u; break;
        case 180: a = 1.0f - u; b = 1.0f - v; break;
        default: a = v; b = 1.0f - u; break;
    }
    return (clampIndex(a * 320.0f, 319) << 8) | clampIndex(b * 215.0f, 214);
}

// Mirror of EventTimestampUnwrapper.unwrap for one generation: false leaves the state as it
// was (a rejected step never moves the accepted timestamp).
inline bool unwrap(int64_t* s, int32_t bits, int64_t& out) {
    const int64_t low = static_cast<int64_t>(static_cast<uint32_t>(bits));
    if (s[kLastLow] < 0) {
        out = low;
    } else {
        const int64_t delta = (low - s[kLastLow]) & 0xffffffffLL;
        if (delta >= (int64_t{1} << 31)) return false;
        if (s[kLastUnwrapped] > std::numeric_limits<int64_t>::max() - delta) return false;  // Math.addExact
        out = s[kLastUnwrapped] + delta;
    }
    s[kLastLow] = low;
    s[kLastUnwrapped] = out;
    return true;
}

// Consume events [begin, end) into pos/pol until one of: the batch ends (kDone, returns
// end); an event belongs to a later window (kBoundary, returns its index, state[kNextStart]
// set, the open window untouched so the caller can emit or reject it); an invalid timestamp
// (kInvalid, returns its index; the caller discards the partial window and resumes after it).
inline int32_t advance(const int32_t* xyp, const int32_t* ts, int32_t begin, int32_t end,
                       const Roi& roi, int64_t* s, float* pos, float* pol) {
    int64_t inRoi = 0, outside = 0, overflowed = 0;
    int64_t start = s[kStart];
    int64_t count = s[kCount];
    bool overflow = s[kOverflow] != 0;
    const int64_t capacity = s[kCapacity];
    int32_t i = begin;
    s[kStatus] = kDone;
    for (; i < end; ++i) {
        int64_t t;
        if (!unwrap(s, ts[i], t)) { s[kStatus] = kInvalid; break; }
        if (start < 0) start = t;
        if (t - start >= kWindowUs) {
            s[kNextStart] = start + ((t - start) / kWindowUs) * kWindowUs;
            s[kStatus] = kBoundary;
            break;
        }
        const int32_t packed = xyp[i];
        const int32_t xy = mapEvent(roi, static_cast<int32_t>(static_cast<uint32_t>(packed) >> 11),
                                    static_cast<int32_t>((static_cast<uint32_t>(packed) >> 1) & 0x3ffu));
        if (xy < 0) { ++outside; continue; }
        if (count == capacity) { overflow = true; ++overflowed; continue; }
        pos[3 * count] = static_cast<float>(xy >> 8) / 320.0f;
        pos[3 * count + 1] = static_cast<float>(xy & 255) / 215.0f;
        pos[3 * count + 2] = static_cast<float>(t - start) / 1000000.0f;
        pol[count] = (packed & 1) ? 1.0f : -1.0f;
        ++count;
        ++inRoi;
    }
    s[kStart] = start;
    s[kCount] = count;
    s[kOverflow] = overflow ? 1 : 0;
    s[kInRoi] += inRoi;
    s[kOutsideRoi] += outside;
    s[kOverflowed] += overflowed;
    return i;
}

}  // namespace dagr_live
