// DAGr host-side image feature sampling (align_corners=True, zero-padded bilinear grid_sample
// at event-node positions), JNI-free so the desktop conformance check can compile the same
// code with g++ and compare it against the Kotlin reference port and the torch golden.
//
// Two loops live here on purpose:
//  * sampleReference(): the loop dagr_image_sampling.cpp shipped on 2026-09-05, channel-major
//    input, one [N, C] output. It is the bitwise contract (device-verified against Kotlin).
//  * sampleInto(): the production loop. It transposes the map once to channel-last so the
//    four taps of a node are four contiguous C-vectors, and writes straight into the caller's
//    strided [N, stride] buffer (image channels at imageOffset, optional event channels at 0).
//    Per (node, channel) the arithmetic is the same four multiply-adds in the same order, so the
//    results are bit-identical; only the memory order changes.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif

namespace dagr_image {

// Kotlin's floor(NaN).toInt() is 0; a C++ cast of NaN is undefined. Callers exclude
// coordinates <= -1 or >= extent, so every remaining finite coordinate has a representable floor.
inline int32_t sampleFloor(float coordinate) {
    return std::isnan(coordinate) ? 0 : static_cast<int32_t>(std::floor(coordinate));
}

struct Geometry {
    int32_t channels, featureHeight, featureWidth, modelHeight, modelWidth;
};

// Per-node tap decision shared by both loops: returns false when the node samples nothing
// (all-zero row); otherwise fills the four corner indices, weights and validity flags.
struct Taps {
    int32_t x0, y0, x1, y1;
    float nw, ne, sw, se;
    bool west, east, north, south;
};

inline bool taps(const Geometry& g, const float* positionValues, int32_t i, Taps& t) {
    const float modelW = static_cast<float>(g.modelWidth);
    const float modelH = static_cast<float>(g.modelHeight);
    const float modelWMinusOne = static_cast<float>(g.modelWidth - 1);
    const float modelHMinusOne = static_cast<float>(g.modelHeight - 1);
    const float featureWMinusOne = static_cast<float>(g.featureWidth - 1);
    const float featureHMinusOne = static_cast<float>(g.featureHeight - 1);
    // Preserve normalization and unnormalization, rather than canceling factors.
    const float gx = 2.0f * (positionValues[3 * i] * modelW) / modelWMinusOne - 1.0f;
    const float gy = 2.0f * (positionValues[3 * i + 1] * modelH) / modelHMinusOne - 1.0f;
    const float x = ((gx + 1.0f) / 2.0f) * featureWMinusOne;
    const float y = ((gy + 1.0f) / 2.0f) * featureHMinusOne;
    if (x <= -1.0f || x >= static_cast<float>(g.featureWidth) ||
        y <= -1.0f || y >= static_cast<float>(g.featureHeight)) return false;
    t.x0 = sampleFloor(x);
    t.y0 = sampleFloor(y);
    t.x1 = t.x0 + 1;
    t.y1 = t.y0 + 1;
    t.nw = (static_cast<float>(t.x1) - x) * (static_cast<float>(t.y1) - y);
    t.ne = (x - static_cast<float>(t.x0)) * (static_cast<float>(t.y1) - y);
    t.sw = (static_cast<float>(t.x1) - x) * (y - static_cast<float>(t.y0));
    t.se = (x - static_cast<float>(t.x0)) * (y - static_cast<float>(t.y0));
    t.west = t.x0 >= 0 && t.x0 < g.featureWidth;
    t.east = t.x1 >= 0 && t.x1 < g.featureWidth;
    t.north = t.y0 >= 0 && t.y0 < g.featureHeight;
    t.south = t.y1 >= 0 && t.y1 < g.featureHeight;
    return true;
}

// The shipped loop: channel-major feature [C, H, W], output [N, C] (must be zero-filled).
inline void sampleReference(const Geometry& g, const float* featureValues, const float* positionValues,
                            int32_t nodeCount, float* out) {
    const int32_t plane = g.featureHeight * g.featureWidth;
    const int32_t channels = g.channels;
    for (int32_t i = 0; i < nodeCount; ++i) {
        Taps t;
        if (!taps(g, positionValues, i, t)) continue;
        for (int32_t c = 0; c < channels; ++c) {
            const int32_t base = c * plane;
            float value = 0.0f;
            if (t.west && t.north) value += featureValues[base + t.y0 * g.featureWidth + t.x0] * t.nw;
            if (t.east && t.north) value += featureValues[base + t.y0 * g.featureWidth + t.x1] * t.ne;
            if (t.west && t.south) value += featureValues[base + t.y1 * g.featureWidth + t.x0] * t.sw;
            if (t.east && t.south) value += featureValues[base + t.y1 * g.featureWidth + t.x1] * t.se;
            out[i * channels + c] = value;
        }
    }
}

// [C, H, W] -> [H, W, C]; scratch is resized by the caller to plane * channels.
inline void transposeChannelLast(const Geometry& g, const float* featureValues, float* scratch) {
    const int32_t plane = g.featureHeight * g.featureWidth;
    const int32_t channels = g.channels;
    for (int32_t c = 0; c < channels; ++c) {
        const float* src = featureValues + static_cast<std::size_t>(c) * plane;
        for (int32_t p = 0; p < plane; ++p) scratch[static_cast<std::size_t>(p) * channels + c] = src[p];
    }
}

// Production loop. `channelLast` is the transposed map; `out` is [N, stride] with the image
// channels written at [imageOffset, imageOffset + C) for every node (zeros when the node samples
// nothing) and, when eventValues is non-null, event channels [0, eventChannels) copied from
// eventValues[N, eventChannels]. Columns the call does not own are left untouched.
inline void sampleInto(const Geometry& g, const float* channelLast, const float* positionValues,
                       int32_t nodeCount, const float* eventValues, int32_t eventChannels,
                       float* out, int32_t stride, int32_t imageOffset) {
    const int32_t channels = g.channels;
    const int32_t width = g.featureWidth;
    for (int32_t i = 0; i < nodeCount; ++i) {
        float* row = out + static_cast<std::size_t>(i) * stride;
        if (eventValues != nullptr) {
            std::memcpy(row, eventValues + static_cast<std::size_t>(i) * eventChannels,
                        static_cast<std::size_t>(eventChannels) * sizeof(float));
        }
        float* image = row + imageOffset;
        Taps t;
        if (!taps(g, positionValues, i, t)) {
            for (int32_t c = 0; c < channels; ++c) image[c] = 0.0f;
            continue;
        }
        const bool nwOk = t.west && t.north, neOk = t.east && t.north;
        const bool swOk = t.west && t.south, seOk = t.east && t.south;
        // Corner rows are only dereferenced when their flag is set; the pointer arithmetic
        // for an invalid corner is never used.
        const float* f00 = nwOk ? channelLast + (static_cast<std::size_t>(t.y0) * width + t.x0) * channels : nullptr;
        const float* f01 = neOk ? channelLast + (static_cast<std::size_t>(t.y0) * width + t.x1) * channels : nullptr;
        const float* f10 = swOk ? channelLast + (static_cast<std::size_t>(t.y1) * width + t.x0) * channels : nullptr;
        const float* f11 = seOk ? channelLast + (static_cast<std::size_t>(t.y1) * width + t.x1) * channels : nullptr;
        if (nwOk && neOk && swOk && seOk) {
            // Interior node: branch-free channel loop, same four operations in the same order.
            for (int32_t c = 0; c < channels; ++c) {
                float value = 0.0f;
                value += f00[c] * t.nw;
                value += f01[c] * t.ne;
                value += f10[c] * t.sw;
                value += f11[c] * t.se;
                image[c] = value;
            }
        } else {
            for (int32_t c = 0; c < channels; ++c) {
                float value = 0.0f;
                if (nwOk) value += f00[c] * t.nw;
                if (neOk) value += f01[c] * t.ne;
                if (swOk) value += f10[c] * t.sw;
                if (seOk) value += f11[c] * t.se;
                image[c] = value;
            }
        }
    }
}

// Candidate for the frozen 19-channel block1 layout. The caller validates the entire
// feature/position/polarity input before entering, exactly as for sampleInto. Finish each
// output row while it is hot instead of revisiting the strided 19-float buffer to pack it.
// Keep taps(), interpolation order and integer-coordinate arithmetic unchanged.
// False means rounded x/y was out of range. The JNI caller replays the original loop
// in that rare case to preserve its exception and partially written output contract.
inline bool prepareBlock1Fused(const float* channelLast, const float* positionValues,
                               const float* polarity, int32_t nodeCount,
                               float* packed, int32_t* positionsInt) {
    const Geometry geometry{16, 108, 160, 215, 320};
    for (int32_t i = 0; i < nodeCount; ++i) {
        const float* pos = positionValues + 3 * i;
        float* row = packed + static_cast<std::size_t>(i) * 19;
        sampleInto(geometry, channelLast, pos, 1, nullptr, 0, row, 19, 1);
        row[0] = polarity[i];
        row[17] = pos[0];
        row[18] = pos[1];
        positionsInt[3 * i] = static_cast<int32_t>(pos[0] * 320.f + 1e-3f);
        positionsInt[3 * i + 1] = static_cast<int32_t>(pos[1] * 215.f + 1e-3f);
        positionsInt[3 * i + 2] = static_cast<int32_t>(pos[2] * 1000000.f + 1e-3f);
        if (positionsInt[3 * i] >= 320 || positionsInt[3 * i + 1] >= 215) return false;
    }
    return true;
}

}  // namespace dagr_image
