// Experimental frozen-layout preparation. Not selected by the production JNI.
// The caller must supply the same fully validated, independent buffers as
// prepareBlock1DirectNative. Arithmetic and rounded-coordinate failure match
// prepareBlock1Fused; a JNI integration must retain the original failure replay.
#pragma once
#include "dagr_image_sampling_core.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace dagr_image {

inline bool prepareBlock1Specialized(const float* channelLast, const float* positionValues,
                                    const float* polarity, int32_t nodeCount,
                                    float* packed, int32_t* positionsInt) {
    for (int32_t i = 0; i < nodeCount; ++i) {
        const float* pos = positionValues + 3 * i;
        float* row = packed + static_cast<std::size_t>(i) * 19;
        // Keep every FP32 normalization operation; do not cancel the factors.
        const float gx = 2.0f * (pos[0] * 320.0f) / 319.0f - 1.0f;
        const float gy = 2.0f * (pos[1] * 215.0f) / 214.0f - 1.0f;
        const float x = ((gx + 1.0f) / 2.0f) * 159.0f;
        const float y = ((gy + 1.0f) / 2.0f) * 107.0f;
        const int32_t x0 = sampleFloor(x), y0 = sampleFloor(y);
        const int32_t x1 = x0 + 1, y1 = y0 + 1;
        const float wx0 = static_cast<float>(x1) - x;
        const float wx1 = x - static_cast<float>(x0);
        const float wy0 = static_cast<float>(y1) - y;
        const float wy1 = y - static_cast<float>(y0);
        const float weights[4]{wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1};
        const bool valid[4]{x0 >= 0 && x0 < 160 && y0 >= 0 && y0 < 108,
                            x1 >= 0 && x1 < 160 && y0 >= 0 && y0 < 108,
                            x0 >= 0 && x0 < 160 && y1 >= 0 && y1 < 108,
                            x1 >= 0 && x1 < 160 && y1 >= 0 && y1 < 108};
        const int32_t pixels[4]{y0 * 160 + x0, y0 * 160 + x1,
                               y1 * 160 + x0, y1 * 160 + x1};
#if defined(__aarch64__)
        float32x4_t a = vdupq_n_f32(0.0f), b = a, c = a, d = a;
        // Explicit independent loads avoid per-node alias checks in the generic
        // channel loop. Skip invalid corners, including their multiplication.
        for (int corner = 0; corner < 4; ++corner) {
            if (!valid[corner]) continue;
            const float* f = channelLast + static_cast<std::size_t>(pixels[corner]) * 16;
            const float32x4_t w = vdupq_n_f32(weights[corner]);
            a = vaddq_f32(a, vmulq_f32(vld1q_f32(f), w));
            b = vaddq_f32(b, vmulq_f32(vld1q_f32(f + 4), w));
            c = vaddq_f32(c, vmulq_f32(vld1q_f32(f + 8), w));
            d = vaddq_f32(d, vmulq_f32(vld1q_f32(f + 12), w));
        }
        vst1q_f32(row + 1, a); vst1q_f32(row + 5, b);
        vst1q_f32(row + 9, c); vst1q_f32(row + 13, d);
#else
        for (int c = 0; c < 16; ++c) {
            float value = 0.0f;
            for (int corner = 0; corner < 4; ++corner) {
                if (valid[corner]) value += channelLast[static_cast<std::size_t>(pixels[corner]) * 16 + c] * weights[corner];
            }
            row[1 + c] = value;
        }
#endif
        row[0] = polarity[i]; row[17] = pos[0]; row[18] = pos[1];
        positionsInt[3 * i] = static_cast<int32_t>(pos[0] * 320.f + 1e-3f);
        positionsInt[3 * i + 1] = static_cast<int32_t>(pos[1] * 215.f + 1e-3f);
        positionsInt[3 * i + 2] = static_cast<int32_t>(pos[2] * 1000000.f + 1e-3f);
        if (positionsInt[3 * i] >= 320 || positionsInt[3 * i + 1] >= 215) return false;
    }
    return true;
}

} // namespace dagr_image
