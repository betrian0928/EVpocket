// Experimental exact encoding scan; production selection is deliberately absent.
#pragma once
#include "dagr_image_gpu_prepare.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace dagr_image_gpu {
inline ArithmeticGuard classifyArithmeticVectorized(const float* feature, size_t featureElements,
                                                    const TapRecord* records, size_t nodeCount) noexcept {
#if defined(__aarch64__)
    // Match the original rejection before accessing either input span.
    if ((featureElements != 0 && feature == nullptr) || (nodeCount != 0 && records == nullptr)) {
        ArithmeticGuard invalid{}; invalid.reasonMask = invalidStorage; return invalid;
    }
    ArithmeticGuard guard = classifyArithmetic(feature, featureElements, nullptr, 0);
    const auto zero = vdupq_n_u32(0), magnitudeMask = vdupq_n_u32(0x7fffffffu);
    uint32x4_t nonzero = zero, range = zero, subnormal = zero, minExponent = vdupq_n_u32(255);
    for (size_t i = 0; i < nodeCount; ++i) {
        const auto valid = vcgeq_s32(vld1q_s32(records[i].pixel), vdupq_n_s32(0));
        const auto bits = vreinterpretq_u32_f32(vld1q_f32(records[i].weight));
        const auto magnitude = vandq_u32(bits, magnitudeMask);
        const auto active = vandq_u32(valid, vcgtq_u32(magnitude, zero));
        nonzero = vorrq_u32(nonzero, active);
        const auto bad = vandq_u32(active, vorrq_u32(vcgtq_u32(vshrq_n_u32(bits,31),zero),
                                                   vcgtq_u32(magnitude,vdupq_n_u32(0x3f800000u))));
        range = vorrq_u32(range, bad);
        const auto inRange = vbicq_u32(active, bad);
        const auto exponent = vshrq_n_u32(magnitude,23);
        subnormal = vorrq_u32(subnormal, vandq_u32(inRange, vceqq_u32(exponent,zero)));
        const auto normal = vandq_u32(inRange, vcgtq_u32(exponent,zero));
        minExponent = vminq_u32(minExponent, vbslq_u32(normal,exponent,vdupq_n_u32(255)));
    }
    guard.hasNonzeroTap = vmaxvq_u32(nonzero) != 0;
    if (vmaxvq_u32(range) != 0) guard.reasonMask |= tapRange;
    if (vmaxvq_u32(subnormal) != 0) guard.reasonMask |= tapSubnormal;
    guard.tapMinExponent = static_cast<int32_t>(vminvq_u32(minExponent)) - 127;
    if (guard.hasNonzeroFeature && guard.hasNonzeroTap &&
        guard.featureMinExponent + guard.tapMinExponent < -102) guard.reasonMask |= exponentRisk;
    return guard;
#else
    return classifyArithmetic(feature,featureElements,records,nodeCount);
#endif
}
} // namespace dagr_image_gpu
