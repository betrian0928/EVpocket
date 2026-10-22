#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Read-only IEEE binary32 validation. `values` must point to `count` readable
// floats; a null pointer is permitted only for count == 0. No padding is read.
// All NaNs (including signaling NaNs) and both infinities are rejected without
// floating-point arithmetic. Finite subnormals and either signed zero pass.
//
// AArch64 accumulates lane failures across the active range before reducing.
// Thus this can read later, still in-range elements after a bad value. It is a
// boolean predicate, not an API reporting the first invalid element; callers
// must retain their original exception and validate before exposing the output.
inline bool dagrAllFiniteVectorized(const float* values, std::size_t count) noexcept {
    static_assert(sizeof(float) == sizeof(std::uint32_t), "binary32 float required");
    static_assert(std::numeric_limits<float>::is_iec559, "IEEE float required");
    constexpr std::uint32_t exponentMask = 0x7f800000u;
#if defined(__aarch64__)
    const uint32x4_t exponent = vdupq_n_u32(exponentMask);
    uint32x4_t invalid = vdupq_n_u32(0);
    while (count >= 4) {
        const uint32x4_t bits = vreinterpretq_u32_f32(vld1q_f32(values));
        invalid = vorrq_u32(invalid, vceqq_u32(vandq_u32(bits, exponent), exponent));
        values += 4;
        count -= 4;
    }
    if (vmaxvq_u32(invalid) != 0) return false;
#endif
    while (count != 0) {
        std::uint32_t bits;
        std::memcpy(&bits, values, sizeof(bits));
        if ((bits & exponentMask) == exponentMask) return false;
        ++values;
        --count;
    }
    return true;
}
