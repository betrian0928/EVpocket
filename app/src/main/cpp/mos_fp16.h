#pragma once
// IEEE binary16 encode/decode, round-to-nearest-even.
//
// Hand-rolled rather than delegating to __fp16: that conversion's rounding is
// toolchain-defined, and the host reference has to land on the exact values the shader will
// see through unpackHalf2x16 or the parity test stops meaning anything.

#include <cstdint>
#include <cstring>

namespace mos_fp16 {

inline float halfToFloat(uint16_t half) {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000U) << 16U;
    const uint32_t exponent = (static_cast<uint32_t>(half) >> 10U) & 0x1FU;
    const uint32_t mantissa = static_cast<uint32_t>(half) & 0x3FFU;
    uint32_t bits;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            bits = sign;
        } else {
            uint32_t m = mantissa;
            int32_t e = -1;
            do { m <<= 1U; e++; } while ((m & 0x400U) == 0U);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23U) | ((m & 0x3FFU) << 13U);
        }
    } else if (exponent == 0x1FU) {
        bits = sign | 0x7F800000U | (mantissa << 13U);
    } else {
        bits = sign | ((exponent - 15U + 127U) << 23U) | (mantissa << 13U);
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline uint16_t floatToHalf(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    const int32_t rawExponent = static_cast<int32_t>((bits >> 23U) & 0xFFU);
    const uint32_t mantissa = bits & 0x7FFFFFU;
    const int32_t exponent = rawExponent - 127 + 15;

    if (exponent >= 0x1F) {
        if (rawExponent == 0xFF && mantissa != 0U) return static_cast<uint16_t>(sign | 0x7E00U);
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exponent <= 0) {
        if (exponent < -10) return static_cast<uint16_t>(sign);
        const uint32_t shifted = mantissa | 0x800000U;
        const int32_t shift = 14 - exponent;
        const uint32_t result = shifted >> shift;
        const uint32_t roundBit = 1U << (shift - 1);
        const uint32_t remainder = shifted & ((1U << shift) - 1U);
        const uint32_t rounded =
            (remainder > roundBit || (remainder == roundBit && (result & 1U) != 0U))
                ? result + 1U
                : result;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t result = (static_cast<uint32_t>(exponent) << 10U) | (mantissa >> 13U);
    const uint32_t remainder = mantissa & 0x1FFFU;
    if (remainder > 0x1000U || (remainder == 0x1000U && (result & 1U) != 0U)) {
        return static_cast<uint16_t>(sign | (result + 1U));
    }
    return static_cast<uint16_t>(sign | result);
}

/** Value as the shader will see it after packing. */
inline float roundTrip(float value) { return halfToFloat(floatToHalf(value)); }

}  // namespace mos_fp16
