package com.example.handyevent

/**
 * IEEE 754 binary16 round-trip, round-to-nearest-even.
 *
 * The kernel stores weights as halves to cut weight-fetch traffic, so the CPU reference has
 * to see the *same* values or parity stops meaning anything. Both sides run this exact
 * algorithm rather than relying on a compiler's implicit `__fp16` conversion, whose rounding
 * mode is not guaranteed to match across toolchains.
 */
object SslaLiteFp16 {
    /** Rounds [value] to the nearest binary16 and returns it widened back to Float. */
    fun quantize(value: Float): Float = fromHalf(toHalf(value))

    fun toHalf(value: Float): Int {
        val bits = value.toRawBits()
        val sign = (bits ushr 16) and 0x8000
        var exponent = ((bits ushr 23) and 0xFF) - 127 + 15
        val mantissa = bits and 0x7FFFFF

        if (exponent >= 0x1F) {
            // Infinity, NaN, or an overflow to infinity. A NaN must stay a NaN.
            return if (((bits ushr 23) and 0xFF) == 0xFF && mantissa != 0) {
                sign or 0x7E00
            } else {
                sign or 0x7C00
            }
        }
        if (exponent <= 0) {
            // Subnormal half, or a flush to zero. Shift the implicit leading one back in.
            if (exponent < -10) return sign
            val shifted = mantissa or 0x800000
            val shift = 14 - exponent
            val result = shifted ushr shift
            // Round to nearest, ties to even.
            val roundBit = 1 shl (shift - 1)
            val remainder = shifted and ((1 shl shift) - 1)
            val rounded = if (remainder > roundBit ||
                (remainder == roundBit && (result and 1) == 1)
            ) result + 1 else result
            return sign or rounded
        }
        val result = (exponent shl 10) or (mantissa ushr 13)
        val remainder = mantissa and 0x1FFF
        val roundBit = 0x1000
        return if (remainder > roundBit || (remainder == roundBit && (result and 1) == 1)) {
            // Carrying into the exponent is intentional and correct: 0x7BFF + 1 == 0x7C00
            // is exactly the overflow-to-infinity case.
            sign or (result + 1)
        } else {
            sign or result
        }
    }

    fun fromHalf(half: Int): Float {
        val sign = (half and 0x8000) shl 16
        val exponent = (half ushr 10) and 0x1F
        val mantissa = half and 0x3FF
        return when {
            exponent == 0 -> {
                if (mantissa == 0) {
                    Float.fromBits(sign)
                } else {
                    // Subnormal half becomes a normal float: renormalise.
                    var m = mantissa
                    var e = -1
                    do {
                        m = m shl 1
                        e++
                    } while ((m and 0x400) == 0)
                    Float.fromBits(
                        sign or (((127 - 15 - e) shl 23)) or ((m and 0x3FF) shl 13)
                    )
                }
            }
            exponent == 0x1F -> Float.fromBits(sign or 0x7F800000 or (mantissa shl 13))
            else -> Float.fromBits(sign or ((exponent - 15 + 127) shl 23) or (mantissa shl 13))
        }
    }
}
