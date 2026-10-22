package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SslaLiteFp16Test {
    @Test
    fun `exact half values survive the round trip unchanged`() {
        for (value in floatArrayOf(0f, -0f, 1f, -1f, 0.5f, 2f, -0.0625f, 1024f, -2048f)) {
            assertEquals(value, SslaLiteFp16.quantize(value), 0f)
        }
    }

    @Test
    fun `quantisation error meets the IEEE guarantee over the weight range`() {
        // Weights are generated at +-0.075, so a slice of the range falls below binary16's
        // smallest normal (2^-14). Subnormals lose significand bits, so the relative bound
        // only holds for normals; below it the guarantee is absolute, half a subnormal step.
        val minNormal = 1f / 16384f
        val halfSubnormalStep = 1f / 16384f / 1024f / 2f
        var maxRelativeNormal = 0.0
        var maxAbsoluteSubnormal = 0.0
        var subnormalCount = 0
        var random = 0x6D2B79F5
        repeat(20_000) {
            random = random xor (random shl 13)
            random = random xor (random ushr 17)
            random = random xor (random shl 5)
            val value = ((random and 0xFFFF) - 32768).toFloat() / 32768f * 0.075f
            if (value == 0f) return@repeat
            val error = kotlin.math.abs(SslaLiteFp16.quantize(value) - value)
            if (kotlin.math.abs(value) >= minNormal) {
                maxRelativeNormal = maxOf(maxRelativeNormal, (error / kotlin.math.abs(value)).toDouble())
            } else {
                subnormalCount++
                maxAbsoluteSubnormal = maxOf(maxAbsoluteSubnormal, error.toDouble())
            }
        }
        assertTrue("the range must exercise subnormals", subnormalCount > 0)
        // 11 significand bits, so half a step is 2^-11 relative.
        assertTrue("max relative error $maxRelativeNormal", maxRelativeNormal <= 1.0 / 2048)
        assertTrue(
            "max subnormal error $maxAbsoluteSubnormal",
            maxAbsoluteSubnormal <= halfSubnormalStep.toDouble()
        )
    }

    @Test
    fun `encoding matches an external IEEE reference`() {
        // Bit patterns produced by numpy.float16, so this checks the implementation against
        // a real IEEE encoder rather than only against itself.
        assertEquals(0x2CCD, SslaLiteFp16.toHalf(0.07500000298023224f))
        assertEquals(0.07501220703125f, SslaLiteFp16.fromHalf(0x2CCD), 0f)
        assertEquals(0xACCD, SslaLiteFp16.toHalf(-0.07500000298023224f))
        assertEquals(-0.07501220703125f, SslaLiteFp16.fromHalf(0xACCD), 0f)
        assertEquals(0x2252, SslaLiteFp16.toHalf(0.012345599941909313f))
        assertEquals(0.0123443603515625f, SslaLiteFp16.fromHalf(0x2252), 0f)
        assertEquals(0x3C01, SslaLiteFp16.toHalf(1.0009765625f))
        assertEquals(1.0009765625f, SslaLiteFp16.fromHalf(0x3C01), 0f)
        assertEquals(0x0400, SslaLiteFp16.toHalf(6.103515625e-05f))
        assertEquals(6.103515625e-05f, SslaLiteFp16.fromHalf(0x0400), 0f)
        assertEquals(0x0200, SslaLiteFp16.toHalf(3.0517578125e-05f))
        assertEquals(3.0517578125e-05f, SslaLiteFp16.fromHalf(0x0200), 0f)
        assertEquals(0x0001, SslaLiteFp16.toHalf(5.960464477539063e-08f))
        assertEquals(5.960464477539063e-08f, SslaLiteFp16.fromHalf(0x0001), 0f)
        assertEquals(0x7BFF, SslaLiteFp16.toHalf(65504.0f))
        assertEquals(65504.0f, SslaLiteFp16.fromHalf(0x7BFF), 0f)
        assertEquals(0x2E66, SslaLiteFp16.toHalf(0.10000000149011612f))
        assertEquals(0.0999755859375f, SslaLiteFp16.fromHalf(0x2E66), 0f)
        assertEquals(0xB555, SslaLiteFp16.toHalf(-0.3333333134651184f))
        assertEquals(-0.333251953125f, SslaLiteFp16.fromHalf(0xB555), 0f)
    }

    @Test
    fun `bit patterns match the IEEE encoding`() {
        assertEquals(0x3C00, SslaLiteFp16.toHalf(1f))
        assertEquals(0xC000, SslaLiteFp16.toHalf(-2f))
        assertEquals(0x0000, SslaLiteFp16.toHalf(0f))
        assertEquals(0x8000, SslaLiteFp16.toHalf(-0f))
        // Round to nearest even at the tie.
        assertEquals(0x3C00, SslaLiteFp16.toHalf(1f + 1f / 2048f))
        assertEquals(1f, SslaLiteFp16.fromHalf(0x3C00), 0f)
        assertEquals(-2f, SslaLiteFp16.fromHalf(0xC000), 0f)
    }

    @Test
    fun `subnormals and overflow behave`() {
        assertEquals(0f, SslaLiteFp16.quantize(1e-9f), 0f)
        assertTrue(SslaLiteFp16.quantize(1e9f).isInfinite())
        val subnormal = SslaLiteFp16.quantize(5e-8f)
        assertTrue("subnormal $subnormal", subnormal >= 0f && subnormal < 1e-6f)
    }
}
