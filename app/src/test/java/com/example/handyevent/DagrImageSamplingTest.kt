package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class DagrImageSamplingTest {
    @Test fun samplesChannelsIntoRowsAtCornersAndCentre() {
        val features = floatArrayOf(0f, 2f, 4f, 6f, 10f, 12f, 14f, 16f)
        val positions = floatArrayOf(0f, 0f, 0f, .5f, .5f, 0f, .25f, .25f, 0f)
        val out = DagrImageSampling.sampleAligned(features, 2, 2, 2, positions, 2, 2)
        assertArrayEquals(floatArrayOf(0f, 10f, 6f, 16f, 3f, 13f), out, 0f)
    }

    @Test fun zeroPaddingIsWeightedAtBorderAndZeroOutside() {
        val features = floatArrayOf(2f, 4f, 6f, 8f)
        val positions = floatArrayOf(-.25f, 0f, 0f, -.5f, 0f, 0f, 1f, .5f, 0f)
        val out = DagrImageSampling.sampleAligned(features, 1, 2, 2, positions, 2, 2)
        assertArrayEquals(floatArrayOf(1f, 0f, 0f), out, 0f)
    }

    @Test fun emptyNodeWindowAndSinglePixelFeatureMap() {
        assertEquals(0, DagrImageSampling.sampleAligned(floatArrayOf(7f), 1, 1, 1, FloatArray(0), 215, 320).size)
        assertArrayEquals(floatArrayOf(7f), DagrImageSampling.sampleAligned(floatArrayOf(7f), 1, 1, 1,
            floatArrayOf(.7f, .3f, 0f), 215, 320), 0f)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonFinitePosition() {
        DagrImageSampling.sampleAligned(floatArrayOf(7f), 1, 1, 1, floatArrayOf(Float.NaN, 0f, 0f), 215, 320)
    }
}
