package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MlpfEventDenoiserTest {

    @Test
    fun `packed official weights reproduce quantized reference vectors`() {
        val denoiser = MlpfEventDenoiser(width = 16, height = 16)

        val zeroInput = IntArray(98)
        assertEquals(-282, denoiser.classifyQuantizedFeatures(zeroInput))

        val allAgesAndCenterOn = IntArray(98)
        for (index in 0 until 49) allAgesAndCenterOn[index] = 7
        allAgesAndCenterOn[49 + 24] = 7
        assertEquals(358, denoiser.classifyQuantizedFeatures(allAgesAndCenterOn))

        val centerOff = IntArray(98).also { it[49 + 24] = -8 }
        assertEquals(-197, denoiser.classifyQuantizedFeatures(centerOff))
        assertEquals(589, MlpfModelWeights.hiddenWeightEighths.size)
        assertEquals(
            "730945c9b1bdca187a0dca436ac69088eec660adf0bd2bbc86879722633838e6",
            MlpfModelWeights.MODEL_SHA256
        )
    }

    @Test
    fun `rejected events still update causal state and accepted events compact in order`() {
        val denoiser = MlpfEventDenoiser(width = 32, height = 32)
        val packed = IntArray(49)
        val timestamps = IntArray(49) { 100_000 }
        var index = 0
        for (x in 10..16) {
            for (y in 10..16) packed[index++] = pack(x, y, polarity = 1)
        }
        val original = packed.copyOf()

        val accepted = denoiser.filterInPlace(packed, timestamps, packed.size)

        // The first eight events are rejected. They must nevertheless populate the
        // timestamp/polarity image; otherwise the remaining cluster never passes.
        assertEquals(41, accepted)
        assertArrayEquals(original.copyOfRange(8, 49), packed.copyOfRange(0, accepted))
        val metrics = denoiser.metricsSnapshot()
        assertEquals(49L, metrics.inputEvents)
        assertEquals(41L, metrics.acceptedEvents)
        assertEquals(8L, metrics.rejectedEvents)
        assertEquals(0L, metrics.invalidCoordinateEvents)
    }

    @Test
    fun `shadow mode benchmarks without changing event arrays`() {
        val denoiser = MlpfEventDenoiser(width = 32, height = 32)
        val packed = IntArray(49)
        val timestamps = IntArray(49) { 200_000 }
        var index = 0
        for (x in 10..16) {
            for (y in 10..16) packed[index++] = pack(x, y, polarity = 1)
        }
        val packedBefore = packed.copyOf()
        val timestampsBefore = timestamps.copyOf()

        val returned = denoiser.filterInPlace(
            packed,
            timestamps,
            packed.size,
            emitAcceptedOnly = false
        )

        assertEquals(49, returned)
        assertArrayEquals(packedBefore, packed)
        assertArrayEquals(timestampsBefore, timestamps)
        assertEquals(41L, denoiser.metricsSnapshot().acceptedEvents)
    }

    @Test
    fun `timestamp regression resets persistent state and is reported`() {
        val denoiser = MlpfEventDenoiser(width = 16, height = 16)
        val packed = intArrayOf(pack(8, 8, 1), pack(8, 9, 1))

        denoiser.filterInPlace(packed, intArrayOf(200_000, 100_000), 2)

        val metrics = denoiser.metricsSnapshot()
        assertEquals(1L, metrics.timestampRegressions)
        assertEquals(0L, metrics.observedSensorTimeUs)
    }

    @Test
    fun `invalid coordinates are counted and never emitted`() {
        val denoiser = MlpfEventDenoiser(width = 16, height = 16)
        val count = denoiser.filterInPlace(
            intArrayOf(pack(20, 3, 1)),
            intArrayOf(1_000),
            count = 1
        )

        assertEquals(0, count)
        val metrics = denoiser.metricsSnapshot()
        assertEquals(1L, metrics.inputEvents)
        assertEquals(1L, metrics.invalidCoordinateEvents)
        assertEquals(0L, metrics.rejectedEvents)
    }

    @Test
    fun `metrics use measured compute time and expose keep-up factor`() {
        val clockValues = longArrayOf(100L, 500L)
        var clockIndex = 0
        val denoiser = MlpfEventDenoiser(
            width = 16,
            height = 16,
            nanoTime = { clockValues[clockIndex++] }
        )
        val packed = intArrayOf(pack(8, 8, 1), pack(8, 9, 1))

        denoiser.filterInPlace(packed, intArrayOf(1_000, 2_000), count = 2)

        val metrics = denoiser.metricsSnapshot()
        assertEquals(400L, metrics.processingNanos)
        assertEquals(400L, metrics.p50BatchNanos)
        assertEquals(400L, metrics.p95BatchNanos)
        assertEquals(1_000L, metrics.observedSensorTimeUs)
        assertTrue(metrics.processingMevPerSecond > 0.0)
        assertTrue(metrics.realtimeFactor > 1.0)
    }

    @Test
    fun `playback modes cycle through baseline shadow and filtered output`() {
        assertEquals(MlpfPlaybackMode.SHADOW, MlpfPlaybackMode.BYPASS.next())
        assertEquals(MlpfPlaybackMode.FILTER, MlpfPlaybackMode.SHADOW.next())
        assertEquals(MlpfPlaybackMode.BYPASS, MlpfPlaybackMode.FILTER.next())
    }

    private fun pack(x: Int, y: Int, polarity: Int): Int =
        (x shl 11) or (y shl 1) or (polarity and 1)
}
