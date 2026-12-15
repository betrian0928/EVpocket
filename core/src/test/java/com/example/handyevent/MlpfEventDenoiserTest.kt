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

    @Test
    fun `table verdict equals the edge-by-edge network for every neighbour position, age and polarity`() {
        val network = MlpfEventDenoiser(width = 16, height = 16)
        val t = 5_000_000
        var cases = 0
        for (dy in -3..3) for (dx in -3..3) for (ticksBack in 0..70) for (p in 0..1) for (centre in listOf(-1, 2, 90)) {
            val denoiser = MlpfEventDenoiser(width = 21, height = 21)
            val reference = ReferenceSurface(21, 21)
            // The centre pixel's own last event: none, recent, or too old.
            if (centre >= 0) {
                denoiser.absorb(10, 10, 1 - p, t - centre * 1024)
                reference.absorb(10, 10, 1 - p, t - centre * 1024)
            }
            if (dx != 0 || dy != 0) {
                denoiser.absorb(10 + dx, 10 + dy, p, t - ticksBack * 1024)
                reference.absorb(10 + dx, 10 + dy, p, t - ticksBack * 1024)
            }
            for (eventPolarity in 0..1) {
                val expected = network.classifyQuantizedFeatures(reference.features(10, 10, eventPolarity, t))
                assertEquals("dx=$dx dy=$dy back=$ticksBack p=$p centre=$centre", expected, denoiser.logitNumerator128(10, 10, eventPolarity, t))
                cases++
            }
        }
        assertEquals(49 * 71 * 2 * 3 * 2, cases)
    }

    @Test
    fun `table verdict equals the edge-by-edge network on random streams, borders and regressions included`() {
        val network = MlpfEventDenoiser(width = 16, height = 16)
        val random = java.util.Random(20261211)
        for (run in 0 until 12) {
            val w = 9 + random.nextInt(20)
            val h = 7 + random.nextInt(14)
            val denoiser = MlpfEventDenoiser(w, h)
            val reference = ReferenceSurface(w, h)
            // Some runs start just below the signed wrap, so the stream's timestamps turn negative.
            var t = if (run % 4 == 3) Int.MAX_VALUE - 300_000 else random.nextInt(1 shl 28)
            for (k in 0 until 6_000) {
                t += when (random.nextInt(100)) {
                    0 -> -random.nextInt(200_000)
                    in 1..5 -> 50_000 + random.nextInt(100_000)
                    else -> random.nextInt(400)
                }
                val x = random.nextInt(w)
                val y = random.nextInt(h)
                val p = random.nextInt(2)
                val expected = network.classifyQuantizedFeatures(reference.features(x, y, p, t))
                assertEquals("run $run event $k", expected, denoiser.logitNumerator128(x, y, p, t))
                denoiser.absorb(x, y, p, t)
                reference.absorb(x, y, p, t)
            }
        }
    }

    @Test
    fun `filterInPlace keeps the reference verdicts and clears the surface on a regression`() {
        val network = MlpfEventDenoiser(width = 16, height = 16)
        val random = java.util.Random(7)
        val w = 24
        val h = 18
        val denoiser = MlpfEventDenoiser(w, h)
        var reference = ReferenceSurface(w, h)
        var t = 1_000_000
        var previous = Int.MIN_VALUE
        var accepted = 0
        var rejected = 0
        for (k in 0 until 20_000) {
            t += if (random.nextInt(500) == 0) -random.nextInt(100_000) else random.nextInt(300)
            val x = random.nextInt(w)
            val y = random.nextInt(h)
            val p = random.nextInt(2)
            if (previous != Int.MIN_VALUE && t < previous) reference = ReferenceSurface(w, h)
            previous = t
            val expected = network.classifyQuantizedFeatures(reference.features(x, y, p, t)) >= 0
            reference.absorb(x, y, p, t)
            val kept = denoiser.filterInPlace(intArrayOf(pack(x, y, p)), intArrayOf(t), 1)
            assertEquals("event $k", if (expected) 1 else 0, kept)
            if (expected) accepted++ else rejected++
        }
        // Both verdicts occur often enough for the comparison to mean something.
        assertTrue("accepted $accepted rejected $rejected", accepted > 2_000 && rejected > 2_000)
    }

    /** The per-pixel path before 2026-12-11: the 98 features built neighbour by neighbour, x outer and y inner. */
    private class ReferenceSurface(val width: Int, val height: Int) {
        private val ticks = IntArray(width * height) { Int.MIN_VALUE }
        private val polarity = ByteArray(width * height)

        fun absorb(x: Int, y: Int, p: Int, t: Int) {
            ticks[y * width + x] = t ushr 10
            polarity[y * width + x] = (if (p == 1) 1 else -1).toByte()
        }

        fun features(x: Int, y: Int, p: Int, t: Int): IntArray {
            val features = IntArray(98)
            val tick = t ushr 10
            val current = if (p == 1) 7 else -8
            var index = 0
            for (dx in -3..3) for (dy in -3..3) {
                val px = x + dx
                val py = y + dy
                var age = 0
                var signed = 0
                if (px in 0 until width && py in 0 until height) {
                    val previous = ticks[py * width + px]
                    val delta = if (previous == Int.MIN_VALUE) Long.MAX_VALUE else tick.toLong() - previous
                    if (delta in 0 until 64) {
                        age = roundHalfEven((64 - delta.toInt()) * 8, 64).coerceIn(0, 7)
                        signed = if (index == 24) current else if (polarity[py * width + px] > 0) 7 else -8
                    } else if (index == 24) {
                        signed = current
                    }
                }
                features[index] = age
                features[49 + index] = signed
                index++
            }
            return features
        }

        private fun roundHalfEven(numerator: Int, denominator: Int): Int {
            val quotient = numerator / denominator
            val twice = (numerator % denominator) * 2
            return if (twice < denominator || (twice == denominator && quotient % 2 == 0)) quotient else quotient + 1
        }
    }

    private fun pack(x: Int, y: Int, polarity: Int): Int =
        (x shl 11) or (y shl 1) or (polarity and 1)
}
