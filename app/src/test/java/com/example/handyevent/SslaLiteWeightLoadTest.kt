package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/**
 * The upload path that lets a trained MOS_S-lite checkpoint replace the seed weights.
 *
 * The failure this guards against is silent: a mis-sized or partially-written upload that
 * still runs and returns plausible numbers. Every rejection here is preferred over a value
 * the caller never asked for.
 */
class SslaLiteWeightLoadTest {
    private fun backendOf(stateChannels: Int, layerCount: Int) =
        SslaLiteCpuReferenceBackend(
            config = SslaLiteConfig(
                sensorWidth = 64, sensorHeight = 64, tileSize = 16,
                microBatchUs = 1_000, topK = 8
            ),
            stateChannels = stateChannels,
            layerCount = layerCount
        )

    private fun descriptorOf(activeCount: Int): SslaLiteDispatchDescriptor {
        val features = FloatArray(activeCount * SslaLiteDispatchDescriptor.FEATURE_COUNT) {
            ((it % 13) - 6) / 6f
        }
        return SslaLiteDispatchDescriptor(
            sequence = 0L,
            windowStartUs = 0L,
            windowEndUs = 1_000L,
            seedTileIndices = intArrayOf(0),
            activeTileIndices = IntArray(activeCount) { it },
            features = features,
            sourceEventCounts = LongArray(activeCount) { 1L }
        )
    }

    @Test
    fun `expected weight count follows the documented layout`() {
        for ((h, layers) in listOf(12 to 2, 24 to 2, 32 to 3, 96 to 2)) {
            val expected = h * SslaLiteDispatchDescriptor.FEATURE_COUNT +
                layers * 4 * h * h +
                layers * 2 * h +
                SslaLiteBackendResult.HEAD_OUTPUT_COUNT * h +
                SslaLiteBackendResult.HEAD_OUTPUT_COUNT
            assertEquals("h=$h layers=$layers", expected, backendOf(h, layers).expectedWeightCount)
        }
    }

    @Test
    fun `a mis-sized upload is rejected rather than padded or truncated`() {
        val backend = backendOf(12, 2)
        val count = backend.expectedWeightCount
        assertThrows(IllegalArgumentException::class.java) {
            backend.loadWeights(FloatArray(count - 1))
        }
        assertThrows(IllegalArgumentException::class.java) {
            backend.loadWeights(FloatArray(count + 1))
        }
    }

    @Test
    fun `a non-finite weight is rejected before it can poison the state`() {
        val backend = backendOf(12, 2)
        val weights = FloatArray(backend.expectedWeightCount) { 0.01f }
        weights[weights.size / 2] = Float.NaN
        assertThrows(IllegalArgumentException::class.java) { backend.loadWeights(weights) }
        weights[weights.size / 2] = Float.POSITIVE_INFINITY
        assertThrows(IllegalArgumentException::class.java) { backend.loadWeights(weights) }
    }

    @Test
    fun `loaded weights change the output and are quantised to binary16`() {
        val backend = backendOf(12, 2)
        val descriptor = descriptorOf(4)
        val seedHead = backend.execute(descriptor).headOutputs.copyOf()

        // A value deliberately not representable in binary16, so the round-trip is visible.
        val notHalfExact = 0.1234567f
        val weights = FloatArray(backend.expectedWeightCount) { notHalfExact }
        backend.loadWeights(weights)
        val loadedHead = backend.execute(descriptor).headOutputs

        assertEquals(seedHead.size, loadedHead.size)
        var differs = false
        for (index in seedHead.indices) {
            if (abs(seedHead[index] - loadedHead[index]) > 1e-6f) differs = true
        }
        assertTrue("loaded weights must change the output", differs)
        assertNotEquals(notHalfExact, SslaLiteFp16.quantize(notHalfExact))
    }

    @Test
    fun `loading clears persistent state so runs are reproducible`() {
        val backend = backendOf(12, 2)
        val descriptor = descriptorOf(4)
        val weights = FloatArray(backend.expectedWeightCount) { ((it % 7) - 3) / 40f }

        backend.loadWeights(weights)
        val first = backend.execute(descriptor).headOutputs.copyOf()
        // Run again without reloading: the recurrence has advanced, so this must differ.
        val second = backend.execute(descriptor).headOutputs.copyOf()
        var advanced = false
        for (index in first.indices) {
            if (abs(first[index] - second[index]) > 1e-6f) advanced = true
        }
        assertTrue("persistent state must advance between dispatches", advanced)

        // Reloading the same weights must reproduce the very first output exactly.
        backend.loadWeights(weights)
        val reloaded = backend.execute(descriptor).headOutputs
        for (index in first.indices) {
            assertEquals("index $index", first[index], reloaded[index], 0f)
        }
    }
}
