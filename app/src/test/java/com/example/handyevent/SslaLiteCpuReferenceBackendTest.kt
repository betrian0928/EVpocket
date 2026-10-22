package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test

class SslaLiteCpuReferenceBackendTest {
    @Test
    fun `fixed seed is deterministic and reset restores initial persistent state`() {
        val config = SslaLiteConfig(
            sensorWidth = 48,
            sensorHeight = 48,
            tileSize = 16,
            topK = 1
        )
        val descriptor = descriptor(tileIndex = 4)
        val backend = SslaLiteCpuReferenceBackend(config, weightSeed = 42)

        val first = backend.execute(descriptor)
        val recurrent = backend.execute(descriptor)
        assertFalse(first.headOutputs.contentEquals(recurrent.headOutputs))

        backend.reset()
        val afterReset = backend.execute(descriptor)
        val independent = SslaLiteCpuReferenceBackend(
            config,
            weightSeed = 42
        ).execute(descriptor)

        assertEquals("cpu-reference", first.backendName)
        assertEquals(SslaLiteBackendResult.HEAD_OUTPUT_COUNT, first.headOutputs.size)
        assertNull(first.gpuNanos)
        assertArrayEquals(first.headOutputs, afterReset.headOutputs, 0f)
        assertArrayEquals(first.headOutputs, independent.headOutputs, 0f)
    }

    /**
     * The head bias must come from the tail of this shape's weight array, not from an
     * offset baked in at the default 32-channel/3-layer shape. Zeroing every weight except
     * the trailing head biases makes the expected head output exact: all state stays zero,
     * so each head channel reduces to its own bias.
     */
    @Test
    fun `head bias is read from the tail of the weight array at every shape`() {
        val shapes = listOf(
            12 to 2,
            24 to 2,
            31 to 3,
            32 to 2,
            32 to 3,
            48 to 3,
            96 to 2
        )
        val config = SslaLiteConfig(
            sensorWidth = 48,
            sensorHeight = 48,
            tileSize = 16,
            topK = 1
        )
        for ((channels, layers) in shapes) {
            val backend = SslaLiteCpuReferenceBackend(
                config,
                weightSeed = 42,
                stateChannels = channels,
                layerCount = layers
            )
            val weights = weightsOf(backend)
            weights.fill(0f)
            val headCount = SslaLiteBackendResult.HEAD_OUTPUT_COUNT
            val biasBase = weights.size - headCount
            val sentinels = FloatArray(headCount) { 0.25f + it }
            for (index in 0 until headCount) {
                weights[biasBase + index] = sentinels[index]
            }

            val outputs = backend.execute(descriptor(tileIndex = 4)).headOutputs
            assertEquals("head output size at ${channels}x$layers", headCount, outputs.size)
            for (index in 0 until headCount) {
                val expected =
                    if (index == 0) 1f / (1f + kotlin.math.exp(-sentinels[0])) else sentinels[index]
                assertEquals(
                    "head bias ${index} was not read from the tail at ${channels}x$layers",
                    expected.toDouble(),
                    outputs[index].toDouble(),
                    1e-6
                )
            }
        }
    }

    private fun weightsOf(backend: SslaLiteCpuReferenceBackend): FloatArray {
        val field = SslaLiteCpuReferenceBackend::class.java.getDeclaredField("weights")
        field.isAccessible = true
        return field.get(backend) as FloatArray
    }

    private fun descriptor(tileIndex: Int): SslaLiteDispatchDescriptor =
        SslaLiteDispatchDescriptor(
            sequence = 0,
            windowStartUs = 0,
            windowEndUs = 1_000,
            seedTileIndices = intArrayOf(tileIndex),
            activeTileIndices = intArrayOf(tileIndex),
            features = floatArrayOf(
                1.3862944f,
                0.5f,
                0.25f,
                0.75f,
                0f,
                0f
            ),
            sourceEventCounts = longArrayOf(3L)
        )
}
