package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.abs

/**
 * Cross-implementation check between the Kotlin CPU reference and the PyTorch MOS_S-lite
 * twin (mos_lite/mos_lite.py) that will be trained to produce deployable weights.
 *
 * The CPU reference is already parity-locked to the Vulkan shader on device, so agreeing
 * with it here transitively proves the PyTorch forward matches what the phone executes.
 * Without this, a trained checkpoint could load cleanly and silently compute something
 * else. Expected values were produced by the PyTorch model under the kernel's own
 * seed-generated, fp16-quantised weights.
 */
class SslaLiteTorchParityTest {
    private val features = floatArrayOf(
            3.295836926f, -0.029145803f, 0.857154250f, 0.818275332f, -0.040405437f, -0.323891908f,
            2.890371799f, -0.974438369f, 0.165086612f, 0.344624490f, -0.196647033f, -0.520250618f,
            3.367295742f, -0.025256785f, 0.632333994f, 0.318798810f, 0.695958018f, 0.592871487f,
            2.944438934f, 0.883613288f, 0.020483613f, 0.111661233f, 0.435698360f, -0.872627139f,
            2.708050251f, 0.701590180f, 0.116737269f, 0.083953142f, 0.204128101f, -0.270768702f,
            2.639057398f, 0.459928930f, 0.316367298f, 0.712725937f, 0.104767643f, -0.859954417f,
            3.555348158f, -0.782527864f, 0.157912314f, 0.599543393f, 0.898204803f, -0.361264586f,
            2.197224617f, 0.787808359f, 0.758979559f, 0.055673681f, 0.973346651f, -0.859234810f
    )

    private fun headsFor(stateChannels: Int): FloatArray {
        val activeCount = features.size / SslaLiteDispatchDescriptor.FEATURE_COUNT
        val config = SslaLiteConfig(
            sensorWidth = 64, sensorHeight = 64, tileSize = 16,
            microBatchUs = 1_000, topK = 8
        )
        val backend = SslaLiteCpuReferenceBackend(
            config = config,
            stateChannels = stateChannels,
            layerCount = 2
        )
        val descriptor = SslaLiteDispatchDescriptor(
            sequence = 0L,
            windowStartUs = 0L,
            windowEndUs = 1_000L,
            seedTileIndices = intArrayOf(0),
            activeTileIndices = IntArray(activeCount) { it },
            features = features,
            sourceEventCounts = LongArray(activeCount) { 1L }
        )
        return backend.execute(descriptor).headOutputs
    }

    private fun assertMatches(stateChannels: Int, expected: FloatArray) {
        val actual = headsFor(stateChannels)
        assertEquals(expected.size, actual.size)
        var worst = 0f
        for (index in expected.indices) {
            worst = maxOf(worst, abs(expected[index] - actual[index]))
        }
        // Both sides accumulate in fp32 from identical fp16 weights, so the only spread is
        // summation order across two matvec implementations.
        assertEquals("worst absolute difference $worst", 0f, worst, 2e-5f)
    }

    @Test
    fun `twelve channel head matches the PyTorch twin`() {
        assertMatches(12, floatArrayOf(
            0.520473599f, 0.281714380f, 0.144895509f, -0.084389895f, -0.041369513f,
            0.514636815f, 0.276999950f, 0.125632197f, -0.101280868f, 0.029553957f,
            0.519037545f, 0.219799414f, 0.130788863f, 0.025472850f, -0.107109733f,
            0.522025466f, 0.282329977f, 0.139109313f, -0.018095568f, -0.031936467f,
            0.524232447f, 0.268814355f, 0.151580870f, 0.003796250f, -0.085129455f,
            0.521499753f, 0.286105007f, 0.140278250f, -0.089403272f, -0.012642033f,
            0.513800204f, 0.234041631f, 0.103025526f, -0.052718498f, 0.012515366f,
            0.506411195f, 0.256556720f, 0.091755107f, 0.002692103f, 0.033223569f
        ))
    }

    @Test
    fun `ninety six channel head matches the PyTorch twin`() {
        assertMatches(96, floatArrayOf(
            0.535731852f, -0.134904414f, 0.206585586f, -0.444435835f, 0.546481967f,
            0.550528884f, -0.016901523f, 0.282422185f, -0.454064548f, 0.318610817f,
            0.551486313f, 0.100846358f, 0.146625891f, -0.107885614f, 0.585337043f,
            0.482130855f, -0.188088894f, -0.155093640f, -0.368193090f, 0.314554274f,
            0.508887351f, -0.089292139f, -0.088206947f, -0.283438742f, 0.436010689f,
            0.506013811f, -0.275996476f, 0.024768621f, -0.546984196f, 0.376047552f,
            0.545874476f, 0.008395508f, 0.179018423f, -0.301430076f, 0.319662184f,
            0.445068777f, -0.242915839f, -0.039037108f, -0.278760403f, 0.457214236f
        ))
    }
}
