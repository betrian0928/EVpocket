package com.example.handyevent

import android.os.Bundle
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Attributes the per-dispatch floor.
 *
 * The scheduler's measured cost is `fixed + per-active-tile`, and the fixed part does not
 * shrink when the work does. This test calls the backend directly with a pre-built
 * descriptor, so the only things left in the loop are the JNI copies, command recording,
 * queue submit, fence wait, and readback. Whatever floor survives here is the backend's;
 * whatever is missing relative to the scheduler's floor belongs to descriptor construction.
 */
@RunWith(AndroidJUnit4::class)
class SslaLiteDispatchFloorTest {
    @Test
    fun dispatchFloor() {
        assumeTrue(
            "Pass -e runSslaDispatchFloor true to run the dispatch floor probe",
            argument("runSslaDispatchFloor", "false").equals("true", ignoreCase = true)
        )
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val iterations = argument("iterations", "300").toInt()
        val warmup = argument("warmup", "50").toInt()
        val counts = argument("activeCounts", "1,8,64,512,4096")
            .split(',').map { it.trim().toInt() }.filter { it > 0 }
        val strict = !argument("strictValidation", "true").equals("false", ignoreCase = true)
        val stateChannels = argument("stateChannels", "12").toInt()
        val layerCount = argument("layerCount", "2").toInt()
        val config = SslaLiteConfig(
            sensorWidth = argument("sensorWidth", "346").toInt(),
            sensorHeight = argument("sensorHeight", "260").toInt(),
            tileSize = argument("tileSize", "1").toInt(),
            microBatchUs = 5_000,
            topK = counts.max(),
            deadlineUs = 5_000
        )
        val lines = StringBuilder()
        for (activeCount in counts) {
            val backend = SslaLiteVulkanBackend(
                context, config, stateChannels = stateChannels, layerCount = layerCount
            )
            try {
                if (!strict) backend.setStrictValidation(false)
                val descriptor = descriptorOf(activeCount)
                repeat(warmup) { backend.execute(descriptor) }
                var gpuNanos = 0L
                val started = System.nanoTime()
                repeat(iterations) {
                    val result = backend.execute(descriptor)
                    gpuNanos += result.gpuNanos ?: 0L
                }
                val wallNanos = System.nanoTime() - started
                val perCallUs = wallNanos / 1000.0 / iterations
                val perGpuUs = gpuNanos / 1000.0 / iterations
                val line = "active=$activeCount strict=$strict perCallUs=%.1f gpuUs=%.1f nonGpuUs=%.1f"
                    .format(perCallUs, perGpuUs, perCallUs - perGpuUs)
                lines.append(line).append('\n')
                instrumentation.sendStatus(0, Bundle().apply { putString("floor", line) })
            } finally {
                backend.close()
            }
        }
        instrumentation.sendStatus(0, Bundle().apply { putString("floorSummary", lines.toString()) })
        assertTrue("no measurements", lines.isNotEmpty())
    }

    /** Distinct, strictly increasing tiles so the native contract check passes. */
    private fun descriptorOf(activeCount: Int): SslaLiteDispatchDescriptor {
        val tiles = IntArray(activeCount) { it }
        val features = FloatArray(activeCount * SslaLiteDispatchDescriptor.FEATURE_COUNT) { index ->
            when (index % SslaLiteDispatchDescriptor.FEATURE_COUNT) {
                0 -> 1.3862944f
                1 -> 0.5f
                2 -> 0.25f
                3 -> 0.75f
                else -> 0f
            }
        }
        return SslaLiteDispatchDescriptor(
            sequence = 0,
            windowStartUs = 0,
            windowEndUs = 1_000,
            // The descriptor contract caps active tiles at 9 per seed (one-hop neighborhood),
            // so a synthetic descriptor needs enough seeds to be expressible at all.
            seedTileIndices = IntArray(
                (activeCount + SslaLiteConfig.MAX_ACTIVE_TILES_PER_SEED - 1) /
                    SslaLiteConfig.MAX_ACTIVE_TILES_PER_SEED
            ) { it },
            activeTileIndices = tiles,
            features = features,
            sourceEventCounts = LongArray(activeCount) { 3L }
        )
    }

    private fun argument(name: String, defaultValue: String): String =
        InstrumentationRegistry.getArguments().getString(name, defaultValue).trim()
}
