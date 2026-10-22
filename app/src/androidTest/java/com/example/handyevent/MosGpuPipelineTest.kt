package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The whole window with the attention layers on the GPU must still land on the trained
 * model's feature grid, and the phase split says what to move onto the GPU next.
 */
@RunWith(AndroidJUnit4::class)
class MosGpuPipelineTest {
    @Test
    fun gpuPipelineMatchesTheTrainedModelAndReportsItsSplit() {
        val context = InstrumentationRegistry.getInstrumentation().context
        val appAssets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)
        val pack = golden.pack
        val count = golden.count
        val xs = golden.xs; val ys = golden.ys; val ts = golden.ts; val ps = golden.ps
        val expected = golden.grid

        val handle = MosNative.create(pack, 346, 260)
        try {
            val actual = FloatArray(expected.size)
            val head = FloatArray(golden.head.size)
            val phases = LongArray(8)
            // First call pays for device, pipelines and weight upload; measure the second.
            MosNative.processGpu(handle, appAssets, xs, ys, ts, ps, count, actual, head, phases)
            MosNative.reset(handle)
            val written = MosNative.processGpu(
                handle, appAssets, xs, ys, ts, ps, count, actual, head, phases
            )
            assertEquals("grid element count", expected.size, written)

            var maxDiff = 0f
            for (i in expected.indices) {
                val diff = kotlin.math.abs(expected[i] - actual[i])
                if (diff > maxDiff) maxDiff = diff
            }
            var headDiff = 0f
            for (i in golden.head.indices) {
                val diff = kotlin.math.abs(golden.head[i] - head[i])
                if (diff > headDiff) headDiff = diff
            }
            val ms = { n: Long -> "%.2f".format(n / 1e6) }
            Log.i(
                "MosGpuPipe",
                "$count events: total ${ms(phases[4])} ms = grouping ${ms(phases[0])} + " +
                    "gpu ${ms(phases[1])} + setup ${ms(phases[2])} + " +
                    "poolDrop ${ms(phases[3])}; grid ${"%.3e".format(maxDiff)} head ${"%.3e".format(headDiff)}"
            )
            assertTrue(
                "GPU pipeline vs trained model max abs difference $maxDiff (head $headDiff)",
                maxDiff <= 2e-3f && headDiff <= 5e-3f
            )
        } finally {
            MosNative.destroy(handle)
        }
    }
}
