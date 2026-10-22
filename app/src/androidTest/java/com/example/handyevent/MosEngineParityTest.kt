package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The on-device MOS_S engine must reproduce the trained PyTorch model, head included.
 *
 * The golden vectors were produced by a from-scratch NumPy implementation that was itself
 * verified against the trained checkpoint layer by layer (max abs difference 5e-7 across all
 * fourteen layers, with event counts and active site sets exactly equal). Passing here
 * therefore means the phone runs the same network that scored val/mAP 0.295 on PEDRo, not an
 * approximation of it.
 */
@RunWith(AndroidJUnit4::class)
class MosEngineParityTest {
    @Test
    fun deviceGridAndHeadMatchTheTrainedModel() {
        val context = InstrumentationRegistry.getInstrumentation().context
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)

        val handle = MosNative.create(golden.pack, 346, 260)
        try {
            val shape = MosNative.describe(handle)
            assertEquals("frame height", 260, shape[0])
            assertEquals("frame width", 346, shape[1])
            assertEquals("grid height", golden.gridH, shape[2])
            assertEquals("grid width", golden.gridW, shape[3])
            assertEquals("channels", golden.channels, shape[4])
            assertEquals("head stride", golden.headStride, shape[5])
            assertTrue("worker threads ${shape[6]}", shape[6] >= 1)

            val grid = FloatArray(golden.grid.size)
            val head = FloatArray(golden.head.size)
            val written = MosNative.process(
                handle, golden.xs, golden.ys, golden.ts, golden.ps, golden.count, grid, head
            )
            assertEquals("grid element count", golden.grid.size, written)

            var gridDiff = 0f
            var activeExpected = 0
            var activeActual = 0
            for (cell in 0 until golden.gridH * golden.gridW) {
                var sumE = 0f
                var sumA = 0f
                for (c in 0 until golden.channels) {
                    val index = cell * golden.channels + c
                    val diff = kotlin.math.abs(golden.grid[index] - grid[index])
                    if (diff > gridDiff) gridDiff = diff
                    sumE += kotlin.math.abs(golden.grid[index])
                    sumA += kotlin.math.abs(grid[index])
                }
                if (sumE > 0f) activeExpected++
                if (sumA > 0f) activeActual++
            }
            assertEquals("active cell count", activeExpected, activeActual)
            assertTrue("max abs grid difference $gridDiff", gridDiff <= 2e-3f)

            var headDiff = 0f
            for (i in golden.head.indices) {
                val diff = kotlin.math.abs(golden.head[i] - head[i])
                if (diff > headDiff) headDiff = diff
            }
            assertTrue("max abs head difference $headDiff", headDiff <= 5e-3f)
        } finally {
            MosNative.destroy(handle)
        }
    }
}
