package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The camera is 1280x720 and the model was trained at 346x260. The model's receptive fields
 * are in pixels, so the sensor stream has to be mapped, not merely relabelled -- a person at
 * 720p spans three and a half times more pixels than the three pooling stages can reach.
 *
 * What this pins down is that the mapping is the only thing that changes: the same scene,
 * presented at either resolution, has to produce the same detector state. If it did not, no
 * accuracy measured on PEDRo would carry over to the phone.
 */
@RunWith(AndroidJUnit4::class)
class MosResolutionMappingTest {
    @Test
    fun sensorResolutionIsMappedNotRelabelled() {
        val context = InstrumentationRegistry.getInstrumentation().context
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)

        val sensorW = 1280
        val sensorH = 720
        val native = MosNative.create(golden.pack, 346, 260)
        val mapped = MosNative.create(golden.pack, sensorW, sensorH)
        try {
            val nativeShape = MosNative.describe(native)
            assertEquals("native crop is the whole frame", 0, nativeShape[7])
            assertEquals(0, nativeShape[8])
            assertEquals(346, nativeShape[9])
            assertEquals(260, nativeShape[10])

            val shape = MosNative.describe(mapped)
            val cropX0 = shape[7]; val cropY0 = shape[8]
            val cropW = shape[9]; val cropH = shape[10]
            Log.i("MosCrop", "1280x720 -> crop ${cropW}x$cropH at ($cropX0,$cropY0), " +
                "keeping ${"%.1f".format(100.0 * cropW / sensorW)}% of the width")
            // Largest centre crop carrying the model's 346:260 aspect: full height, and the
            // outer width trimmed away.
            assertEquals("crop height is the full sensor height", sensorH, cropH)
            assertEquals("crop width", 958, cropW)
            assertEquals("crop is centred", (sensorW - cropW) / 2, cropX0)
            assertEquals(0, cropY0)

            // Place each model pixel at the centre of the sensor block that maps onto it, so
            // the mapping round-trips, then check both engines agree.
            val sx = IntArray(golden.count)
            val sy = IntArray(golden.count)
            for (i in 0 until golden.count) {
                sx[i] = cropX0 + ((golden.xs[i] * 2 + 1) * cropW) / (2 * 346)
                sy[i] = cropY0 + ((golden.ys[i] * 2 + 1) * cropH) / (2 * 260)
            }

            val direct = FloatArray(golden.grid.size)
            val viaSensor = FloatArray(golden.grid.size)
            MosNative.process(
                native, golden.xs, golden.ys, golden.ts, golden.ps, golden.count, direct, null
            )
            MosNative.process(
                mapped, sx, sy, golden.ts, golden.ps, golden.count, viaSensor, null
            )

            var maxDiff = 0f
            var activeDirect = 0
            var activeMapped = 0
            for (cell in 0 until golden.gridH * golden.gridW) {
                var sumD = 0f
                var sumM = 0f
                for (c in 0 until golden.channels) {
                    val index = cell * golden.channels + c
                    val diff = kotlin.math.abs(direct[index] - viaSensor[index])
                    if (diff > maxDiff) maxDiff = diff
                    sumD += kotlin.math.abs(direct[index])
                    sumM += kotlin.math.abs(viaSensor[index])
                }
                if (sumD > 0f) activeDirect++
                if (sumM > 0f) activeMapped++
            }
            Log.i("MosCrop", "active cells direct $activeDirect mapped $activeMapped, " +
                "maxAbsDiff ${"%.3e".format(maxDiff)}")
            assertEquals("mapping changed which cells are active", activeDirect, activeMapped)
            assertTrue("grids differ by $maxDiff after the resolution round trip",
                maxDiff <= 2e-3f)
        } finally {
            MosNative.destroy(native)
            MosNative.destroy(mapped)
        }
    }
}
