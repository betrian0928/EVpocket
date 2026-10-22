package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * What does carrying the recurrent state across windows actually do?
 *
 * The question matters because it decides what this system can honestly be called. MOS_S is
 * trained as a 40 ms window integrator -- its scan primitive takes no initial state and
 * starts from zero every forward -- so windows are the model's boundary, not the engine's.
 * Running continuously anyway would be outside the training distribution, and "we did it and
 * nothing broke" is not evidence. This measures the size of the effect rather than assuming
 * it either way.
 *
 * The golden window is split into consecutive sub-windows and replayed twice: each from zero,
 * then each continuing from the last. If the two agree, carrying state buys nothing and the
 * window boundary is free. If they diverge, continuity is a real change and would need its
 * own accuracy measurement before anyone claimed it helps.
 *
 * Opt-in: -e runMosStateContinuity true
 */
@RunWith(AndroidJUnit4::class)
class MosStateContinuityTest {
    @Test
    fun carryingStateAcrossWindows() {
        val arguments = InstrumentationRegistry.getArguments()
        assumeTrue(
            "Pass -e runMosStateContinuity true to measure cross-window state",
            arguments.getString("runMosStateContinuity", "false").trim().equals("true", true)
        )
        val context = InstrumentationRegistry.getInstrumentation().context
        val appAssets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)

        val chunks = 4
        val per = golden.count / chunks
        val headSize = golden.head.size
        val gridSize = golden.grid.size

        fun run(keepState: Boolean): Pair<FloatArray, FloatArray> {
            val handle = MosNative.create(golden.pack, 346, 260)
            try {
                val grid = FloatArray(gridSize)
                val head = FloatArray(headSize)
                val phases = LongArray(8)
                for (c in 0 until chunks) {
                    val from = c * per
                    val n = if (c == chunks - 1) golden.count - from else per
                    val xs = golden.xs.copyOfRange(from, from + n)
                    val ys = golden.ys.copyOfRange(from, from + n)
                    val ts = golden.ts.copyOfRange(from, from + n)
                    val ps = golden.ps.copyOfRange(from, from + n)
                    if (keepState) {
                        MosNative.processGpuKeepingState(
                            handle, appAssets, xs, ys, ts, ps, n, grid, head, phases
                        )
                    } else {
                        MosNative.processGpu(
                            handle, appAssets, xs, ys, ts, ps, n, grid, head, phases
                        )
                    }
                }
                return grid to head
            } finally {
                MosNative.destroy(handle)
            }
        }

        val (gridReset, headReset) = run(keepState = false)
        val (gridKeep, headKeep) = run(keepState = true)

        var gridDiff = 0f
        var gridScale = 0f
        for (i in gridReset.indices) {
            gridDiff = maxOf(gridDiff, kotlin.math.abs(gridReset[i] - gridKeep[i]))
            gridScale = maxOf(gridScale, kotlin.math.abs(gridReset[i]))
        }
        var objDiff = 0f
        var peakReset = 0f
        var peakKeep = 0f
        val channels = golden.headChannels
        for (cell in 0 until headReset.size / channels) {
            val r = headReset[cell * channels + 4]
            val k = headKeep[cell * channels + 4]
            objDiff = maxOf(objDiff, kotlin.math.abs(r - k))
            peakReset = maxOf(peakReset, 1f / (1f + kotlin.math.exp(-r)))
            peakKeep = maxOf(peakKeep, 1f / (1f + kotlin.math.exp(-k)))
        }
        Log.i(
            "MosContinuity",
            "$chunks consecutive windows of ~$per events: " +
                "grid maxAbsDiff ${"%.4f".format(gridDiff)} against a range of " +
                "${"%.3f".format(gridScale)}; objectness logit maxAbsDiff " +
                "${"%.4f".format(objDiff)}; peak objectness reset " +
                "${"%.4f".format(peakReset)} vs carried ${"%.4f".format(peakKeep)}"
        )
    }
}
