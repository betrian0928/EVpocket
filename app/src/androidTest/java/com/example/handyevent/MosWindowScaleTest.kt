package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * How window latency scales with the events in it, which is the number that decides how much
 * accuracy the engine can afford: density is what the detector is short of, and the window
 * cap is what limits density.
 *
 * Synthetic clustered events at the model's own geometry -- active patch count, not raw event
 * count, is what the kernel's cost tracks, so a uniform sprinkle would measure the wrong
 * thing. Opt-in: -e runMosWindowScale true
 */
@RunWith(AndroidJUnit4::class)
class MosWindowScaleTest {
    @Test
    fun windowLatencyAgainstEventCount() {
        val arguments = InstrumentationRegistry.getArguments()
        assumeTrue(
            "Pass -e runMosWindowScale true to sweep window sizes",
            arguments.getString("runMosWindowScale", "false").trim().equals("true", true)
        )
        val context = InstrumentationRegistry.getInstrumentation().context
        val appAssets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)

        // Off by default nothing measured here would be comparable: the phases below swing by
        // more than any optimisation under test when the scheduler parks the work on a little
        // core. Pass -e pinLargeCores false to see that spread again.
        val pin = arguments.getString("pinLargeCores", "true").trim().equals("true", true)
        val pinned = if (pin) MosNative.pinToLargeCores() else 0
        Log.i("MosScale", "large cores: $pinned")

        var state = 0x2C0FFEE.toInt()
        fun next(): Int {
            state = state xor (state shl 13); state = state xor (state ushr 17)
            state = state xor (state shl 5); return state
        }

        val counts = intArrayOf(500, 1000, 2000, 4000, 8000, 16000, 32000)
        for (count in counts) {
            val xs = IntArray(count); val ys = IntArray(count)
            val ts = LongArray(count); val ps = IntArray(count)
            var micros = 0L
            for (i in 0 until count) {
                val cluster = (next() and 0x7FFFFFFF) % 5
                if (cluster == 4) {
                    xs[i] = (next() and 0x7FFFFFFF) % 346
                    ys[i] = (next() and 0x7FFFFFFF) % 260
                } else {
                    val cx = intArrayOf(70, 150, 240, 300)[cluster]
                    val cy = intArrayOf(140, 130, 150, 120)[cluster]
                    xs[i] = (cx + (next() and 0x7FFFFFFF) % 61 - 30).coerceIn(0, 345)
                    ys[i] = (cy + (next() and 0x7FFFFFFF) % 161 - 80).coerceIn(0, 259)
                }
                micros += 40_000L / count
                ts[i] = micros
                ps[i] = if (next() and 1 == 0) 1 else -1
            }

            val handle = MosNative.create(golden.pack, 346, 260)
            try {
                val detections = FloatArray(16 * 5)
                val phases = LongArray(8)
                var found = -1
                var best = Long.MAX_VALUE
                var gpu = 0L
                val bestPhases = LongArray(8)
                // Five runs, keep the fastest: the first pays for device and pipeline setup,
                // and the fixed cost is what this is measuring, so noise must not inflate it.
                repeat(5) {
                    found = MosNative.detect(
                        handle, appAssets, xs, ys, ts, ps, count, 0.30f, 16, detections, phases
                    )
                    if (phases[4] < best) {
                        best = phases[4]; gpu = phases[1]
                        // Keep the whole split from the same run: reporting a fastest total
                        // beside phases from a different iteration is how a breakdown stops
                        // adding up.
                        phases.copyInto(bestPhases)
                    }
                }
                Log.i(
                    "MosScale",
                    "$count ev: total ${"%.1f".format(best / 1e6)} = " +
                        "group ${"%.1f".format(bestPhases[0] / 1e6)} + " +
                        "gpu ${"%.1f".format(bestPhases[1] / 1e6)} + " +
                        "setup ${"%.1f".format(bestPhases[2] / 1e6)} + " +
                        "pool ${"%.1f".format(bestPhases[3] / 1e6)} + head ${"%.1f".format(bestPhases[6] / 1e6)}  " +
                        "peak ${"%.3f".format(bestPhases[5] / 1e9)} det $found"
                )
            } catch (t: Throwable) {
                Log.i("MosScale", "$count events: FAILED ${t.message}")
            } finally {
                MosNative.destroy(handle)
            }
        }
    }
}
