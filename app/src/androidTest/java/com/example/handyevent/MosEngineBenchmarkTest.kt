package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** What one micro-batch of the real MOS_S costs on the phone CPU. Tag: MosBench. */
@RunWith(AndroidJUnit4::class)
class MosEngineBenchmarkTest {
    @Test
    fun windowCost() {
        assumeTrue(
            "Pass -e runMosBench true to run the MOS_S CPU benchmark",
            InstrumentationRegistry.getArguments()
                .getString("runMosBench", "false").trim().equals("true", true)
        )
        val context = InstrumentationRegistry.getInstrumentation().context
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)
        val pack = golden.pack
        val count = golden.count
        val gridH = golden.gridH; val gridW = golden.gridW; val channels = golden.channels
        val xs = golden.xs; val ys = golden.ys; val ts = golden.ts; val ps = golden.ps

        val handle = MosNative.create(pack, 346, 260)
        try {
            val threads = MosNative.describe(handle).getOrElse(6) { -1 }
            val grid = FloatArray(gridH * gridW * channels)
            repeat(3) { MosNative.process(handle, xs, ys, ts, ps, count, grid, null) }
            val runs = 12
            val samples = LongArray(runs)
            for (r in 0 until runs) {
                val started = System.nanoTime()
                MosNative.process(handle, xs, ys, ts, ps, count, grid, null)
                samples[r] = System.nanoTime() - started
            }
            samples.sort()
            val p50 = samples[runs / 2] / 1_000_000.0
            val p95 = samples[(runs * 95) / 100] / 1_000_000.0
            val perEvent = samples[runs / 2].toDouble() / count
            Log.i(
                "MosBench",
                "MOS_S CPU ($threads threads): $count events -> p50 ${"%.1f".format(p50)} ms, " +
                    "p95 ${"%.1f".format(p95)} ms, ${"%.0f".format(perEvent)} ns/event; " +
                    "sustainable rate ${"%.0f".format(1e9 / perEvent / 1000)} kEv/s"
            )
        } finally {
            MosNative.destroy(handle)
        }
    }
}
