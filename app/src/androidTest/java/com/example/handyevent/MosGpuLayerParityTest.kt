package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * The Vulkan MosAttention kernel must reproduce the CPU reference, which is itself held to
 * the trained PyTorch model. Both sides receive identical grouping and start from a zeroed
 * state, so any difference is the kernel's alone.
 */
@RunWith(AndroidJUnit4::class)
class MosGpuLayerParityTest {
    @Test
    fun gpuLayerMatchesTheCpuReference() {
        // Pack and golden vectors ship in the test APK; the compiled shader ships in the
        // app APK, so the kernel must be handed the target context's assets.
        val context = InstrumentationRegistry.getInstrumentation().context
        val appAssets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        assumeTrue(MosGolden.MISSING, MosGolden.isAvailable(context))
        val golden = MosGolden.load(context)
        val pack = golden.pack
        val count = golden.count
        val gridH = golden.gridH; val gridW = golden.gridW; val channels = golden.channels
        val xs = golden.xs; val ys = golden.ys; val ts = golden.ts; val ps = golden.ps

        val stats = LongArray(8)
        // Bisect on event count first: a k=3 layer with one event exercises the nine offsets
        // without any patch ever seeing two events, which separates a wrong projection from
        // a wrong ordering.
        for (n in intArrayOf(1, 2, 5, 20, 100, 400)) {
            val handle = MosNative.create(pack, 346, 260)
            try {
                MosNative.compareLayerOnGpu(handle, appAssets, 1, xs, ys, ts, ps, n, stats)
                Log.i("MosGpu", "bisect layer1 n=$n maxAbsDiff ${"%.3e".format(stats[0] / 1e9)} " +
                    "selfDiff ${"%.3e".format(stats[5] / 1e9)} " +
                    "patches ${stats[3]} entries ${stats[4]}")
            } finally { MosNative.destroy(handle) }
        }

        // Every MosAttention layer: 0 is the kernel-size-1 case, 13 is the widest.
        val layers = intArrayOf(0, 1, 4, 5, 8, 9, 12, 13)
        for (layer in layers) {
            val handle = MosNative.create(pack, 346, 260)
            try {
                MosNative.compareLayerOnGpu(
                    handle, appAssets, layer, xs, ys, ts, ps, count, stats
                )
                val maxDiff = stats[0] / 1e9
                Log.i(
                    "MosGpu",
                    "layer $layer: maxAbsDiff ${"%.3e".format(maxDiff)}  " +
                        "gpu ${"%.3f".format(stats[1] / 1e6)} ms (scan ${"%.3f".format(stats[6] / 1e6)} " +
                        "out ${"%.3f".format(stats[7] / 1e6)})  events ${stats[2]}  " +
                        "patches ${stats[3]}  entries ${stats[4]}"
                )
                assertTrue("layer $layer produced no work", stats[4] > 0)
                assertTrue(
                    "layer $layer GPU/CPU max abs difference $maxDiff",
                    maxDiff <= 2e-3
                )
            } finally {
                MosNative.destroy(handle)
            }
        }
    }
}
