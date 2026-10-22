package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * What rate can a well-shaped matrix product actually reach on this GPU?
 *
 * The layer kernel gets 128 GFLOP/s at an arithmetic intensity of 0.5 FLOP per byte, because
 * every lane spends a loaded weight on one multiply-accumulate and drops it. Batching the
 * projections across events would raise that intensity -- the projections depend only on the
 * event's feature, not on the recurrent state, so they can be batched without touching the
 * per-event ordering. Whether that is worth a kernel rewrite depends on what this device does
 * with a shape it likes, and the last three optimisations were chosen by reasoning and lost.
 *
 * Shapes are the ones the rewrite would actually issue, one per patch offset, plus a large
 * square to see the ceiling. Opt-in: -e runMosGemmCeiling true
 */
@RunWith(AndroidJUnit4::class)
class MosGemmCeilingTest {
    @Test
    fun gemmCeiling() {
        val arguments = InstrumentationRegistry.getArguments()
        assumeTrue(
            "Pass -e runMosGemmCeiling true to probe the GEMM ceiling",
            arguments.getString("runMosGemmCeiling", "false").trim().equals("true", true)
        )
        val appAssets = InstrumentationRegistry.getInstrumentation().targetContext.assets

        // m = entries in one patch-offset group, k = input width, n = 3 * hidden for the
        // projection or hidden for the output. Entry counts are the measured ones at a
        // 6000-event window, divided by the nine offsets.
        // Kept small and few: an earlier sweep with six shapes and five runs each never
        // returned, and filling operands through mapped memory is slow enough that the setup
        // dominates before the kernel is even reached.
        val shapes = listOf(
            Triple(859, 288, 96) to "layer 13 projection (h=96, in=96)",
            Triple(512, 512, 512) to "512 cube, device ceiling"
        )
        Log.i("MosGemm", "device: " + MosNative.describeFloat16(appAssets))
        for ((shape, label) in shapes) {
            val (m, n, k) = shape
            // The probe returns the fastest of its dispatches, so the iteration count is
            // also a clock sweep: three dispatches take a couple of milliseconds in total,
            // which is not long enough for the governor to leave its idle state, while two
            // hundred keep the GPU busy long enough to reach the clock the live kernel runs
            // at. If the long runs are faster, the short ones were measuring the governor.
            val plan = listOf(
                Triple(0, "fp32 2x2 t32", 20), Triple(1, "fp32 4x4 t32", 20),
                Triple(2, "fp16 2x2 t32", 20), Triple(3, "fp32 4x4 t64", 20),
                Triple(4, "fp32 4x4 t64 vec4", 20), Triple(5, "fp16 4x4 t64 vec4", 20)
            )
            for ((variant, tileName, iterations) in plan) {
                val tile = "$tileName x$iterations"
                val nanos = MosNative.probeGemm(appAssets, m, n, k, iterations, variant)
                if (nanos == -2L) {
                    Log.i("MosGemm", "$label $tile: WRONG RESULT, timing is meaningless")
                    continue
                }
                if (nanos <= 0) {
                    Log.i("MosGemm", "$label $tile: unavailable or no timestamp")
                    continue
                }
                val gflops = 2.0 * m * n * k / nanos
                Log.i(
                    "MosGemm",
                    "$label  $tile  m=$m n=$n k=$k  ${"%.3f".format(nanos / 1e6)} ms  " +
                        "${"%.0f".format(gflops)} GFLOP/s"
                )
            }
        }
    }
}
