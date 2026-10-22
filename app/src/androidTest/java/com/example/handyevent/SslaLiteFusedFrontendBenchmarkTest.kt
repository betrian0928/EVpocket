package com.example.handyevent

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Measures what the GPU frontend costs at deployment geometry: 1280x720, all four stages,
 * 20k-event windows (the 8 MEv/s ingest cap at the 2.5 ms window floor). Reports per-window
 * GPU time and host blocked time for the fused route, and the same windows through the CPU
 * reference route for comparison. Opt-in; results go to logcat tag SslaFusedBench.
 */
@RunWith(AndroidJUnit4::class)
class SslaLiteFusedFrontendBenchmarkTest {
    private val width = 1280
    private val height = 720

    @Test
    fun fusedWindowCostAtCameraGeometry() {
        assumeTrue(
            "Pass -e runSslaFusedBench true to run the fused frontend benchmark",
            InstrumentationRegistry.getArguments()
                .getString("runSslaFusedBench", "false").trim().equals("true", true)
        )
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val stageTiles = SslaLiteLiveEngine.STAGE_TILES
        val stageHidden = SslaLiteLiveEngine.STAGE_HIDDEN
        val eventsPerWindow = 20_000
        val warmup = 4
        val measured = 24

        val backends = Array(stageTiles.size) { scale ->
            val tile = stageTiles[scale]
            SslaLiteVulkanBackend(
                context = context,
                config = SslaLiteConfig(
                    sensorWidth = width, sensorHeight = height, tileSize = tile,
                    microBatchUs = 5_000L, deadlineUs = 5_000L,
                    topK = (1 + (width - 1) / tile) * (1 + (height - 1) / tile),
                    asyncTriggerTiles = 1, asyncMaxAgeUs = 5_000L
                ),
                stateChannels = stageHidden[scale],
                layerCount = SslaLiteLiveEngine.LAYER_COUNT
            ).apply {
                setStrictValidation(false)
                setSpinWaitBudgetNs(0L)
                setFrontendGeometry(1 + (width - 1) / tile, tile, width, height)
            }
        }
        try {
            var state = 0x0BADF00D.toInt()
            fun next(): Int {
                state = state xor (state shl 13); state = state xor (state ushr 17)
                state = state xor (state shl 5); return state
            }
            fun window(index: Int, uniformNoise: Boolean = true): IntArray {
                val xyp = IntArray(eventsPerWindow)
                for (i in 0 until eventsPerWindow) {
                    val cluster = (next() and 0x7FFFFFFF) % (if (uniformNoise) 5 else 4)
                    val x: Int; val y: Int
                    if (cluster == 4) {
                        x = (next() and 0x7FFFFFFF) % width
                        y = (next() and 0x7FFFFFFF) % height
                    } else {
                        val cx = intArrayOf(160, 480, 800, 1120)[cluster] + index * 5
                        val cy = intArrayOf(120, 360, 600, 240)[cluster] - index * 3
                        x = (cx + (next() and 0x7FFFFFFF) % 65 - 32).coerceIn(0, width - 1)
                        y = (cy + (next() and 0x7FFFFFFF) % 65 - 32).coerceIn(0, height - 1)
                    }
                    xyp[i] = (x shl 11) or (y shl 1) or (next() and 1)
                }
                return xyp
            }

            val ids = Array(backends.size) { IntArray(backends[it].maxActiveTileBudget) }
            val heads = Array(backends.size) {
                FloatArray(backends[it].maxActiveTileBudget * SslaLiteBackendResult.HEAD_OUTPUT_COUNT)
            }
            val stats = LongArray(2)
            val gpuPerWindow = LongArray(measured)
            val hostPerWindow = LongArray(measured)
            val wallPerWindow = LongArray(measured)
            val activeCounts = IntArray(backends.size)

            for (round in 0 until warmup + measured) {
                val xyp = window(round)
                val wallStart = System.nanoTime()
                // The live engine's shape: submit all four stages back to back, then
                // harvest all four. GPU work across stages overlaps.
                for (scale in backends.indices) backends[scale].beginExecuteEvents(xyp, eventsPerWindow)
                var gpu = 0L; var host = 0L
                for (scale in backends.indices) {
                    val active = backends[scale].finishExecuteEvents(ids[scale], heads[scale], stats)
                    if (stats[0] >= 0) gpu += stats[0]
                    host += stats[1]
                    activeCounts[scale] = active
                }
                if (round >= warmup) {
                    gpuPerWindow[round - warmup] = gpu
                    hostPerWindow[round - warmup] = host
                    wallPerWindow[round - warmup] = System.nanoTime() - wallStart
                }
            }

            fun p(sorted: LongArray, q: Double): Long =
                sorted[((sorted.size - 1) * q).toInt()]
            gpuPerWindow.sort(); hostPerWindow.sort(); wallPerWindow.sort()
            Log.i(
                TAG,
                "fused 1280x720 ${eventsPerWindow}ev/win x4stages (20% uniform noise): " +
                    "gpuSum p50=${gpuPerWindow[measured / 2] / 1000}us " +
                    "p95=${p(gpuPerWindow, 0.95) / 1000}us; " +
                    "hostBlocked p50=${hostPerWindow[measured / 2] / 1000}us " +
                    "p95=${p(hostPerWindow, 0.95) / 1000}us; " +
                    "wall p50=${wallPerWindow[measured / 2] / 1000}us " +
                    "p95=${p(wallPerWindow, 0.95) / 1000}us; " +
                    "activeTiles=${activeCounts.joinToString("/")}"
            )

            // Cluster-only variant: what a real thinned scene looks like -- events pile on
            // moving structure instead of spraying the whole grid. Active tiles, not event
            // count, are the GPU cost driver; this bounds the realistic end.
            for (round in 0 until warmup + measured) {
                val xyp = window(round, uniformNoise = false)
                val wallStart = System.nanoTime()
                for (scale in backends.indices) backends[scale].beginExecuteEvents(xyp, eventsPerWindow)
                var gpu = 0L
                for (scale in backends.indices) {
                    val active = backends[scale].finishExecuteEvents(ids[scale], heads[scale], stats)
                    if (stats[0] >= 0) gpu += stats[0]
                    activeCounts[scale] = active
                }
                if (round >= warmup) {
                    gpuPerWindow[round - warmup] = gpu
                    wallPerWindow[round - warmup] = System.nanoTime() - wallStart
                }
            }
            gpuPerWindow.sort(); wallPerWindow.sort()
            Log.i(
                TAG,
                "fused cluster-only windows: gpuSum p50=${gpuPerWindow[measured / 2] / 1000}us " +
                    "p95=${p(gpuPerWindow, 0.95) / 1000}us; " +
                    "wall p50=${wallPerWindow[measured / 2] / 1000}us; " +
                    "activeTiles=${activeCounts.joinToString("/")}"
            )
            // Comparison term: the CPU work the fused route removed -- the native pyramid's
            // per-event accumulate plus reduce/fetch on the identical windows. (The fused
            // route's CPU-side replacement is one 80 KB arraycopy per window.)
            val pyramidHandle = SslaLiteNativePyramid.create(width, height, stageTiles[0], stageTiles.size)
            try {
                val sink = SslaLiteScalePyramid(
                    width, height, baseTileSize = stageTiles[0], scaleCount = stageTiles.size
                ).sinkFor()
                val batchRange = LongArray(2)
                val ts = IntArray(eventsPerWindow) { it }
                val cpuPerWindow = LongArray(measured)
                for (round in 0 until warmup + measured) {
                    val xyp = window(round + 1000)
                    val start = System.nanoTime()
                    SslaLiteNativePyramid.accumulate(pyramidHandle, xyp, ts, eventsPerWindow, batchRange)
                    SslaLiteNativePyramid.reduce(pyramidHandle)
                    for (scale in stageTiles.indices) {
                        val rows = sink[scale]
                        rows.rowCount = SslaLiteNativePyramid.fetch(
                            pyramidHandle, scale,
                            rows.tileIndices, rows.counts, rows.polaritySums,
                            rows.localXSums, rows.localYSums, rows.minTimestampsUs
                        )
                    }
                    SslaLiteNativePyramid.resetWindow(pyramidHandle)
                    if (round >= warmup) cpuPerWindow[round - warmup] = System.nanoTime() - start
                }
                cpuPerWindow.sort()
                Log.i(
                    TAG,
                    "cpu pyramid same windows: accumulate+reduce+fetch " +
                        "p50=${cpuPerWindow[measured / 2] / 1000}us " +
                        "p95=${p(cpuPerWindow, 0.95) / 1000}us per window"
                )
            } finally {
                runCatching { SslaLiteNativePyramid.destroy(pyramidHandle) }
            }
        } finally {
            for (backend in backends) runCatching { backend.close() }
        }
    }

    private companion object { const val TAG = "SslaFusedBench" }
}
