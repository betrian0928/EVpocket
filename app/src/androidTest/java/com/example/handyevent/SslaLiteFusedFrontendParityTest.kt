package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * The GPU frontend (scatter -> 3x3 featureCompact -> indirect layer/head) must reproduce
 * the CPU reference route (Kotlin pyramid -> scheduler buildDescriptor -> the same Vulkan
 * kernel) on every stage shape, across windows, so persistent state advances identically.
 *
 * The two routes share the layer arithmetic byte for byte; what this test actually pins is
 * the frontend: binning, the count-weighted merge, edge-clipped centroids, the rel offsets,
 * ln(1+count), and the atomic compaction feeding the indirect dispatches. Features travel
 * fp32 with integer-atomic sums on the GPU against Kotlin double merges, so the comparison
 * carries a small tolerance instead of the descriptor route's bit-exact one.
 */
@RunWith(AndroidJUnit4::class)
class SslaLiteFusedFrontendParityTest {
    private val width = 160
    private val height = 120
    private val headTolerance = 5e-3f

    @Test
    fun fusedHeadsMatchTheCpuReferenceRouteOnAllStages() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val stageTiles = SslaLiteLiveEngine.STAGE_TILES
        val stageHidden = SslaLiteLiveEngine.STAGE_HIDDEN

        // One event stream, shared by every stage and both routes.
        val windows = buildWindows()

        for (scale in stageTiles.indices) {
            val tile = stageTiles[scale]
            val tilesX = 1 + (width - 1) / tile
            val tilesY = 1 + (height - 1) / tile
            val config = SslaLiteConfig(
                sensorWidth = width,
                sensorHeight = height,
                tileSize = tile,
                microBatchUs = 5_000L,
                deadlineUs = 5_000L,
                topK = tilesX * tilesY,
                asyncTriggerTiles = 1,
                asyncMaxAgeUs = 5_000L
            )
            val fused = SslaLiteVulkanBackend(
                context = context,
                config = config,
                stateChannels = stageHidden[scale],
                layerCount = SslaLiteLiveEngine.LAYER_COUNT
            )
            val reference = SslaLiteVulkanBackend(
                context = context,
                config = config,
                stateChannels = stageHidden[scale],
                layerCount = SslaLiteLiveEngine.LAYER_COUNT
            )
            try {
                fused.setFrontendGeometry(tilesX, tile, width, height)
                val scheduler = SslaLiteScheduler(
                    config = config,
                    backend = reference,
                    strictOutputValidation = true
                )
                val pyramid = SslaLiteScalePyramid(
                    width, height, baseTileSize = stageTiles[0], scaleCount = stageTiles.size
                )
                val sink = pyramid.sinkFor()
                val idsOut = IntArray(fused.maxActiveTileBudget)
                val headOut = FloatArray(
                    fused.maxActiveTileBudget * SslaLiteBackendResult.HEAD_OUTPUT_COUNT
                )
                val statsOut = LongArray(2)

                for ((windowIndex, window) in windows.withIndex()) {
                    // CPU reference route.
                    pyramid.accumulate(window.xyp, window.tsLong, window.count)
                    pyramid.emitAndReset(sink)
                    val rows = sink[scale]
                    val results = ArrayList<SslaLiteDispatchResult>()
                    results += scheduler.offerTileAggregates(
                        rows.tileIndices, rows.counts, rows.polaritySums,
                        rows.localXSums, rows.localYSums, rows.minTimestampsUs,
                        rows.rowCount, window.tsLong[window.count - 1]
                    )
                    scheduler.completeInFlight()?.let { results += it }
                    assertEquals(
                        "scale $scale window $windowIndex: reference route dispatch count",
                        1, results.size
                    )
                    val referenceResult = results.single()
                    assertTrue(referenceResult.backendResult.success)
                    val referenceHeads = HashMap<Int, FloatArray>()
                    val refTiles = referenceResult.descriptor.activeTileIndices
                    val refHead = referenceResult.backendResult.headOutputs
                    for (index in refTiles.indices) {
                        referenceHeads[refTiles[index]] = FloatArray(5) { refHead[index * 5 + it] }
                    }

                    // Fused route, same raw events.
                    fused.beginExecuteEvents(window.xyp, window.count)
                    val active = fused.finishExecuteEvents(idsOut, headOut, statsOut)

                    assertEquals(
                        "scale $scale window $windowIndex: active tile count",
                        referenceHeads.size, active
                    )
                    for (index in 0 until active) {
                        val tileId = idsOut[index]
                        val expected = referenceHeads[tileId]
                        assertTrue(
                            "scale $scale window $windowIndex: fused tile $tileId " +
                                "not active on the reference route",
                            expected != null
                        )
                        for (channel in 0 until 5) {
                            val got = headOut[index * 5 + channel]
                            val want = expected!![channel]
                            assertTrue(
                                "scale $scale window $windowIndex tile $tileId " +
                                    "channel $channel: fused $got vs reference $want",
                                kotlin.math.abs(got - want) <= headTolerance
                            )
                        }
                    }
                }
            } finally {
                fused.close()
                reference.close()
            }
        }
    }

    private class Window(val xyp: IntArray, val tsLong: LongArray, val count: Int)

    /** Deterministic clustered events: three moving hotspots plus background noise, so the
     *  3x3 merge, edge clipping and the multi-tile slot path all see real structure. */
    private fun buildWindows(): List<Window> {
        var state = 0x5EEDCAFE.toInt()
        fun next(): Int {
            state = state xor (state shl 13); state = state xor (state ushr 17)
            state = state xor (state shl 5); return state
        }
        var timestamp = 1_000L
        return List(3) { window ->
            val count = 4_000
            val xyp = IntArray(count)
            val tsLong = LongArray(count)
            for (index in 0 until count) {
                val cluster = (next() and 0x7FFFFFFF) % 4
                val x: Int
                val y: Int
                if (cluster == 3) {
                    x = (next() and 0x7FFFFFFF) % width
                    y = (next() and 0x7FFFFFFF) % height
                } else {
                    val cx = intArrayOf(12, 80, 150)[cluster] + window * 3
                    val cy = intArrayOf(10, 60, 110)[cluster] - window * 2
                    x = (cx + (next() and 0x7FFFFFFF) % 13 - 6).coerceIn(0, width - 1)
                    y = (cy + (next() and 0x7FFFFFFF) % 13 - 6).coerceIn(0, height - 1)
                }
                xyp[index] = (x shl 11) or (y shl 1) or (next() and 1)
                timestamp += 1L
                tsLong[index] = timestamp
            }
            timestamp += 5_000L
            Window(xyp, tsLong, count)
        }
    }
}
