package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The pyramid claims exactness: a scheduler fed derived aggregates must produce
 * bit-identical descriptors to one that aggregated the raw events itself. These tests hold
 * it to that, at every scale, including edge tiles where the grids do not divide evenly.
 */
class SslaLiteScalePyramidTest {
    private val sensorWidth = 70   // deliberately not divisible by 8, 16 or 32
    private val sensorHeight = 52

    private fun events(seed: Int, count: Int): Triple<IntArray, IntArray, LongArray> {
        var state = seed
        fun next(): Int {
            state = state xor (state shl 13); state = state xor (state ushr 17)
            state = state xor (state shl 5); return state
        }
        val xyp = IntArray(count)
        val tsInt = IntArray(count)
        val tsLong = LongArray(count)
        var t = 0
        for (index in 0 until count) {
            val x = (next() and 0x7FFFFFFF) % sensorWidth
            val y = (next() and 0x7FFFFFFF) % sensorHeight
            val p = next() and 1
            xyp[index] = (x shl 11) or (y shl 1) or p
            t += 1 + ((next() and 0x7FFFFFFF) % 3)
            tsInt[index] = t
            tsLong[index] = t.toLong()
        }
        return Triple(xyp, tsInt, tsLong)
    }

    private fun drainedDescriptors(
        scheduler: SslaLiteScheduler
    ): List<SslaLiteDispatchDescriptor> = scheduler.drainBacklog().map { it.descriptor }

    @Test
    fun `pyramid-fed schedulers match event-fed schedulers bit for bit at every scale`() {
        val (xyp, tsInt, tsLong) = events(seed = 0x1234567, count = 4_000)
        val pyramid = SslaLiteScalePyramid(sensorWidth, sensorHeight)
        pyramid.accumulate(xyp, tsLong, xyp.size)
        val sink = pyramid.sinkFor()
        pyramid.emitAndReset(sink)

        for (scale in 0 until pyramid.scaleCount) {
            val tile = pyramid.tileSize(scale)
            fun config() = SslaLiteConfig(
                sensorWidth = sensorWidth, sensorHeight = sensorHeight, tileSize = tile,
                microBatchUs = 1_000_000, topK = pyramid.tilesX[scale] * pyramid.tilesY[scale]
            )
            val direct = SslaLiteScheduler(config(), SslaLiteCpuReferenceBackend(config()))
            direct.offer(xyp, tsInt, xyp.size)
            val fed = SslaLiteScheduler(config(), SslaLiteCpuReferenceBackend(config()))
            val rows = sink[scale]
            fed.offerTileAggregates(
                rows.tileIndices, rows.counts, rows.polaritySums,
                rows.localXSums, rows.localYSums, rows.minTimestampsUs,
                rows.rowCount, tsLong.last()
            )

            val expected = drainedDescriptors(direct)
            val actual = drainedDescriptors(fed)
            assertEquals("scale $scale drain batches", expected.size, actual.size)
            for (index in expected.indices) {
                val e = expected[index]
                val a = actual[index]
                assertArrayEquals("scale $scale seeds", e.seedTileIndices, a.seedTileIndices)
                assertArrayEquals("scale $scale active", e.activeTileIndices, a.activeTileIndices)
                // Long-exact sums in, identical float expressions out: bit equality, not
                // tolerance -- any drift means the reduction is not the exact identity.
                assertArrayEquals("scale $scale features", e.features, a.features, 0f)
                assertArrayEquals("scale $scale counts", e.sourceEventCounts, a.sourceEventCounts)
            }
            assertTrue("scale $scale produced no work", expected.isNotEmpty())
        }
    }

    @Test
    fun `reset isolates windows`() {
        val pyramid = SslaLiteScalePyramid(sensorWidth, sensorHeight)
        val (xyp1, _, ts1) = events(seed = 1, count = 500)
        pyramid.accumulate(xyp1, ts1, xyp1.size)
        val sink = pyramid.sinkFor()
        pyramid.emitAndReset(sink)
        val firstRows = sink[0].rowCount

        val (xyp2, _, ts2) = events(seed = 2, count = 7)
        pyramid.accumulate(xyp2, ts2, xyp2.size)
        pyramid.emitAndReset(sink)
        assertTrue("second window leaked the first", sink[0].rowCount <= 7)
        assertTrue(firstRows > 7)
        var total = 0L
        for (row in 0 until sink[0].rowCount) total += sink[0].counts[row]
        assertEquals(7L, total)
    }
}
