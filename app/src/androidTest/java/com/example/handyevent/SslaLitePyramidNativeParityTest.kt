package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** The native pyramid must reproduce the Kotlin reference bit for bit, wrap included. */
@RunWith(AndroidJUnit4::class)
class SslaLitePyramidNativeParityTest {
    @Test
    fun nativeRowsMatchTheKotlinReferenceAcrossBatchesAndScales() {
        val width = 346
        val height = 260
        val reference = SslaLiteScalePyramid(width, height, baseTileSize = 4, scaleCount = 4)
        val sink = reference.sinkFor()
        val handle = SslaLiteNativePyramid.create(width, height, 4, 4)
        val batchRange = LongArray(2)
        try {
            var state = 0x0BADCAFE.toInt()
            fun next(): Int {
                state = state xor (state shl 13); state = state xor (state ushr 17)
                state = state xor (state shl 5); return state
            }
            var t = Int.MAX_VALUE - 40_000  // crosses the uint32 wrap mid-run
            repeat(3) { window ->
                val count = 4_000 + window * 517
                val xyp = IntArray(count)
                val tsInt = IntArray(count)
                val tsLong = LongArray(count)
                var unwrapBase = 0L
                for (index in 0 until count) {
                    val x = (next() and 0x7FFFFFFF) % width
                    val y = (next() and 0x7FFFFFFF) % height
                    xyp[index] = (x shl 11) or (y shl 1) or (next() and 1)
                    t += 1 + ((next() and 0x7FFFFFFF) % 5)
                    tsInt[index] = t
                    tsLong[index] = (t.toLong() and 0xFFFF_FFFFL)
                }
                reference.accumulate(xyp, tsLong, count)
                SslaLiteNativePyramid.accumulate(handle, xyp, tsInt, count, batchRange)
                assertTrue(batchRange[0] in 0..batchRange[1])

                reference.emitAndReset(sink)
                SslaLiteNativePyramid.reduce(handle)
                for (scale in 0 until 4) {
                    val rows = sink[scale]
                    val tiles = IntArray(rows.tileIndices.size)
                    val counts = LongArray(rows.counts.size)
                    val pol = LongArray(rows.polaritySums.size)
                    val lx = LongArray(rows.localXSums.size)
                    val ly = LongArray(rows.localYSums.size)
                    val mins = LongArray(rows.minTimestampsUs.size)
                    val nativeRows = SslaLiteNativePyramid.fetch(
                        handle, scale, tiles, counts, pol, lx, ly, mins
                    )
                    assertEquals("scale $scale window $window rows", rows.rowCount, nativeRows)
                    for (row in 0 until nativeRows) {
                        assertEquals(rows.tileIndices[row], tiles[row])
                        assertEquals(rows.counts[row], counts[row])
                        assertEquals(rows.polaritySums[row], pol[row])
                        assertEquals(rows.localXSums[row], lx[row])
                        assertEquals(rows.localYSums[row], ly[row])
                        assertEquals(rows.minTimestampsUs[row], mins[row])
                    }
                }
                SslaLiteNativePyramid.resetWindow(handle)
            }
        } finally {
            SslaLiteNativePyramid.destroy(handle)
        }
    }
}
