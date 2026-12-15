package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StandInDetectorTest {

    private fun events(vararg boxes: Triple<Iterable<Int>, Iterable<Int>, Int>): Pair<IntArray, IntArray> {
        val xs = ArrayList<Int>()
        val ys = ArrayList<Int>()
        for ((xr, yr, perPixel) in boxes) {
            for (y in yr) for (x in xr) repeat(perPixel) { xs += x; ys += y }
        }
        return xs.toIntArray() to ys.toIntArray()
    }

    @Test
    fun `region detector reports only regions with enough events, with fixed boxes`() {
        val det = RegionPresenceDetector(1280, 720)           // 4×3 regions of 320×240
        val (xs, ys) = events(
            Triple(10..19, 10..15, 1),                          // 60 events in region (0,0)
            Triple(400..404, 300..301, 1)                       // 10 events in region (1,1): below 50
        )
        val out = det.detect(xs, ys, xs.size)
        assertEquals(1, out.size)
        assertEquals(AlgorithmBox(0f, 0f, 320f, 240f), out[0].box)
        assertEquals("region", out[0].label)
        assertTrue(det.detect(IntArray(0), IntArray(0), 0).isEmpty())
    }

    @Test
    fun `blob detector boxes a dense cluster and ignores sparse noise`() {
        val det = ActivityBlobDetector(1280, 720)             // 16 px cells
        val (xs, ys) = events(
            Triple(192 until 240 step 16, 96 until 144 step 16, 10),   // 9 cells × 10 events
            Triple(0 until 1280 step 64, 400 until 720 step 80, 1)     // 80 cells × 1 event of noise
        )
        val out = det.detect(xs, ys, xs.size)
        assertEquals(1, out.size)
        assertEquals(AlgorithmBox(192f, 96f, 240f, 144f), out[0].box)
        assertEquals(90f / (90f + 80f), out[0].score, 1e-6f)
    }

    @Test
    fun `blob detector separates two clusters and orders them by activity`() {
        val det = ActivityBlobDetector(1280, 720)
        val (xs, ys) = events(
            Triple(64 until 128 step 16, 64 until 128 step 16, 30),    // 16 cells × 30 = 480 events
            Triple(800 until 832 step 16, 500 until 532 step 16, 30)   // 4 cells × 30 = 120 events
        )
        val out = det.detect(xs, ys, xs.size)
        assertEquals(2, out.size)
        assertEquals(AlgorithmBox(64f, 64f, 128f, 128f), out[0].box)     // the larger cluster first
        assertEquals(AlgorithmBox(800f, 496f, 832f, 528f), out[1].box)   // cells snap to the 16 px grid
        assertEquals(480f / 600f, out[0].score, 1e-6f)
    }
}
