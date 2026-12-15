package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ClusterSelectorTest {

    private fun mapWithTwoBlobs(): ActivityMap {
        val map = ActivityMap(64, 48)
        for (y in 10..14) for (x in 10..15) map.mark(x, y, 1_000)   // blob A: 6×5
        for (y in 10..14) for (x in 40..45) map.mark(x, y, 1_000)   // blob B: 6×5
        return map
    }

    @Test
    fun `tap selects only the connected blob under the finger`() {
        val sel = ClusterSelector.selectAt(
            mapWithTwoBlobs(), tapX = 12, tapY = 12, nowUs = 1_500, windowUs = 1_000, margin = 0
        )
        assertNotNull(sel)
        sel!!
        assertEquals(10, sel.x0)
        assertEquals(16, sel.x1)
        assertEquals(10, sel.y0)
        assertEquals(15, sel.y1)
        assertEquals(30, sel.pixelCount)
        assertFalse(sel.truncated)
    }

    @Test
    fun `tap selection carries the cluster's shape grown by the link radius`() {
        val tight = ClusterSelector.selectAt(
            mapWithTwoBlobs(), tapX = 12, tapY = 12, nowUs = 1_500, windowUs = 1_000, margin = 0
        )!!
        val mask = tight.mask!!
        assertEquals(6, mask.width)
        assertEquals(5, mask.height)
        assertEquals(30, mask.count)                       // the blob fills its own box

        val padded = ClusterSelector.selectAt(
            mapWithTwoBlobs(), tapX = 12, tapY = 12, nowUs = 1_500, windowUs = 1_000, margin = 3
        )!!
        val m = padded.mask!!
        assertEquals(padded.width, m.width)
        assertEquals(padded.height, m.height)
        // Blob 10..15 × 10..14 grown by 2 → 8..17 × 8..16, inside the box 7..19 × 7..18.
        assertEquals(10 * 9, m.count)
        assertTrue(m[1, 1])
        assertTrue(m[10, 9])
        assertFalse(m[0, 0])
        assertFalse(m[11, 10])
        assertFalse(m[0, 5])
        // Blob B is not part of the selection, so its pixels never enter the shape.
        assertEquals(padded.x1, 19)
    }

    @Test
    fun `seed snaps to the nearest recent pixel within the search radius`() {
        val near = ClusterSelector.selectAt(
            mapWithTwoBlobs(), tapX = 18, tapY = 12, nowUs = 1_500, windowUs = 1_000, margin = 0
        )
        assertNotNull(near)
        assertEquals(15, near!!.seedX)
        assertEquals(10, near.x0)

        val far = ClusterSelector.selectAt(
            mapWithTwoBlobs(), tapX = 28, tapY = 12, nowUs = 1_500, windowUs = 1_000,
            seedRadius = 5, margin = 0
        )
        assertNull(far)
    }

    @Test
    fun `pixels outside the accumulation window are not part of the frame`() {
        val map = mapWithTwoBlobs()
        assertNull(ClusterSelector.selectAt(map, 12, 12, nowUs = 5_000, windowUs = 1_000))
        // A pixel stamped "in the future" relative to now is also ignored.
        assertNull(ClusterSelector.selectAt(map, 12, 12, nowUs = 500, windowUs = 1_000))
    }

    @Test
    fun `link radius decides whether a one pixel gap splits a cluster`() {
        val map = ActivityMap(32, 32)
        for (y in 5..10) map.mark(5, y, 100)
        for (y in 5..10) map.mark(7, y, 100)     // column 6 is empty
        val joined = ClusterSelector.selectAt(map, 5, 7, nowUs = 100, windowUs = 50, linkRadius = 2, margin = 0)!!
        assertEquals(12, joined.pixelCount)
        assertEquals(8, joined.x1)
        val split = ClusterSelector.selectAt(map, 5, 7, nowUs = 100, windowUs = 50, linkRadius = 1, margin = 0)!!
        assertEquals(6, split.pixelCount)
        assertEquals(6, split.x1)
    }

    @Test
    fun `margin pads the box but never leaves the sensor`() {
        val map = ActivityMap(20, 20)
        map.mark(0, 0, 10)
        map.mark(1, 1, 10)
        val sel = ClusterSelector.selectAt(map, 0, 0, nowUs = 10, windowUs = 10, margin = 3)!!
        assertEquals(0, sel.x0)
        assertEquals(0, sel.y0)
        assertEquals(5, sel.x1)
        assertEquals(5, sel.y1)
    }

    @Test
    fun `flood fill stops at the pixel budget and says so`() {
        val map = ActivityMap(40, 40)
        for (y in 0 until 40) for (x in 0 until 40) map.mark(x, y, 1)
        val sel = ClusterSelector.selectAt(map, 20, 20, nowUs = 1, windowUs = 1, maxPixels = 100, margin = 0)!!
        assertTrue(sel.truncated)
        assertEquals(100, sel.pixelCount)
    }

    /** A 40×30 solid blob at x 120..159, y 80..109 over uniform noise of the given density (fixed seed). */
    private fun blobOverNoise(noise: Double): ActivityMap {
        val map = ActivityMap(200, 150)
        val rnd = java.util.Random(7)
        for (y in 0 until 150) for (x in 0 until 200) if (rnd.nextDouble() < noise) map.mark(x, y, 1_000)
        for (y in 80..109) for (x in 120..159) map.mark(x, y, 1_000)
        return map
    }

    @Test
    fun `a dense background no longer swallows the tapped object`() {
        val map = blobOverNoise(0.35)
        // The plain rule: 35 % active pixels percolate at link radius 2, so the tap returns the whole background.
        val plain = ClusterSelector.selectAt(map, 140, 95, nowUs = 1_000, windowUs = 1_000, margin = 0, densityFallback = false)!!
        assertTrue("plain fill should percolate, got ${plain.pixelCount}", plain.pixelCount > 200 * 150 / 4)
        assertNull(plain.densityGatePercent)

        val sel = ClusterSelector.selectAt(map, 140, 95, nowUs = 1_000, windowUs = 1_000, margin = 0)!!
        val gate = sel.densityGatePercent!!
        // Noise sits near 35 %, the blob at 100 %: the frame's own split falls between them.
        assertTrue("gate $gate", gate in 40..95)
        assertFalse(sel.truncated)
        // The blob, plus the noise pixels right next to it whose boxes still overlap it.
        assertTrue("blob not inside ${sel.x0}..${sel.x1} × ${sel.y0}..${sel.y1}", sel.x0 <= 120 && sel.x1 >= 160 && sel.y0 <= 80 && sel.y1 >= 110)
        assertTrue("box too large: ${sel.x0}..${sel.x1} × ${sel.y0}..${sel.y1}", sel.x0 >= 116 && sel.x1 <= 164 && sel.y0 >= 76 && sel.y1 <= 114)
        assertTrue("count ${sel.pixelCount}", sel.pixelCount in 1_200..1_600)
        assertTrue(sel.summary().contains(" · 密度门 $gate%"))
    }

    @Test
    fun `a tap in the speckle of a percolating frame keeps the plain answer`() {
        val map = blobOverNoise(0.35)
        // (20, 20) is far from the blob: its density is the noise's, below the split, so nothing denser is around.
        val sel = ClusterSelector.selectAt(map, 20, 20, nowUs = 1_000, windowUs = 1_000, margin = 0)!!
        val plain = ClusterSelector.selectAt(map, 20, 20, nowUs = 1_000, windowUs = 1_000, margin = 0, densityFallback = false)!!
        assertNull(sel.densityGatePercent)
        assertEquals(plain.pixelCount, sel.pixelCount)
        assertEquals(plain.x0, sel.x0)
        assertEquals(plain.x1, sel.x1)
    }

    @Test
    fun `otsu splits a two-mode histogram between its modes`() {
        val hist = LongArray(65)
        for (i in 18..26) hist[i] = 100      // speckle around 35 %
        for (i in 60..64) hist[i] = 300      // an object near 100 %
        val t = ClusterSelector.otsuThreshold(hist)
        assertTrue("threshold $t", t in 27..60)
        assertEquals(0, ClusterSelector.otsuThreshold(LongArray(65)))
        val one = LongArray(65).also { it[64] = 10 }
        assertEquals(1, ClusterSelector.otsuThreshold(one))   // a single level: everything is in the upper class
    }

    @Test
    fun `a frame that does not percolate keeps the plain rule's result exactly`() {
        val map = blobOverNoise(0.02)
        val withFallback = ClusterSelector.selectAt(map, 140, 95, nowUs = 1_000, windowUs = 1_000)!!
        val plain = ClusterSelector.selectAt(map, 140, 95, nowUs = 1_000, windowUs = 1_000, densityFallback = false)!!
        assertNull(withFallback.densityGatePercent)
        assertEquals(plain.x0, withFallback.x0)
        assertEquals(plain.y0, withFallback.y0)
        assertEquals(plain.x1, withFallback.x1)
        assertEquals(plain.y1, withFallback.y1)
        assertEquals(plain.pixelCount, withFallback.pixelCount)
        assertEquals(plain.mask!!.count, withFallback.mask!!.count)
        assertEquals(plain.summary(), withFallback.summary())
    }

    @Test
    fun `a sparse net over the whole frame under the spread share still counts as background`() {
        // Lines every 10 px across a 200×150 frame (19 % of the pixels, under the 25 % spread share) joined to a dense
        // 30×30 object: the plain fill takes the net and the object, and its box reaches all four sides. That used to
        // be the answer; now, as in the follow, it counts as background and the density class keeps the object.
        val map = ActivityMap(200, 150)
        for (y in 0 until 150) for (x in 0 until 200) if (x % 10 == 0 || y % 10 == 0) map.mark(x, y, 1_000)
        for (y in 80..109) for (x in 120..149) map.mark(x, y, 1_000)
        val plain = ClusterSelector.selectAt(map, 135, 95, nowUs = 1_000, windowUs = 1_000, margin = 0, densityFallback = false)!!
        assertTrue("the plain fill is the whole net: ${plain.pixelCount}", plain.pixelCount > 5_000 && plain.pixelCount * 4 < 200 * 150)
        assertTrue(plain.percolated)
        assertTrue(plain.summary(), plain.summary().endsWith(" · 连成背景"))

        val sel = ClusterSelector.selectAt(map, 135, 95, nowUs = 1_000, windowUs = 1_000, margin = 0)!!
        assertNotNull("the density class was used", sel.densityGatePercent)
        assertTrue("the object, not the net: ${sel.x0}..${sel.x1} × ${sel.y0}..${sel.y1}, ${sel.pixelCount} px",
            sel.x0 >= 114 && sel.x1 <= 156 && sel.y0 >= 74 && sel.y1 <= 116 && sel.pixelCount in 600..1_400)
    }

    @Test
    fun `the summary line is the one the phone and the desktop show`() {
        val sel = ClusterSelector.Selection(10, 20, 110, 70, 12_345, 0, 0, truncated = true, mask = null, densityGatePercent = 45)
        assertEquals("集团 12,345 px · 掩码 0 px · 框 100×50 @ (10,20) · 密度门 45% · 已截断", sel.summary())
        // A box from the sensor's top to its bottom (or side to side) is flagged, unless the fill percolated anyway.
        val tall = ClusterSelector.Selection(100, 0, 300, 480, 9_000, 0, 0, truncated = false, frameWidth = 640, frameHeight = 480)
        assertEquals("集团 9,000 px · 掩码 0 px · 框 200×480 @ (100,0) · 上下贯通", tall.summary())
        assertTrue(tall.copy(x0 = 0, x1 = 640).summary().endsWith(" · 贯通全画面"))
        assertTrue(tall.copy(y0 = 10, x0 = 0, x1 = 640).summary().endsWith(" · 左右贯通"))
        assertTrue(tall.copy(percolated = true).summary().endsWith(" · 连成背景"))
        assertEquals("unknown sensor: no flag", "集团 9,000 px · 掩码 0 px · 框 200×480 @ (100,0)", tall.copy(frameHeight = 0).summary())
        val plain = ClusterSelector.Selection(1, 2, 4, 6, 70, 0, 0, truncated = false)
        // A cluster under 20 px is flagged as a speck.
        assertEquals("集团 7 px · 掩码 0 px · 框 3×4 @ (1,2) · 孤点", plain.copy(pixelCount = 7).summary())
        assertEquals("集团 70 px · 掩码 0 px · 框 3×4 @ (1,2)", plain.summary())
    }

    @Test
    fun `a tap in the speckle of a percolating frame is flagged as the background`() {
        val map = blobOverNoise(0.35)
        val sel = ClusterSelector.selectAt(map, 20, 20, nowUs = 1_000, windowUs = 1_000, margin = 0)!!
        assertTrue(sel.percolated)
        assertFalse(sel.truncated)
        assertTrue(sel.summary(), sel.summary().endsWith(" · 连成背景"))
        // The object in the dense class is not, nor is anything in a frame that does not percolate.
        assertFalse(ClusterSelector.selectAt(map, 140, 95, nowUs = 1_000, windowUs = 1_000, margin = 0)!!.percolated)
        assertFalse(ClusterSelector.selectAt(blobOverNoise(0.02), 140, 95, nowUs = 1_000, windowUs = 1_000)!!.percolated)
    }

    /** Two fragments of one object (a 4-pixel gap, wider than the link radius), a neighbour to the right, a stray pixel. */
    private fun fragmentsAndNeighbour(): ActivityMap {
        val map = ActivityMap(120, 80)
        for (y in 20..29) for (x in 20..29) map.mark(x, y, 1_000)    // fragment 1: 10 × 10
        for (y in 20..29) for (x in 34..41) map.mark(x, y, 1_000)    // fragment 2: 8 × 10
        for (y in 20..29) for (x in 70..99) map.mark(x, y, 1_000)    // a neighbour: 30 × 10
        map.mark(5, 5, 1_000)
        return map
    }

    @Test
    fun `selectNear joins the fragments inside the predicted shape and leaves a neighbour that only reaches in`() {
        val map = fragmentsAndNeighbour()
        val shape = PixelMask.build(22, 10) { _, _ -> true }                      // the object's box, 20..41 × 20..29
        val sel = ClusterSelector.selectNear(map, shape, 20, 20, reach = 4, nowUs = 1_500, windowUs = 1_000, margin = 0)!!
        assertEquals(100 + 80, sel.pixelCount)
        assertEquals(20, sel.x0)
        assertEquals(42, sel.x1)
        assertFalse(sel.percolated)
        // A shape reaching 6 columns into the neighbour (20 % of it): the neighbour stays out.
        val wide = PixelMask.build(56, 10) { _, _ -> true }
        val sel2 = ClusterSelector.selectNear(map, wide, 20, 20, reach = 0, nowUs = 1_500, windowUs = 1_000, margin = 0)!!
        assertEquals(180, sel2.pixelCount)
        // Where the object's centroid is (the gap, x 30..33) a tap finds nothing within 1 px; the shape still does.
        assertNull(ClusterSelector.selectAt(map, 31, 24, nowUs = 1_500, windowUs = 1_000, seedRadius = 1))
        assertEquals(180, ClusterSelector.selectNear(map, shape, 20, 20, reach = 0, nowUs = 1_500, windowUs = 1_000)!!.pixelCount)
    }

    @Test
    fun `selectNear keeps speckle out, and finds nothing where nothing fired`() {
        val map = ActivityMap(120, 80)
        for (y in 20..29) for (x in 20..29) map.mark(x, y, 1_000)
        for (y in 40..60 step 6) for (x in 20..60 step 6) map.mark(x, y, 1_000)  // isolated pixels inside the shape
        val shape = PixelMask.build(50, 50) { _, _ -> true }
        val sel = ClusterSelector.selectNear(map, shape, 15, 15, reach = 0, nowUs = 1_500, windowUs = 1_000, margin = 0)!!
        assertEquals(100, sel.pixelCount)
        assertNull(ClusterSelector.selectNear(map, PixelMask.build(5, 5) { _, _ -> true }, 100, 5, reach = 2, nowUs = 1_500, windowUs = 1_000))
        // A shape hanging off the sensor is clipped, not refused.
        assertEquals(100, ClusterSelector.selectNear(map, PixelMask.build(40, 40) { _, _ -> true }, -10, -10, reach = 2, nowUs = 1_500, windowUs = 1_000)!!.pixelCount)
    }

    @Test
    fun `selectNear separates an object from a percolating background through the density class`() {
        val map = blobOverNoise(0.35)
        val shape = PixelMask.build(40, 30) { _, _ -> true }                      // where the blob is
        val sel = ClusterSelector.selectNear(map, shape, 120, 80, reach = 4, nowUs = 1_000, windowUs = 1_000, margin = 0)!!
        assertNotNull(sel.densityGatePercent)
        assertFalse(sel.percolated)
        assertFalse(sel.truncated)
        assertTrue("count ${sel.pixelCount}", sel.pixelCount in 1_200..1_700)
        // Without the fallback the answer is the connected background, and says so.
        val plain = ClusterSelector.selectNear(map, shape, 120, 80, reach = 4, nowUs = 1_000, windowUs = 1_000, margin = 0, densityFallback = false)!!
        assertTrue(plain.percolated)
    }

    @Test
    fun `selectNear keeps its plain answer when a percolating background only reaches into the margin`() {
        // Dense speckle on the left (x < 100, 35 %: connected at the link radius), a solid object on the right, an
        // empty band between them; the grown shape reaches 10 columns into the speckle.
        val map = ActivityMap(200, 100)
        val rnd = java.util.Random(11)
        for (y in 0 until 100) for (x in 0 until 100) if (rnd.nextDouble() < 0.35) map.mark(x, y, 1_000)
        for (y in 40..59) for (x in 130..159) map.mark(x, y, 1_000)
        val shape = PixelMask.build(30, 20) { _, _ -> true }
        // A budget the speckle's cluster outgrows (it percolates) but the object does not.
        val sel = ClusterSelector.selectNear(map, shape, 130, 40, reach = 40, nowUs = 1_000, windowUs = 1_000, maxPixels = 2_000, margin = 0)!!
        assertNull(sel.densityGatePercent)                       // no dense-class pass: the background was not kept
        assertFalse(sel.percolated)
        assertFalse(sel.truncated)
        assertEquals(600, sel.pixelCount)
        assertEquals(130, sel.x0)
        assertEquals(160, sel.x1)
    }

    @Test
    fun `batch marking follows the decoder packing and counts active pixels in a box`() {
        val map = ActivityMap(1280, 720)
        val xyp = intArrayOf((100 shl 11) or (200 shl 1) or 1, (101 shl 11) or (200 shl 1), (5000 shl 11))
        val ts = intArrayOf(10, 20, 30)
        map.markBatch(xyp, ts, 0, 3)
        assertEquals(2, ClusterSelector.countActive(map, 90, 190, 110, 210, nowUs = 25, windowUs = 100))
        assertEquals(1, ClusterSelector.countActive(map, 90, 190, 110, 210, nowUs = 25, windowUs = 10))
    }
}
