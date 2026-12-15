package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.Random

/** The follow sweep on a synthetic EVT3 recording: a blob moving at a known speed over sparse noise. */
class KeyframeTrackerTest {

    private class Evt3Writer {
        private val out = ByteArrayOutputStream()
        private var high = -1
        private var low = -1
        fun put(type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0xFFF)
            out.write(token and 0xFF)
            out.write((token ushr 8) and 0xFF)
        }
        fun at(t: Int) {
            if (t ushr 12 != high) {
                high = t ushr 12
                put(0x8, high)
                low = -1
            }
            if (t and 0xFFF != low) {
                low = t and 0xFFF
                put(0x6, low)
            }
        }
        fun event(x: Int, y: Int, p: Int) {
            put(0x0, y)
            put(0x2, x or (p shl 11))
        }
        fun bytes(): ByteArray = out.toByteArray()
    }

    /**
     * A [width] × 64 sensor, events every 0.5 ms from 1 ms to 401 ms (the first event is time 0 of the recording): a
     * 10 × 10 blob at y 27..36 whose left edge is at x = 10 + [pxPerStep] px per 40 ms × (t − 1 ms) (8 px: 0.2 px/ms),
     * firing every pixel each tick while t < [blobUntilUs]; plus two uniform noise events a tick (about 3 % of a 96-wide
     * frame's pixels in 40 ms).
     */
    private fun movingBlob(
        blobUntilUs: Int = Int.MAX_VALUE,
        hole: IntRange = IntRange.EMPTY,
        flash: IntRange = IntRange.EMPTY,
        hot: Boolean = false,
        block: Boolean = false,
        width: Int = 96,
        pxPerStep: Int = 8,
        untilUs: Int = 401_000
    ): File {
        val w = Evt3Writer()
        val rnd = Random(3)
        for (t in 1_000 until untilUs step 500) {
            if (t in hole) continue                 // no event at all: a dropped stretch of the recording
            w.at(t)
            // A flash: every pixel fires (a light switched on), the whole frame is one dense region.
            if (t in flash) for (y in 0 until 64) for (x in 0 until width) w.event(x, y, 1)
            // Hot pixels: an 8 × 4 block at x 40..47, y 22..25 firing all the time, two rows above the blob's path.
            if (hot) for (y in 22..25) for (x in 40..47) w.event(x, y, 1)
            // Another object: a 10 × 10 block at x 60..69, y 38..47 flickering every other tick, one row below the
            // blob's path, so the blob's cluster takes it in when it passes over it (about 250 to 300 ms).
            if (block && (t / 500) % 2 == 0) for (y in 38..47) for (x in 60..69) w.event(x, y, 1)
            if (t < blobUntilUs) {
                val x0 = 10 + ((t - 1_000).toLong() * pxPerStep / 40_000).toInt()
                for (y in 27..36) for (x in x0 until minOf(width, x0 + 10)) w.event(x, y, (x + y) and 1)
            }
            repeat(2) { w.event(rnd.nextInt(width), rnd.nextInt(64), rnd.nextInt(2)) }
        }
        val header = "% evt 3.0\n% format EVT3;height=64;width=$width\n% geometry ${width}x64\n% end\n".toByteArray(Charsets.US_ASCII)
        return File.createTempFile("tracker", ".raw").apply {
            deleteOnExit()
            writeBytes(header + w.bytes())
        }
    }

    private val geometry = SensorGeometry(96, 64)

    /** One hidden layer (id 2) holding [rule], and nothing else: the B view without that rule's events. */
    private fun hiding(index: Evt3TimeIndex, rule: LayerRule, kind: LayerKind = LayerKind.MANUAL): LayerSet =
        LayerSet(baseEventTsUs = index.firstEventUs)
            .withLayer(EventLayer(2, "藏起来的", LayerSet.paletteColor(2), visible = false, kind = kind))
            .withRule(rule)

    @Test
    fun `the follow keeps up with a moving blob and stops at the end`() {
        val raw = movingBlob()
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        // Up to 340 ms the blob stays clear of the sensor's right edge (past it the shape is clipped, the centre lags).
        val r = KeyframeTracker.track(raw, index, geometry, startRelUs = 60_000L, startX = 25, startY = 31, endRelUs = 340_000L)
        assertEquals(KeyframeTracker.Stop.END, r.stop)
        // Steps at 60, 100, ..., 340 ms: eight of them, each keyframe in the middle of its 40 ms window.
        assertEquals(8, r.steps.size)
        assertEquals((0 until 8).map { 40_000L + it * 40_000L }, r.steps.map { it.tUs })
        // The blob moves 8 px a step; the centres follow it, rows stay on the blob.
        val dx = r.steps.zipWithNext { a, b -> b.centreX - a.centreX }
        assertTrue("steps $dx", dx.all { it in 7..9 })
        assertTrue(r.steps.all { it.centreY in 30..33 })
        // Every selection is the blob's swept band, not the noise: about 18 × 10 pixels.
        assertTrue(r.steps.map { it.pixels }.toString(), r.steps.all { it.pixels in 120..260 })
    }

    @Test
    fun `when the object stops firing the follow stops instead of jumping to noise`() {
        val raw = movingBlob(blobUntilUs = 201_000)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val r = KeyframeTracker.track(raw, index, geometry, startRelUs = 60_000L, startX = 25, startY = 31, endRelUs = 380_000L)
        assertNotEquals(KeyframeTracker.Stop.END, r.stop)
        // The blob's last events are at 200 ms; a window that still holds some of them may be the last step.
        assertTrue("last step ${r.steps.last().tUs}", r.steps.last().tUs < 240_000L)
        assertTrue(r.steps.size >= 4)
    }

    @Test
    fun `a hole in the recording is skipped, and the prediction picks the blob up after it`() {
        // Nothing at all from 141 ms to 230 ms (a window ending at 180 or 220 ms holds no event; 260 ms has some again).
        val raw = movingBlob(hole = 141_000 until 231_000)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val r = KeyframeTracker.track(raw, index, geometry, startRelUs = 60_000L, startX = 25, startY = 31, endRelUs = 340_000L)
        assertEquals(KeyframeTracker.Stop.END, r.stop)
        val times = r.steps.map { it.tUs }
        // The steps whose windows end at 180 and 220 ms are skipped; the others are all there.
        assertEquals(listOf(40_000L, 80_000L, 120_000L, 240_000L, 280_000L, 320_000L), times)
        // After the hole the centre is where the blob is, 8 px a step on: (260 − 140) ms later, about 24 px.
        val before = r.steps[2]
        val after = r.steps[3]
        assertTrue("jump ${after.centreX - before.centreX}", after.centreX - before.centreX in 20..28)
    }

    @Test
    fun `a gap that covers more than a quarter of a window makes it a hole too, wherever the gap falls`() {
        // Nothing from 150 to 235 ms: off the 40 ms grid, like the phone's ~84 ms drops. The window ending at 140 ms
        // is whole; those ending at 180 and 220 ms are empty; the one ending at 260 ms lost its first 14 ms (35 %).
        val raw = movingBlob(hole = 150_000 until 235_000)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val r = KeyframeTracker.track(raw, index, geometry, startRelUs = 60_000L, startX = 25, startY = 31, endRelUs = 340_000L)
        assertEquals(KeyframeTracker.Stop.END, r.stop)
        assertEquals(listOf(40_000L, 80_000L, 120_000L, 280_000L, 320_000L), r.steps.map { it.tUs })
        assertEquals(0, r.coasted)                              // holes are skipped without counting as failures
        assertTrue(r.steps.all { it.windowUs == 40_000 })
    }

    @Test
    fun `a gap in the keyframe's own window does not move the calibration`() {
        // The tap made on a clean copy of the scene, then followed on one with nothing from 21 to 36 ms: the tap's own
        // window (20..60 ms) lost its first 15 ms, a gapped window that a step would skip. The calibration measures it
        // anyway (the keyframe was measured there), so the first step returned is still the next window's.
        val clean = movingBlob()
        val tap = KeyframeTracker.track(clean, Evt3TimeIndex.loadOrBuild(clean)!!, geometry, 60_000L, 25, 31, 60_000L).steps.single()
        val raw = movingBlob(hole = 21_000 until 36_000)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val committed = LayerEdits.commit(LayerSet(baseEventTsUs = index.firstEventUs), tap.selection, 20_000L, 300_000L, LayerEdits.Commit.CUT, keyUs = tap.tUs)
        val r = KeyframeTracker.follow(raw, index, geometry, committed.rule as LayerRule.Track)
        assertEquals(KeyframeTracker.Stop.END, r.stop)
        assertEquals(80_000L, r.steps.first().tUs)
        assertEquals(6, r.steps.size)
    }

    @Test
    fun `a follow stops reading the recording once its last step is done`() {
        // Two seconds of recording, a follow over its first 200 ms: the decoder must not run on to the end of the file
        // (on s4 that filled the queue at about 230 MB a second of recording). isCancelled is asked once a span.
        val raw = movingBlob(untilUs = 2_001_000)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        var spans = 0
        val r = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 200_000L) { spans++; false }
        assertEquals(KeyframeTracker.Stop.END, r.stop)
        assertEquals(4, r.steps.size)
        var total = 0
        Evt3ParallelDecoder(raw, index).decode(Long.MIN_VALUE) { _, _, _ -> total++; true }
        assertTrue("$spans of $total spans read", spans * 4 < total)
    }

    @Test
    fun `a calibration much bigger than the keyframe's own shape is refused, not taken as the object's size`() {
        val raw = movingBlob()
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        // A keyframe whose shape is a 3 × 3 dot inside the blob's band, measured over the same 40 ms: the band found
        // there is some 30 times bigger at every rung, so the follow refuses to start rather than follow "that".
        val dot = LayerRule.Key(40_000L, 24, 30, 27, 33, PixelMask.build(3, 3) { _, _ -> true })
        val track = LayerRule.Track(1, 1, listOf(dot), holdUs = 200_000L)
        val r = KeyframeTracker.follow(raw, index, geometry, track)
        assertEquals(KeyframeTracker.Stop.SIZE_JUMP, r.stop)
        assertTrue(r.steps.isEmpty())
        // Measured over a much shorter window (1 ms), such a dot could be the object: the bound scales with the window.
        val scaled = KeyframeTracker.follow(raw, index, geometry, track, keyWindowUs = 1_000)
        assertEquals(KeyframeTracker.Stop.END, scaled.stop)
        assertTrue(scaled.steps.isNotEmpty())
    }

    @Test
    fun `a whole-frame flash is skipped, not kept, and the blob is picked up after it`() {
        // From 241 ms to 290 ms every pixel fires: any selection then touches all four borders (the background).
        val raw = movingBlob(flash = 241_000 until 291_000)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val r = KeyframeTracker.track(raw, index, geometry, startRelUs = 60_000L, startX = 25, startY = 31, endRelUs = 340_000L)
        assertEquals(KeyframeTracker.Stop.END, r.stop)
        // The window ending at 260 ms is all flash: skipped, no keyframe. The one ending at 300 ms holds the flash
        // until 290 ms, so its full and half windows percolate, but its last quarter (290..300 ms) is clean: the blob
        // is found there, where the prediction carried it, and the keyframe sits in the middle of that quarter.
        assertEquals(listOf(40_000L, 80_000L, 120_000L, 160_000L, 200_000L, 295_000L, 320_000L), r.steps.map { it.tUs })
        assertEquals(1, r.coasted)
        assertEquals(10_000, r.steps[5].windowUs)
        assertTrue("centre ${r.steps[5].centreX}", r.steps[5].centreX in 70..77)   // the band of 290..300 ms: x 68..79
        assertTrue(r.steps.all { it.selection.x1 - it.selection.x0 < 96 })
    }

    @Test
    fun `three failed steps in a row stop the follow at the last good one`() {
        // A flash over three windows (241 to 370 ms): two are skipped, the third failure ends it.
        val raw = movingBlob(flash = 241_000 until 371_000)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val r = KeyframeTracker.track(raw, index, geometry, startRelUs = 60_000L, startX = 25, startY = 31, endRelUs = 380_000L)
        assertEquals(KeyframeTracker.Stop.PERCOLATED, r.stop)
        assertEquals(listOf(40_000L, 80_000L, 120_000L, 160_000L, 200_000L), r.steps.map { it.tUs })
        assertEquals(0, r.coasted)
        // With no skipping at all the first failure ends it, at the same place.
        val strict = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 380_000L, maxMisses = 0)
        assertEquals(r.steps, strict.steps)
        assertEquals(KeyframeTracker.Stop.PERCOLATED, strict.stop)
    }

    @Test
    fun `hidden hot pixels stay out of the follow`() {
        val raw = movingBlob(hot = true)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        // Without a filter the steps passing under the block take it in (it is within the link radius of the blob).
        val plain = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 260_000L)
        assertTrue(plain.steps.map { it.selection.y0 }.toString(), plain.steps.any { it.selection.y0 <= 22 })
        // A hidden pixel-set layer over the block (cells of 1 px on the 96 × 64 grid), as the auto layering makes it.
        val cells = (22..25).flatMap { y -> (40..47).map { x -> y * 96 + x } }.toIntArray()
        val hotRule = LayerRule.PixelSet(1, 2, 1, 96, 64, cells, 0L, 1_000_000L)
        val view = KeyframeTracker.View.shown(hiding(index, hotRule, LayerKind.HOT_PIXEL))
        assertNotNull(view.set)
        // The A view without junk drops the hidden hot-pixel layer too: the same events here.
        assertNotNull(KeyframeTracker.View.raw(hiding(index, hotRule, LayerKind.HOT_PIXEL)).set)
        val clean = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 260_000L, view = view)
        assertEquals(KeyframeTracker.Stop.END, clean.stop)
        assertEquals(plain.steps.size, clean.steps.size)
        // At 140 and 180 ms the blob passes under the block: without it the box no longer reaches up to the block,
        // and the selection is the block's 32 pixels smaller (the noise is the same in both runs).
        for (k in 2..3) {
            val p = plain.steps[k]
            val c = clean.steps[k]
            assertTrue("step $k: y0 ${p.selection.y0} → ${c.selection.y0}", c.selection.y0 > p.selection.y0)
            assertTrue("step $k: ${p.pixels} → ${c.pixels} px", c.pixels <= p.pixels - 25)
        }
    }

    @Test
    fun `a step that percolates is selected again over a shorter window`() {
        val raw = movingBlob()
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        // A budget of 150 pixels for the first step: the 40 ms one-event band (about 18 × 10) hits it, so a later rung
        // (two events a pixel, or a shorter window) gives the keyframe. Later budgets follow the object (four times
        // its last size), so the full window with one event serves again.
        val r = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 220_000L, maxPixels = 150)
        assertEquals(KeyframeTracker.Stop.END, r.stop)
        assertEquals(5, r.steps.size)
        val first = r.steps.first()
        assertTrue("first step ${first.windowUs} µs, two=${first.twoEvents}, ${first.pixels} px",
            (first.windowUs < 40_000 || first.twoEvents) && first.pixels <= 150)
        assertTrue(r.steps.drop(1).map { it.windowUs to it.twoEvents }.toString(),
            r.steps.drop(1).all { it.windowUs == 40_000 && !it.twoEvents })
        // Each keyframe sits in the middle of the window it was actually selected over.
        r.steps.forEachIndexed { k, s -> assertEquals(60_000L + k * 40_000L - s.windowUs / 2, s.tUs) }
        // And it still follows: 8 px a step over full windows; the first, shorter band sits a little ahead of its window.
        val dx = r.steps.zipWithNext { a, b -> b.centreX - a.centreX }
        assertTrue("steps $dx", dx.first() in 3..10 && dx.drop(1).all { it in 7..9 })
    }

    @Test
    fun `follow continues a committed track from its last keyframe and the steps become its keyframes`() {
        val raw = movingBlob()
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        // The tap on the frame at 60 ms (its window 20..60 ms), committed over [20 ms, 300 ms) as the editor does: one
        // keyframe at the tap's time, the middle of its window, the shape held before and after it.
        val tap = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 60_000L).steps.single()
        assertEquals(40_000L, tap.tUs)
        val committed = LayerEdits.commit(
            LayerSet(baseEventTsUs = index.firstEventUs), tap.selection, 20_000L, 300_000L, LayerEdits.Commit.CUT, keyUs = tap.tUs
        )
        val track = committed.rule as LayerRule.Track
        assertEquals(40_000L, track.keys.single().tUs)
        assertEquals(20_000L, track.leadUs)
        assertEquals(20_000L, track.t0Us)
        assertEquals(300_000L, track.t1Us)
        val follow = KeyframeTracker.follow(raw, index, geometry, track)
        assertEquals(KeyframeTracker.Stop.END, follow.stop)
        // The tap's own window (ending at 60 ms) is measured, not returned; the next ends at 100 ms, then every 40 ms.
        assertEquals((0 until follow.steps.size).map { 80_000L + it * 40_000L }, follow.steps.map { it.tUs })
        assertEquals(6, follow.steps.size)                    // keys 80 … 280 ms: windows ending at 100 … 300 ms
        val r = LayerEdits.addKeys(committed.set, track, follow.steps, holdUs = 20_000L)
        val t = r.rule as LayerRule.Track
        assertEquals(1 + follow.steps.size, t.keys.size)
        assertEquals(track.t0Us, t.t0Us)                      // both ends stay: every step is inside the span
        assertEquals(track.t1Us, t.t1Us)
        // At 220 ms the tube is where the blob is (left edge 10 + 44 = 54), not where it was tapped.
        assertEquals(1, r.set.layerOf(58, 31, 1, 220_000L))
        assertEquals(0, r.set.layerOf(25, 31, 1, 220_000L))
    }

    @Test
    fun `a tap in the middle of its window is followed both ways - back to the start and on to the end`() {
        val raw = movingBlob()
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        // The tap on the frame at 220 ms (keyframe at 200 ms), committed over [60 ms, 340 ms): 140 ms before it.
        val tap = KeyframeTracker.track(raw, index, geometry, 220_000L, 54, 31, 220_000L).steps.single()
        assertEquals(200_000L, tap.tUs)
        val committed = LayerEdits.commit(LayerSet(baseEventTsUs = index.firstEventUs), tap.selection, 60_000L, 340_000L, LayerEdits.Commit.CUT, keyUs = tap.tUs)
        val track = committed.rule as LayerRule.Track
        val counts = ArrayList<Int>()
        val r = KeyframeTracker.follow(raw, index, geometry, track, onStep = { _, n, _ -> counts += n })
        assertEquals(KeyframeTracker.Stop.END, r.stop)
        assertEquals(KeyframeTracker.Stop.END, r.backStop)
        assertEquals(3, r.backSteps)
        // The progress counts on through the walk back instead of starting again at 0.
        assertTrue(counts.toString(), counts.zipWithNext().all { (a, b) -> b >= a } && counts.last() == 6)
        // Back: windows ending at 180, 140, 100 ms (the next one's keyframe, 40 ms, would be before the start); on:
        // 260, 300, 340 ms. Each keyframe in the middle of its window.
        assertEquals(listOf(160_000L, 120_000L, 80_000L, 240_000L, 280_000L, 320_000L), r.steps.map { it.tUs })
        // Every keyframe on the blob: 8 px a step, the tap's included, in time order.
        val centres = (r.steps + tap).sortedBy { it.tUs }.map { it.centreX }
        val dx = centres.zipWithNext { a, b -> b - a }
        assertTrue("steps $dx", dx.all { it in 7..9 })
        // As keyframes, the span stays the committed one, and the cut is where the blob was at 100 ms.
        val keyed = LayerEdits.addKeys(committed.set, track, r.steps, holdUs = 20_000L).rule as LayerRule.Track
        assertEquals(7, keyed.keys.size)
        assertEquals(60_000L, keyed.t0Us)
        assertEquals(340_000L, keyed.t1Us)
        assertEquals(1, LayerEdits.addKeys(committed.set, track, r.steps, holdUs = 20_000L).set.layerOf(31, 31, 1, 100_000L))
    }

    @Test
    fun `the walk back counts nothing before the recording's first event as a gap`() {
        val raw = movingBlob()
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        // A keyframe at 85 ms walked back to the recording's start: the last window ends at 25 ms, so it starts 15 ms
        // before the first event. The sweep calls such a window whole (no gap before the first event); so must the walk.
        val step = KeyframeTracker.track(raw, index, geometry, 105_000L, 30, 31, 105_000L).steps.single()
        assertEquals(85_000L, step.tUs)
        val key = LayerRule.Key(step.tUs, step.selection.x0, step.selection.y0, step.selection.x1, step.selection.y1, step.selection.shape)
        val r = KeyframeTracker.trackBack(raw, index, geometry, key, 0L)
        assertEquals(listOf(45_000L, 5_000L), r.steps.map { it.tUs })
        // However short the step, nothing the walk back returns is at or after the key.
        val dense = KeyframeTracker.trackBack(raw, index, geometry, key, 0L, stepUs = 10_000L)
        assertTrue(dense.steps.map { it.tUs }.toString(), dense.steps.isNotEmpty() && dense.steps.all { it.tUs < key.tUs })
    }

    @Test
    fun `the walk back sees the same events through a view assigned a window late`() {
        val raw = movingBlob(block = true)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val hidden = hiding(index, LayerRule.BoxTime(5, 2, 60, 38, 70, 48, 0L, 1_000_000L))
        val v = longArrayOf(LayerRule.MotionField.fixedPoint(0.0), LayerRule.MotionField.fixedPoint(0.0))
        val delayed = hidden.withLayer(EventLayer(9, "运动场", LayerSet.paletteColor(9), visible = true, kind = LayerKind.MOTION))
            .withRule(LayerRule.MotionField.of(9, 9, 40_000L, 600_000L, List(2) { v }, threshold = 3))
        val key = KeyframeTracker.track(raw, index, geometry, 300_000L, 72, 31, 300_000L, view = KeyframeTracker.View.shown(hidden)).steps.single()
        val keyRule = LayerRule.Key(key.tUs, key.selection.x0, key.selection.y0, key.selection.x1, key.selection.y1, key.selection.shape)
        val a = KeyframeTracker.trackBack(raw, index, geometry, keyRule, 60_000L, view = KeyframeTracker.View.shown(hidden))
        val b = KeyframeTracker.trackBack(raw, index, geometry, keyRule, 60_000L, view = KeyframeTracker.View.shown(delayed))
        assertTrue(a.steps.size >= 4)
        assertEquals(a.stop, b.stop)
        assertEquals(a.steps, b.steps)
    }

    @Test
    fun `the follow looks at the view it is given - an object hidden there does not join`() {
        val raw = movingBlob(block = true)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        // How many of the block's 100 pixels a step's shape covers.
        fun KeyframeTracker.Step.onBlock(): Int {
            val s = selection
            val mask = s.mask ?: return 0
            var n = 0
            for (y in 40..47) for (x in 60..69) {
                val mx = x - s.x0
                val my = y - s.y0
                if (mx in 0 until mask.width && my in 0 until mask.height && mask[mx, my]) n++
            }
            return n
        }
        // In every event the blob passing over the flickering block takes it in (one row apart: within the link radius).
        val all = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 340_000L)
        assertTrue(all.steps.map { it.onBlock() }.toString(), all.stop != KeyframeTracker.Stop.END || all.steps.any { it.onBlock() >= 60 })
        // In a view where a box layer hides the block (as a cut of it would), the follow stays on the blob to the end.
        val hidden = hiding(index, LayerRule.BoxTime(5, 2, 60, 38, 70, 48, 0L, 1_000_000L))
        val clean = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 340_000L, view = KeyframeTracker.View.shown(hidden))
        assertEquals(KeyframeTracker.Stop.END, clean.stop)
        assertEquals(8, clean.steps.size)
        // Speckle next to the blob still joins it (as it does in a tap), so the box may reach a few rows down; the
        // block's rows 40..47 stay out but for the 2-pixel growth around such speckle.
        assertTrue(clean.steps.map { it.onBlock() }.toString(), clean.steps.all { it.onBlock() <= 25 })
        assertTrue(clean.steps.all { it.centreY in 29..35 })
        val dx = clean.steps.zipWithNext { a, b -> b.centreX - a.centreX }
        assertTrue("steps $dx", dx.all { it in 6..10 })
    }

    @Test
    fun `a view assigned a window late gives the same steps`() {
        val raw = movingBlob(block = true)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val hidden = hiding(index, LayerRule.BoxTime(5, 2, 60, 38, 70, 48, 0L, 1_000_000L))
        // A motion-field rule after it, on a visible layer, whose windows start after the recording: it matches no
        // event, but the assigner is window-stateful (events are judged a window late, through offer and flush).
        val v = longArrayOf(LayerRule.MotionField.fixedPoint(0.0), LayerRule.MotionField.fixedPoint(0.0))
        val delayed = hidden.withLayer(EventLayer(9, "运动场", LayerSet.paletteColor(9), visible = true, kind = LayerKind.MOTION))
            .withRule(LayerRule.MotionField.of(9, 9, 40_000L, 600_000L, List(2) { v }, threshold = 3))
        val view = KeyframeTracker.View.shown(delayed)
        assertTrue(LayerAssigner(view.set!!, 96, 64).isWindowStateful)
        val a = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 340_000L, view = KeyframeTracker.View.shown(hidden))
        val b = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 340_000L, view = view)
        assertEquals(a.stop, b.stop)
        assertEquals(a.steps, b.steps)
    }

    @Test
    fun `the keyframes do not depend on how many threads judge the layers`() {
        // A view whose motion-field rule (zero velocity, over the whole recording) is judged window by window: with
        // the flickering block a window holds some 12 k events, past the size the assigner splits into row bands.
        val raw = movingBlob(block = true)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val v = longArrayOf(LayerRule.MotionField.fixedPoint(0.0), LayerRule.MotionField.fixedPoint(0.0))
        val set = hiding(index, LayerRule.BoxTime(5, 2, 60, 38, 70, 48, 0L, 1_000_000L))
            .withLayer(EventLayer(9, "运动场", LayerSet.paletteColor(9), visible = true, kind = LayerKind.MOTION))
            .withRule(LayerRule.MotionField.of(9, 9, 40_000L, 0L, List(11) { v }, threshold = 3))
        val view = KeyframeTracker.View.shown(set)
        assertTrue(LayerAssigner(view.set!!, 96, 64).isWindowStateful)
        val one = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 340_000L, view = view, parallelism = 1)
        val eight = KeyframeTracker.track(raw, index, geometry, 60_000L, 25, 31, 340_000L, view = view, parallelism = 8)
        assertTrue(one.steps.size >= 6)
        assertEquals(one.stop, eight.stop)
        assertEquals(one.steps, eight.steps)
    }

    @Test
    fun `a fast object is followed from its keyframe - the velocity comes from inside the tap's window`() {
        // 64 px every 40 ms on a 600-pixel-wide sensor: each window's band is 74 px wide, right after the last one.
        val raw = movingBlob(width = 600, pxPerStep = 64)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val g = SensorGeometry(600, 64)
        val tap = KeyframeTracker.track(raw, index, g, 60_000L, 60, 31, 60_000L, seedRadius = 40).steps.single()
        val committed = LayerEdits.commit(LayerSet(baseEventTsUs = index.firstEventUs), tap.selection, 20_000L, 300_000L, LayerEdits.Commit.CUT, keyUs = tap.tUs)
        val follow = KeyframeTracker.follow(raw, index, g, committed.rule as LayerRule.Track)
        assertEquals(KeyframeTracker.Stop.END, follow.stop)
        // From the tap's centre the first step is already 64 px on; every step after it too.
        val dx = (listOf(tap.centreX) + follow.steps.map { it.centreX }).zipWithNext { a, b -> b - a }
        assertTrue("steps $dx", dx.all { it in 60..68 })
    }

    @Test
    fun `follow looks at the view the object was tapped in, else at the one on screen`() {
        val base = 0L
        val noise = EventLayer(3, "噪声", 0, visible = false, kind = LayerKind.NOISE)
        val other = EventLayer(4, "对象", 0, visible = false, kind = LayerKind.MOTION)
        val before = LayerSet(baseEventTsUs = base).withLayer(noise).withLayer(other)
            .withRule(LayerRule.BoxTime(4, 4, 0, 0, 10, 10, 0L, 1_000L))
            .withRule(LayerRule.Noise(id = 7, layerId = 3))
        val committed = LayerEdits.commit(before, LayerEdits.Selection(20, 20, 30, 30, PixelMask.build(10, 10) { _, _ -> true }), 0L, 500L, LayerEdits.Commit.CUT)
        val track = committed.rule as LayerRule.Track
        val key = track.keys.single()
        val tapB = KeyframeTracker.TapView(track.id, committed.layerId, before, viewB = true, windowUs = 40_000, key = key)
        // Tapped in B: the B view of the set before the commit (the hidden object and the noise stay out).
        val b = KeyframeTracker.View.forFollow(committed.set, track, viewB = false, tap = tapB, cache = null)
        assertEquals("点选时的 B 视图", b.label)
        assertEquals(listOf(4, 7), b.set!!.rules.map { it.id })
        assertFalse(b.set!!.isLayerVisible(4))
        // Tapped in A: everything but the hidden noise-type layers; the hidden object counts.
        val tapA = KeyframeTracker.TapView(track.id, committed.layerId, before, viewB = false, windowUs = 40_000, key = key)
        val a = KeyframeTracker.View.forFollow(committed.set, track, viewB = true, tap = tapA, cache = null)
        assertTrue(a.set!!.isLayerVisible(4))
        assertFalse(a.set!!.isLayerVisible(3))
        // A record of another rule does not count: the view on screen does. B: the set without the followed track.
        val onScreen = KeyframeTracker.View.forFollow(committed.set, track, viewB = true, tap = KeyframeTracker.TapView(99, 99, before, true, 40_000, key), cache = null)
        assertEquals("当前 B 视图（不含这条轨迹）", onScreen.label)
        assertFalse(onScreen.set!!.rules.any { it.id == track.id })
        // Nor does a record whose keyframe is not in the track: the same id and layer, reused by another commit.
        val reused = track.copy(keys = listOf(key.copy(tUs = key.tUs + 1_000L)))
        assertFalse(tapB.matches(reused))
        assertTrue(tapB.matches(track))
        assertTrue(tapB.matches(track.copy(keys = listOf(key, key.copy(tUs = key.tUs + 40_000L)))))   // keyframes added: still it
        // The commit's keyframe removed ("－关键帧"): the record also matches through the keyframe it moved to, and
        // still through the original one when an undo brings that back.
        val survivor = key.copy(tUs = key.tUs + 40_000L)
        val moved = tapB.alsoMatching(survivor)
        assertTrue(moved.matches(track.copy(keys = listOf(survivor))))
        assertTrue(moved.matches(track))
        assertFalse(tapB.matches(track.copy(keys = listOf(survivor))))
        // An isolated cut shows nothing but its own layer: then the A view without junk.
        val isolated = LayerEdits.commit(before, LayerEdits.Selection(20, 20, 30, 30, PixelMask.build(10, 10) { _, _ -> true }), 0L, 500L, LayerEdits.Commit.ISOLATE)
        val iso = KeyframeTracker.View.forFollow(isolated.set, isolated.rule as LayerRule.Track, viewB = true, tap = null, cache = null)
        assertTrue(iso.label.startsWith("A 视图"))
        // Nothing hidden: every event, no assigner. Rules before the first one on a hidden layer change nothing visible.
        assertNull(KeyframeTracker.View.shown(LayerSet(baseEventTsUs = base).withLayer(EventLayer(1, "x", 0)).withRule(LayerRule.BoxTime(1, 1, 0, 0, 5, 5, 0L, 10L))).set)
        val trimmed = KeyframeTracker.View.shown(
            LayerSet(baseEventTsUs = base).withLayer(EventLayer(1, "x", 0)).withLayer(noise)
                .withRule(LayerRule.BoxTime(1, 1, 0, 0, 5, 5, 0L, 10L))
                .withRule(LayerRule.Noise(id = 2, layerId = 3))
                .withRule(LayerRule.BoxTime(3, 1, 0, 0, 5, 5, 0L, 10L))
        )
        assertEquals(listOf(2, 3), trimmed.set!!.rules.map { it.id })
    }
}
