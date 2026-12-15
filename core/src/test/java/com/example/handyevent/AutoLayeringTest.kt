package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class AutoLayeringTest {

    private val w = SensorDefaults.CAM_W
    private val h = SensorDefaults.CAM_H

    private class Stream {
        val xyp = ArrayList<Int>()
        val ts = ArrayList<Int>()
        fun add(x: Int, y: Int, p: Int, t: Long) {
            xyp += (x shl 11) or (y shl 1) or p
            ts += t.toInt()
        }
        /** Events in time order, as the decoder would deliver them. */
        fun sorted(): Pair<IntArray, IntArray> {
            val order = ts.indices.sortedBy { ts[it] }
            return IntArray(order.size) { xyp[order[it]] } to IntArray(order.size) { ts[order[it]] }
        }
    }

    private fun analyse(stream: Stream, config: AutoLayerAnalyzer.Config = AutoLayerAnalyzer.Config()): AutoLayerAnalyzer.Result {
        val (xyp, ts) = stream.sorted()
        val analyzer = AutoLayerAnalyzer(baseUs = 0L, width = w, height = h, config = config)
        analyzer.offerStatistics(xyp, ts, 0, xyp.size)
        analyzer.finishStatistics()
        analyzer.offerMotion(xyp, ts, 0, xyp.size)
        return analyzer.finish()
    }

    /** A 48×48 blob whose left edge is at [x], events on a 2 px grid so every cell is equally busy. */
    private fun blob(stream: Stream, x: Int, y: Int, tUs: Long) {
        var k = 0
        for (dy in 0 until 48 step 2) for (dx in 0 until 48 step 2) {
            stream.add(x + dx, y + dy, k and 1, tUs + (k % 40) * 1000L)
            k++
        }
    }

    @Test
    fun `a pixel firing on its own is a hot pixel and a busy region is not`() {
        val s = Stream()
        for (k in 0 until 20_000) s.add(300, 200, k and 1, k * 100L)             // one pixel, 2 s
        for (k in 0 until 50) for (dy in 0 until 64) for (dx in 0 until 64) {  // a busy, uniform block
            s.add(600 + dx, 400 + dy, 0, k * 40_000L + (dx + dy) * 7L)
        }
        for (k in 0 until 25) blob(s, 100 + k * 8, 100, k * 40_000L)           // something to track
        val r = analyse(s)
        val hot = r.rules.filterIsInstance<LayerRule.PixelSet>().single { it.cellSize == 1 }
        assertEquals(1, hot.cells.size)
        assertEquals(200 * w + 300, hot.cells[0])
        assertTrue(hot.contains(300, 200))
        assertFalse(hot.contains(620, 420))
        assertEquals(1, r.report.hotPixels)
        assertEquals(LayerKind.HOT_PIXEL, r.layers.single { it.id == hot.layerId }.kind)
        // The hot pixel's events are excluded from motion, so it never becomes a track.
        val tracks = r.rules.filterIsInstance<LayerRule.Track>()
        assertTrue(tracks.none { it.matches(300, 200, 0, 500_000L) })
    }

    @Test
    fun `a cell pulsing at 100 Hz is flicker and a random cell is not`() {
        val s = Stream()
        val random = Random(7)
        for (burst in 0 until 100) {                                          // 1 s of 100 Hz bursts, one cell
            val t0 = burst * 10_000L
            repeat(20) { s.add(400 + random.nextInt(16), 304 + random.nextInt(16), it and 1, t0 + random.nextLong(-500L, 500L).coerceAtLeast(0L)) }
        }
        repeat(2000) { s.add(800 + random.nextInt(16), 512 + random.nextInt(16), it and 1, random.nextLong(0L, 1_000_000L)) }
        val r = analyse(s)
        val flicker = r.rules.filterIsInstance<LayerRule.PixelSet>().single { it.cellSize == 16 }
        val cols = (w + 15) / 16
        assertEquals(listOf((304 / 16) * cols + 400 / 16), flicker.cells.toList())
        assertTrue(flicker.contains(407, 311))
        assertFalse(flicker.contains(807, 519))
        assertEquals(LayerKind.FLICKER, r.layers.single { it.id == flicker.layerId }.kind)
    }

    @Test
    fun `a moving object becomes one track whose box follows it`() {
        val s = Stream()
        for (k in 0 until 25) blob(s, 100 + k * 24, 300, k * 40_000L)        // 600 px in one second
        val r = analyse(s)
        assertEquals(1, r.report.tracksKept)
        val track = r.rules.filterIsInstance<LayerRule.Track>().single()
        // Keyframes sit at window midpoints; lead and hold of half a window each cover the span.
        assertEquals(0L, track.t0Us)
        assertEquals(24 * 40_000L + 40_000L, track.t1Us)
        assertEquals(20_000L, track.leadUs)
        assertEquals(20_000L, track.holdUs)
        assertEquals(20_000L, track.keys.first().tUs)
        assertTrue("keyframes ${track.keys.size}", track.keys.size in 2..25)
        val box = IntArray(4)
        val mid12 = 12 * 40_000L + 20_000L
        assertTrue(track.boxAt(mid12, box))
        // Window 12 has the blob at x = 388..436, y = 300..348. Cells snap to 16 px and a sparsely
        // covered edge cell may drop out, so only the central part is required.
        assertTrue("box ${box.toList()}", box[0] <= 400 && box[2] >= 424 && box[1] <= 312 && box[3] >= 340)
        assertTrue(track.matches(410, 320, 0, mid12))
        assertFalse(track.matches(100, 320, 0, mid12))
        assertFalse(track.matches(410, 320, 0, 2_000_000L))
        assertEquals(LayerKind.MOTION, r.layers.single { it.id == track.layerId }.kind)
        assertEquals("对象 1", r.layers.single { it.id == track.layerId }.name)
        // Every keyframe carries the blob's shape, and a rigid translation needs only two of them.
        assertTrue(track.hasMasks)
        assertEquals(track.keys.size, r.report.maskedKeyframes)
        assertEquals(2, track.keys.size)
        assertTrue(r.report.describe().contains("掩码 2"))
    }

    @Test
    fun `object shapes exclude a speck inside the box and keep every object event`() {
        // A 48×48 object with three vertical edges (its outline and one stripe) moving at
        // 0.4 px/ms, 16 px per window, aligned to the detector's cells so no cell is half
        // covered. As a sensor would, every pixel an edge crosses fires at the crossing, so each
        // window's shape is three bands (the edges' sweeps) and the quiet pixels between them
        // are not part of it, although they are inside the box.
        val s = Stream()
        val edges = intArrayOf(0, 24, 47)
        for (k in 0 until 25) for (o in 0 until 40) for (dy in 0 until 48) for ((e, edge) in edges.withIndex()) {
            s.add(96 + k * 16 + Math.round(0.4 * o).toInt() + edge, 288 + dy, e and 1, k * 40_000L + o * 1000L)
        }
        // One stray event per window between the first two bands (where the sweeps shifted to
        // its time leave a gap): in the tube's box, outside its shape. Not in the first window,
        // whose first half holds the first keyframe's shape unshifted (the lead).
        for (k in 1 until 25) s.add(96 + k * 16 + 14, 312, 1, k * 40_000L + 5_000L)
        val (xyp, ts) = s.sorted()

        fun count(track: LayerRule.Track): Pair<Int, Int> {
            var misses = 0
            var specksIn = 0
            for (i in xyp.indices) {
                val x = xyp[i] ushr 11
                val y = (xyp[i] ushr 1) and 0x3FF
                val hit = track.matches(x, y, xyp[i] and 1, ts[i].toLong())
                val speck = y == 312 && ts[i] % 40_000 == 5_000 && (x - 96) % 16 == 14
                if (speck) { if (hit) specksIn++ } else if (!hit) misses++
            }
            return misses to specksIn
        }
        val objectEvents = 25 * 40 * 48 * edges.size

        val masked = analyse(s)
        val track = masked.rules.filterIsInstance<LayerRule.Track>().single()
        assertTrue(track.hasMasks)
        val (misses, specksIn) = count(track)
        assertEquals("object events outside the shaped tube (of $objectEvents)", 0, misses)
        assertEquals("specks inside the shape", 0, specksIn)
        // A rigid translation needs two keyframes; the three bands fill most of the box but not all.
        assertEquals(2, track.keys.size)
        val fill = track.keys.map { it.mask!!.count.toDouble() / ((it.x1 - it.x0) * (it.y1 - it.y0)) }
        assertTrue("shape fill $fill", fill.all { it in 0.6..0.95 })

        // The plain box tube takes the specks too: that is what the shape removes.
        val boxed = analyse(s, AutoLayerAnalyzer.Config(objectMasks = false))
        val boxTrack = boxed.rules.filterIsInstance<LayerRule.Track>().single()
        assertFalse(boxTrack.hasMasks)
        assertEquals(0, boxed.report.maskedKeyframes)
        val (boxMisses, boxSpecks) = count(boxTrack)
        assertEquals("object events outside the box tube", 0, boxMisses)
        assertEquals(24, boxSpecks)

        // The result installs and survives the sidecar with its shapes.
        val set = LayerSet(baseEventTsUs = 0L).withAutoLayers(masked)
        val back = LayerSet.fromJson(set.toJson())
        assertEquals(set, back)
        assertTrue(back.rules.filterIsInstance<LayerRule.Track>().single().hasMasks)
    }

    @Test
    fun `shapes come from every event of a window, not from the thinned sample`() {
        // A still 200×100 object whose every pixel fires twice per window: 40,000 events, more
        // than the 32,768 the window keeps, so the thinned sample would show 3 pixels in 5.
        val s = Stream()
        val random = Random(3)
        for (k in 0 until 6) for (dy in 0 until 100) for (dx in 0 until 200) for (rep in 0..1) {
            s.add(400 + dx, 200 + dy, rep, k * 40_000L + random.nextLong(0L, 40_000L))
        }
        val r = analyse(s)
        val tracks = r.rules.filterIsInstance<LayerRule.Track>()
        assertEquals(r.report.describe(), 1, tracks.size)
        val track = tracks.single()
        assertTrue(track.hasMasks)
        val mask = track.keys.first().mask!!
        assertTrue("shape has ${mask.count} px", mask.count >= 200 * 100)
        for (dy in 0 until 100 step 7) for (dx in 0 until 200 step 11) {
            assertTrue(track.matches(400 + dx, 200 + dy, 0, 3 * 40_000L + 7_000L))
        }
    }

    @Test
    fun `simplification keeps a keyframe where the shape changes even though the box does not`() {
        val box = AlgorithmBox(0f, 0f, 50f, 50f)
        fun tb(k: Int, left: Boolean) = AutoLayerAnalyzer.TrackedBox(
            k * 40_000L + 20_000L, box, PixelMask.build(50, 50) { mx, _ -> if (left) mx < 25 else mx >= 25 }
        )
        val boxes = (0 until 10).map { tb(it, left = it < 5) }
        // Boxes alone: two keyframes. With shapes: the nearer keyframe's shape must cover each
        // dropped window, so the change of side forces keyframes around it.
        assertEquals(2, AutoLayerAnalyzer.simplify(boxes, 8, minCoverage = 0f).size)
        val keys = AutoLayerAnalyzer.simplify(boxes, 8, minCoverage = 0.9f)
        assertEquals(listOf(20_000L, 180_000L, 260_000L, 380_000L), keys.map { it.tUs })
        assertTrue(keys.all { it.mask != null })
        // A list where one window lacks a shape yields plain boxes.
        val mixed = boxes.mapIndexed { i, b -> if (i == 3) AutoLayerAnalyzer.TrackedBox(b.tUs, b.box) else b }
        val plain = AutoLayerAnalyzer.simplify(mixed, 8, minCoverage = 0.9f)
        assertEquals(2, plain.size)
        assertTrue(plain.all { it.mask == null })
    }

    @Test
    fun `the tracker simplifies in chunks and keeps a bounded number of pending windows`() {
        val tracker = AutoLayerAnalyzer.BlobTracker(minIou = 0.3f, grace = 2, tolerancePx = 8, minCoverage = 0f, maxPending = 4)
        for (k in 0 until 10) {
            val x = k * 10f
            tracker.update(k, k * 40_000L + 20_000L, listOf(AutoLayerAnalyzer.WindowBlob(AlgorithmBox(x, 0f, x + 50f, 50f))))
        }
        val trace = tracker.finish(5).single()
        assertEquals(10, trace.windows)
        assertTrue(trace.boxes.size <= 4)
        val keys = tracker.keyframesOf(trace)
        assertEquals(listOf(0, 4, 8, 9).map { it * 40_000L + 20_000L }, keys.map { it.tUs })
        val track = LayerRule.Track(1, 1, keys, holdUs = 20_000L, leadUs = 20_000L)
        val box = IntArray(4)
        assertTrue(track.boxAt(6 * 40_000L + 20_000L, box))
        assertEquals(listOf(60, 0, 110, 50), box.toList())
    }

    @Test
    fun `keyframe simplification keeps endpoints and corners only`() {
        fun tb(t: Long, x: Float) = AutoLayerAnalyzer.TrackedBox(t, AlgorithmBox(x, 0f, x + 50f, 50f))
        val straight = (0 until 10).map { tb(it * 40_000L, it * 10f) }
        assertEquals(2, AutoLayerAnalyzer.simplify(straight, 8).size)
        val bent = (0 until 10).map { tb(it * 40_000L, if (it < 5) it * 10f else 40f + (it - 4) * 60f) }
        val keys = AutoLayerAnalyzer.simplify(bent, 8)
        assertEquals(3, keys.size)
        assertEquals(4 * 40_000L, keys[1].tUs)
    }

    @Test
    fun `track interpolation is integer, holds after the last keyframe and handles leftward motion`() {
        val track = LayerRule.Track(
            id = 1, layerId = 1, holdUs = 40_000L,
            keys = listOf(
                LayerRule.Key(0L, 1000, 0, 1100, 100),
                LayerRule.Key(1_000_000L, 0, 0, 100, 100)
            )
        )
        val box = IntArray(4)
        assertTrue(track.boxAt(500_000L, box))
        assertEquals(listOf(500, 0, 600, 100), box.toList())
        assertTrue(track.boxAt(333_333L, box))
        assertEquals(1000 + Math.floorDiv(-1000L * 333_333L, 1_000_000L).toInt(), box[0])
        assertTrue(track.boxAt(1_039_999L, box))
        assertEquals(listOf(0, 0, 100, 100), box.toList())
        assertFalse(track.boxAt(1_040_000L, box))
        assertTrue(track.matches(50, 50, 1, 1_020_000L))
        assertFalse(track.matches(50, 50, 1, 1_040_000L))
        val shifted = track.shiftedBy(5L) as LayerRule.Track
        assertEquals(5L, shifted.t0Us)
    }

    @Test
    fun `pixel set and track survive the sidecar round trip`() {
        val set = LayerSet(baseEventTsUs = 123L)
            .withLayer(EventLayer(1, "热像素", 0xFFFF0000.toInt(), visible = false, kind = LayerKind.HOT_PIXEL))
            .withLayer(EventLayer(2, "对象 1", 0xFF00FF00.toInt(), kind = LayerKind.MOTION))
            .withRule(LayerRule.PixelSet(1, 1, 1, w, h, intArrayOf(5, 77, 1280 * 10 + 3), 0L, 5_000_000L))
            .withRule(LayerRule.Track(2, 2, listOf(LayerRule.Key(10L, 1, 2, 30, 40), LayerRule.Key(50L, 5, 6, 35, 46)), 40_000L))
        val back = LayerSet.fromJson(set.toJson())
        assertEquals(set, back)
        assertEquals(set.hashCode(), back.hashCode())
        val pixels = back.rules.filterIsInstance<LayerRule.PixelSet>().single()
        assertTrue(pixels.contains(3, 10))
        assertFalse(pixels.contains(4, 10))
    }

    @Test
    fun `filterInPlace agrees with the per-event predicate under many rule kinds`() {
        val random = Random(11)
        var set = LayerSet(baseEventTsUs = 1_000L)
        for (i in 1..3) set = set.withLayer(EventLayer(i, "L$i", 0, visible = i != 2))
        set = set
            .withRule(LayerRule.BoxTime(1, 1, 100, 100, 400, 400, 0L, 300_000L))
            .withRule(LayerRule.Track(2, 2, listOf(LayerRule.Key(50_000L, 0, 0, 200, 720), LayerRule.Key(250_000L, 1080, 0, 1280, 720)), 40_000L))
            .withRule(LayerRule.PixelSet(3, 3, 16, (w + 15) / 16, (h + 15) / 16, IntArray(60) { it * 61 }, 100_000L, 200_000L))
            .withRule(LayerRule.BoxTime(4, 2, 0, 0, 1280, 720, 280_000L, 290_000L))
        val n = 20_000
        val xyp = IntArray(n)
        val ts = IntArray(n)
        var t = 1_000L
        for (i in 0 until n) {
            t += random.nextLong(0L, 40L)
            xyp[i] = (random.nextInt(w) shl 11) or (random.nextInt(h) shl 1) or random.nextInt(2)
            ts[i] = t.toInt()
        }
        val expected = ArrayList<Int>()
        for (i in 0 until n) {
            val x = xyp[i] ushr 11
            val y = (xyp[i] ushr 1) and 0x3FF
            if (set.isLayerVisible(set.layerOf(x, y, xyp[i] and 1, ts[i] - 1_000L))) expected += i
        }
        assertTrue(expected.size in 1 until n)
        // Filter in slices of varying size, as playback does.
        val keptXyp = ArrayList<Int>()
        var offset = 0
        while (offset < n) {
            val count = minOf(n - offset, 1 + random.nextInt(900))
            val copyX = xyp.copyOfRange(offset, offset + count)
            val copyT = ts.copyOfRange(offset, offset + count)
            val kept = set.filterInPlace(copyX, copyT, 0, count)
            for (k in 0 until kept) keptXyp += copyX[k]
            offset += count
        }
        assertEquals(expected.map { xyp[it] }, keptXyp)
    }

    @Test
    fun `withAutoLayers replaces earlier automatic layers and keeps manual ones`() {
        val manual = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "手工", 0, visible = false))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 10, 10, 0L, 10L))
        val first = AutoLayerAnalyzer.Result(
            layers = listOf(EventLayer(AutoLayerAnalyzer.HOT_LAYER, "热像素", 0, kind = LayerKind.HOT_PIXEL)),
            rules = listOf(LayerRule.PixelSet(2, AutoLayerAnalyzer.HOT_LAYER, 1, w, h, intArrayOf(1), 0L, 10L)),
            report = report()
        )
        val once = manual.withAutoLayers(first)
        assertEquals(2, once.layers.size)
        val hot = once.layers.single { it.kind == LayerKind.HOT_PIXEL }
        assertEquals(2, hot.id)
        assertEquals(hot.id, once.rules.filterIsInstance<LayerRule.PixelSet>().single().layerId)
        val second = AutoLayerAnalyzer.Result(
            layers = listOf(
                EventLayer(AutoLayerAnalyzer.FIRST_TRACK_LAYER, "对象 1", 0, kind = LayerKind.MOTION),
                EventLayer(AutoLayerAnalyzer.FIRST_TRACK_LAYER + 1, "对象 2", 0, kind = LayerKind.MOTION)
            ),
            rules = listOf(
                LayerRule.Track(3, AutoLayerAnalyzer.FIRST_TRACK_LAYER, listOf(LayerRule.Key(0L, 0, 0, 5, 5)), 40_000L),
                LayerRule.Track(4, AutoLayerAnalyzer.FIRST_TRACK_LAYER + 1, listOf(LayerRule.Key(0L, 0, 0, 6, 6)), 40_000L)
            ),
            report = report()
        )
        val twice = once.withAutoLayers(second)
        assertEquals(listOf("手工", "对象 1", "对象 2"), twice.layers.map { it.name })
        assertTrue(twice.rules.none { it is LayerRule.PixelSet })
        assertEquals(setOf(1, 2, 3), twice.rules.map { it.id }.toSet())
        assertNotNull(twice.layer(1))
        assertFalse(twice.layer(1)!!.visible)
        assertEquals(2, twice.autoLayers().size)
    }

    @Test
    fun `the result carries a noise layer and orders rules flicker, objects, noise, hot pixel`() {
        val s = Stream()
        for (k in 0 until 20_000) s.add(300, 200, k and 1, k * 100L)             // hot pixel, 2 s
        for (k in 0 until 25) blob(s, 100 + k * 8, 100, k * 40_000L)           // an object
        val r = analyse(s)
        assertEquals(1, r.layers.count { it.kind == LayerKind.NOISE })
        assertEquals(1, r.rules.count { it is LayerRule.Noise })
        val kinds = r.rules.map { rule -> r.layers.single { it.id == rule.layerId }.kind }
        val core = kinds.filter { it != LayerKind.FLICKER }
        assertEquals(LayerKind.MOTION, core.first())
        assertEquals(listOf(LayerKind.NOISE, LayerKind.HOT_PIXEL), core.takeLast(2))
        assertTrue(core.dropLast(2).all { it == LayerKind.MOTION })
        if (LayerKind.FLICKER in kinds) assertEquals(LayerKind.FLICKER, kinds.first())
        assertTrue(r.report.describe().contains("噪声层"))

        val without = analyse(s, AutoLayerAnalyzer.Config(noiseLayer = false))
        assertTrue(without.layers.none { it.kind == LayerKind.NOISE })
        assertTrue(without.rules.none { it is LayerRule.Noise })
        assertFalse(without.report.describe().contains("噪声层"))

        // Installed in a set: the hot pixel keeps its layer (it beats the noise verdict) and an
        // isolated event elsewhere is noise.
        val set = LayerSet(baseEventTsUs = 0L).withAutoLayers(r)
        assertTrue(set.isStateful)
        val hot = set.layers.single { it.kind == LayerKind.HOT_PIXEL }.id
        val noise = set.layers.single { it.kind == LayerKind.NOISE }.id
        val xyp = intArrayOf((300 shl 11) or (200 shl 1), (900 shl 11) or (600 shl 1))
        val ts = intArrayOf(1_000_000, 1_000_000)
        val ids = IntArray(2)
        LayerAssigner(set, w, h).assign(xyp, ts, 0, 2, ids)
        assertEquals(hot, ids[0])
        assertEquals(noise, ids[1])
    }

    @Test
    fun `the motion pass can run on the denoised stream`() {
        // A solid 48×48 ON object, its events spread over the whole window, survives the MLPF
        // (99 % accepted in the Python port); the sparse 2 px grid of blob() is rejected wholesale,
        // which is the denoiser doing its job, and a phase pattern repeating every 40 ms would be
        // read as 50 Hz flicker and masked before the motion pass, so the spread covers 40 ms.
        val s = Stream()
        for (k in 0 until 25) {
            val x0 = 100 + k * 8
            for (dy in 0 until 48) for (dx in 0 until 48) {
                s.add(x0 + dx, 100 + dy, 1, k * 40_000L + ((dx + dy) % 40) * 1000L)
            }
        }
        val r = analyse(s, AutoLayerAnalyzer.Config(denoiseMotionPass = true))
        assertTrue(r.report.describe(), r.rules.count { it is LayerRule.Track } >= 1)
        assertEquals(1, r.rules.count { it is LayerRule.Noise })
        val plain = analyse(s, AutoLayerAnalyzer.Config(denoiseMotionPass = false))
        assertTrue(plain.rules.count { it is LayerRule.Track } >= 1)
    }

    private fun report() = AutoLayerAnalyzer.Report(0L, 0L, 0, 0, 16, 0, 0, 0, 0, 0L, 0L)
}
