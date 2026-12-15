package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.random.Random

/**
 * Tracks with pixel shapes: the mask type and its runs, the resampling rule, the lead, the
 * sidecar, and a fixture the PC tool checks itself against (`evt3_layers.py selftest --fixtures`).
 */
class TrackMaskTest {

    private fun shaped(t: Long, x0: Int, y0: Int, x1: Int, y1: Int, shape: (Int, Int) -> Boolean) =
        LayerRule.Key(t, x0, y0, x1, y1, PixelMask.build(x1 - x0, y1 - y0, shape))

    private val band = { mx: Int, my: Int -> abs(mx - my) <= 2 }
    private fun leftHalf(width: Int) = { mx: Int, _: Int -> mx < width / 2 }

    @Test
    fun `runs round trip and refuse runs that do not fit`() {
        val ring = PixelMask.build(10, 8) { mx, my -> mx in 2..7 && my in 1..6 && !(mx in 4..5 && my in 3..4) }
        assertEquals(32, ring.count)
        val runs = ring.toRuns()
        assertEquals(runs.size, ring.runCount())
        assertEquals(80, runs.sum())
        assertEquals(ring, PixelMask.fromRuns(10, 8, runs))
        assertEquals(ring.hashCode(), PixelMask.fromRuns(10, 8, runs).hashCode())
        assertTrue(ring[2, 1])
        assertFalse(ring[4, 3])
        assertFalse(ring[0, 0])

        val empty = PixelMask.build(10, 8) { _, _ -> false }
        assertArrayEquals(intArrayOf(80), empty.toRuns())
        assertEquals(1, empty.runCount())
        val full = PixelMask.build(10, 8) { _, _ -> true }
        assertArrayEquals(intArrayOf(0, 80), full.toRuns())
        assertEquals(2, full.runCount())
        assertEquals(80, full.count)
        assertNotEquals(full, PixelMask.build(8, 10) { _, _ -> true })   // same bits, other shape

        // runCountOf works a word at a time: a shape whose runs straddle word boundaries.
        val wide = PixelMask.build(100, 3) { mx, my -> (mx + my) % 7 < 3 }
        assertEquals(wide.toRuns().size, wide.runCount())
        assertEquals(wide, PixelMask.fromRuns(100, 3, wide.toRuns()))
        var seen = 0
        wide.forEachPixel { mx, my -> assertTrue((mx + my) % 7 < 3); seen++ }
        assertEquals(wide.count, seen)

        for (bad in listOf(intArrayOf(79), intArrayOf(0, 81), intArrayOf(-1, 81), intArrayOf(40, 40, 1))) {
            try {
                PixelMask.fromRuns(10, 8, bad)
                fail("accepted ${bad.toList()}")
            } catch (e: IllegalArgumentException) {
            }
        }
        try {
            LayerRule.Key(0L, 0, 0, 10, 8, PixelMask.build(9, 8) { _, _ -> true })
            fail("accepted a mask of the wrong size")
        } catch (e: IllegalArgumentException) {
        }
    }

    @Test
    fun `a translating shape keeps its pixels and leaves the rest of the box alone`() {
        val track = LayerRule.Track(
            id = 1, layerId = 1, holdUs = 40_000L,
            keys = listOf(shaped(0L, 100, 100, 120, 120, band), shaped(1_000_000L, 200, 100, 220, 120, band))
        )
        assertTrue(track.hasMasks)
        val box = IntArray(4)
        assertTrue(track.boxAt(500_000L, box))
        assertEquals(listOf(150, 100, 170, 120), box.toList())
        assertTrue(track.matches(155, 105, 0, 500_000L))      // mx 5, my 5: on the band
        assertTrue(track.matches(157, 105, 1, 500_000L))      // mx 7, my 5: band edge
        assertFalse(track.matches(158, 105, 1, 500_000L))     // mx 8, my 5: in the box, off the band
        assertFalse(track.matches(165, 105, 0, 500_000L))
        assertFalse(track.matches(149, 105, 0, 500_000L))     // outside the box
        // Held after the last keyframe, at the last box.
        assertTrue(track.matches(205, 105, 0, 1_020_000L))
        assertFalse(track.matches(215, 105, 0, 1_020_000L))
        assertFalse(track.matches(205, 105, 0, 1_040_000L))
        // Every pixel of a keyframe's own shape matches at its time, nothing else in the box does.
        for (my in 0 until 20) for (mx in 0 until 20) {
            assertEquals(band(mx, my), track.matches(100 + mx, 100 + my, 0, 0L))
        }
    }

    @Test
    fun `a growing box stretches the nearer keyframe's shape by nearest neighbour`() {
        val track = LayerRule.Track(
            id = 1, layerId = 1, holdUs = 1L,
            keys = listOf(shaped(0L, 0, 0, 10, 10, leftHalf(10)), shaped(1_000_000L, 0, 0, 30, 30, leftHalf(30)))
        )
        val box = IntArray(4)
        // Halfway: box 0..20, a tie → the later keyframe's 30-wide shape; mx = x * 30 / 20.
        assertTrue(track.boxAt(500_000L, box))
        assertEquals(listOf(0, 0, 20, 20), box.toList())
        assertTrue(track.keyAt(500_000L) === track.keys[1])
        assertTrue(track.matches(9, 0, 0, 500_000L))        // 9 * 30 / 20 = 13 < 15
        assertFalse(track.matches(10, 0, 0, 500_000L))      // 15
        // Before the midpoint the earlier shape (10 wide) is stretched onto the 18-wide box.
        assertTrue(track.boxAt(400_000L, box))
        assertEquals(18, box[2])
        assertTrue(track.keyAt(400_000L) === track.keys[0])
        assertTrue(track.matches(8, 0, 0, 400_000L))        // 8 * 10 / 18 = 4 < 5
        assertFalse(track.matches(9, 0, 0, 400_000L))       // 5
        assertTrue(track.maskAt(400_000L) === track.keys[0].mask)
        assertNull(track.maskAt(1_000_001L))
    }

    /**
     * matches() turns away events outside the union of the keyframes' boxes before interpolating (2026-12-11, a playback
     * hot spot). Random tracks that move, grow, shrink and cross, with and without shapes, against membership spelled out
     * from [LayerRule.Track.boxAt] and [LayerRule.Track.maskAt]: the same answer for every probe, edges included.
     */
    @Test
    fun `the union-box shortcut changes no answer`() {
        val rnd = Random(20261211)
        val box = IntArray(4)
        var inside = 0
        var probes = 0
        repeat(300) { trackNo ->
            var t = rnd.nextLong(0L, 50_000L)
            val keys = List(1 + rnd.nextInt(6)) {
                t += 1L + rnd.nextLong(30_000L)
                val x0 = rnd.nextInt(-20, 1_250)
                val y0 = rnd.nextInt(-20, 700)
                val x1 = x0 + 1 + rnd.nextInt(80)
                val y1 = y0 + 1 + rnd.nextInt(60)
                if (rnd.nextInt(3) == 0) LayerRule.Key(t, x0, y0, x1, y1)
                else shaped(t, x0, y0, x1, y1) { mx, my -> (mx * 7 + my * 3 + trackNo) % 5 < 3 }
            }
            val track = LayerRule.Track(trackNo, 1, keys, holdUs = 1L + rnd.nextLong(20_000L), leadUs = rnd.nextLong(20_000L))
            val xs = keys.flatMap { listOf(it.x0 - 1, it.x0, it.x1 - 1, it.x1) }
            val ys = keys.flatMap { listOf(it.y0 - 1, it.y0, it.y1 - 1, it.y1) }
            repeat(2_000) {
                val tRel = rnd.nextLong(track.t0Us - 2_000L, track.t1Us + 2_000L)
                // A third of the probes in or just around the box at that time (the shapes), the rest half on a
                // keyframe's edge or one off it, where a wrong shortcut would show first, half anywhere.
                val aim = rnd.nextInt(3) == 0 && track.boxAt(tRel, box)
                val x = when {
                    aim -> rnd.nextInt(box[0] - 1, box[2] + 1)
                    rnd.nextBoolean() -> xs[rnd.nextInt(xs.size)]
                    else -> rnd.nextInt(-30, 1_340)
                }
                val y = when {
                    aim -> rnd.nextInt(box[1] - 1, box[3] + 1)
                    rnd.nextBoolean() -> ys[rnd.nextInt(ys.size)]
                    else -> rnd.nextInt(-30, 770)
                }
                val expected = track.boxAt(tRel, box) && x >= box[0] && x < box[2] && y >= box[1] && y < box[3] &&
                    track.maskAt(tRel).let { m ->
                        m == null || m[(x - box[0]) * m.width / (box[2] - box[0]), (y - box[1]) * m.height / (box[3] - box[1])]
                    }
                assertEquals("track $trackNo at ($x, $y, $tRel)", expected, track.matches(x, y, 0, tRel))
                if (expected) inside++
                probes++
            }
        }
        assertTrue("enough probes land inside: $inside of $probes", inside > probes / 20)
    }

    @Test
    fun `lead holds the first keyframe before it and ties go to the later keyframe`() {
        val track = LayerRule.Track(
            id = 1, layerId = 1, holdUs = 20_000L, leadUs = 20_000L,
            keys = listOf(shaped(100_000L, 0, 0, 10, 10, leftHalf(10)), shaped(200_000L, 50, 0, 60, 10, leftHalf(10)))
        )
        assertEquals(80_000L, track.t0Us)
        assertEquals(220_000L, track.t1Us)
        assertTrue(track.matches(3, 5, 0, 80_000L))
        assertFalse(track.matches(7, 5, 0, 80_000L))
        assertFalse(track.matches(3, 5, 0, 79_999L))
        val box = IntArray(4)
        assertTrue(track.boxAt(90_000L, box))
        assertEquals(listOf(0, 0, 10, 10), box.toList())
        assertTrue(track.keyAt(90_000L) === track.keys[0])
        assertTrue(track.keyAt(149_999L) === track.keys[0])
        assertTrue(track.keyAt(150_000L) === track.keys[1])
        assertTrue(track.keyAt(219_999L) === track.keys[1])
        assertNull(track.keyAt(220_000L))
        val shifted = track.shiftedBy(-80_000L) as LayerRule.Track
        assertEquals(0L, shifted.t0Us)
        assertTrue(shifted.keys.all { it.mask != null })
        try {
            LayerRule.Track(1, 1, track.keys, 1L, leadUs = -1L)
            fail("accepted a negative lead")
        } catch (e: IllegalArgumentException) {
        }
    }

    @Test
    fun `shapes and lead survive the sidecar and an old sidecar still reads as boxes`() {
        val set = LayerSet(baseEventTsUs = 77L)
            .withLayer(EventLayer(1, "对象 1", 0xFF00FF00.toInt(), kind = LayerKind.MOTION))
            .withLayer(EventLayer(2, "框", 0xFFFF0000.toInt()))
            .withRule(
                LayerRule.Track(
                    1, 1, listOf(shaped(0L, 10, 20, 30, 50, band), shaped(500L, 40, 20, 60, 50, leftHalf(20))),
                    holdUs = 40L, leadUs = 20L
                )
            )
            .withRule(LayerRule.Track(2, 2, listOf(LayerRule.Key(0L, 0, 0, 5, 5)), holdUs = 10L))
        val json = set.toJson()
        assertTrue(json.contains("\"lead_us\": 20"))
        val back = LayerSet.fromJson(json)
        assertEquals(set, back)
        assertEquals(json, back.toJson())
        val track = back.rules[0] as LayerRule.Track
        assertEquals(20L, track.leadUs)
        assertTrue(track.matches(12, 22, 0, 0L))
        assertFalse(track.matches(18, 22, 0, 0L))

        val old = """{"version": 1, "base_event_ts_us": 5, "layers": [{"id": 1, "name": "x"}],
            "rules": [{"type": "track", "id": 1, "layer": 1, "hold_us": 40000, "enabled": true, "keys": [[0,1,2,3,4],[50,5,6,35,46]]}]}"""
        val parsed = LayerSet.fromJson(old).rules.single() as LayerRule.Track
        assertEquals(0L, parsed.leadUs)
        assertFalse(parsed.hasMasks)
        assertEquals(0L, parsed.t0Us)
        assertTrue(parsed.matches(1, 2, 0, 0L))

        // Runs that do not cover the box make the track unreadable: it is skipped, not fatal.
        val broken = """{"version": 1, "layers": [], "rules": [{"type": "track", "id": 1, "layer": 1, "hold_us": 10,
            "keys": [[0,0,0,4,4,[3,3]]]}, {"type": "box_time", "id": 2, "layer": 1, "x0": 0, "y0": 0, "x1": 1, "y1": 1, "t0_us": 0, "t1_us": 1}]}"""
        assertEquals(listOf(2), LayerSet.fromJson(broken).rules.map { it.id })

        // withAutoLayers renumbers and keeps the shapes and the lead.
        val result = AutoLayerAnalyzer.Result(
            layers = listOf(EventLayer(AutoLayerAnalyzer.FIRST_TRACK_LAYER, "对象 1", 0, kind = LayerKind.MOTION)),
            rules = listOf(set.rules[0].withLayer(AutoLayerAnalyzer.FIRST_TRACK_LAYER)),
            report = AutoLayerAnalyzer.Report(0L, 0L, 0, 0, 16, 0, 0, 0, 0, 0L, 0L)
        )
        val installed = LayerSet(baseEventTsUs = 77L).withAutoLayers(result)
        val auto = installed.rules.single() as LayerRule.Track
        assertTrue(auto.hasMasks)
        assertEquals(20L, auto.leadUs)
    }

    /** Three masked tracks: translating, growing then losing its shape, and a one-keyframe checkerboard. */
    private fun maskedSet(base: Long = 1_000_000L): LayerSet = LayerSet(baseEventTsUs = base)
        .withLayer(EventLayer(1, "带", 0, visible = false))
        .withLayer(EventLayer(2, "长", 0, visible = true))
        .withLayer(EventLayer(3, "棋", 0, visible = false))
        .withRule(
            LayerRule.Track(
                1, 1, listOf(shaped(0L, 100, 100, 140, 140, band), shaped(600_000L, 300, 160, 340, 200, band)),
                holdUs = 40_000L
            )
        )
        .withRule(
            LayerRule.Track(
                2, 2,
                listOf(
                    shaped(100_000L, 500, 300, 520, 320, leftHalf(20)),
                    shaped(400_000L, 500, 300, 560, 360, leftHalf(60)),
                    LayerRule.Key(700_000L, 520, 300, 600, 400)
                ),
                holdUs = 100_000L, leadUs = 50_000L
            )
        )
        .withRule(
            LayerRule.Track(
                3, 3, listOf(shaped(300_000L, 110, 110, 130, 130) { mx, my -> (mx + my) % 2 == 0 }),
                holdUs = 100_000L
            )
        )

    /** (tRel, x, y, p) around the tracks' spans and boxes, plus the edges and ties that matter. */
    private fun points(set: LayerSet, n: Int, random: Random): List<IntArray> {
        val out = ArrayList<IntArray>()
        val tracks = set.rules.filterIsInstance<LayerRule.Track>()
        val box = IntArray(4)
        for (i in 0 until n) {
            val track = tracks[random.nextInt(tracks.size)]
            val t = if (random.nextInt(8) == 0) random.nextLong(-50_000L, 900_000L)
            else track.t0Us + random.nextLong(0L, track.t1Us - track.t0Us + 1L)
            // Around the tube's box at that time (the first keyframe's when t is outside the span).
            if (!track.boxAt(t, box)) {
                val k = track.keys.first()
                box[0] = k.x0; box[1] = k.y0; box[2] = k.x1; box[3] = k.y1
            }
            val x = (box[0] - 5 + random.nextInt(box[2] - box[0] + 10)).coerceIn(0, SensorDefaults.CAM_W - 1)
            val y = (box[1] - 5 + random.nextInt(box[3] - box[1] + 10)).coerceIn(0, SensorDefaults.CAM_H - 1)
            out += intArrayOf(t.toInt(), x, y, random.nextInt(2))
        }
        for (track in tracks) for (t in listOf(track.t0Us - 1, track.t0Us, track.t1Us - 1, track.t1Us)) {
            val k = track.keys.first()
            out += intArrayOf(t.toInt(), k.x0 + 1, k.y0 + 1, 0)
        }
        for (track in tracks) for (i in 1 until track.keys.size) {
            val a = track.keys[i - 1]
            val b = track.keys[i]
            val mid = (a.tUs + b.tUs) / 2
            for (dt in listOf(-1L, 0L, 1L)) for (x in a.x0..a.x1 step 3) {
                out += intArrayOf((mid + dt).toInt(), x, (a.y0 + a.y1) / 2, 1)
            }
        }
        return out
    }

    @Test
    fun `assigner and filterInPlace agree with the predicate under masked tracks`() {
        val random = Random(5)
        val set = maskedSet()
        val base = set.baseEventTsUs
        val pts = points(set, 20_000, random).sortedBy { it[0] }
        val xyp = IntArray(pts.size) { (pts[it][1] shl 11) or (pts[it][2] shl 1) or pts[it][3] }
        val ts = IntArray(pts.size) { (pts[it][0] + base).toInt() }
        val expected = IntArray(pts.size) { set.layerOf(pts[it][1], pts[it][2], pts[it][3], pts[it][0].toLong()) }
        assertTrue(expected.count { it == 1 } > 100)
        assertTrue(expected.count { it == 2 } > 100)
        assertTrue(expected.count { it == 3 } > 10)
        assertTrue(expected.count { it == 0 } > 100)
        val ids = IntArray(pts.size)
        LayerAssigner(set).assign(xyp, ts, 0, pts.size, ids)
        assertArrayEquals(expected, ids)
        val copyX = xyp.copyOf()
        val copyT = ts.copyOf()
        val kept = set.filterInPlace(copyX, copyT, 0, pts.size)
        assertEquals(expected.count { set.isLayerVisible(it) }, kept)
    }

    @Test
    fun `fixture for the PC predicate`() {
        val set = maskedSet()
        val dir = File("build/layer-fixtures").also { it.mkdirs() }
        File(dir, "track_mask_layers.json").writeText(set.toJson())
        val pts = points(set, 5_000, Random(9))
        File(dir, "track_mask_points.csv").bufferedWriter().use { w ->
            w.write("t_us,x,y,p,layer\n")
            for (p in pts) {
                w.write("${p[0] + set.baseEventTsUs},${p[1]},${p[2]},${p[3]},${set.layerOf(p[1], p[2], p[3], p[0].toLong())}\n")
            }
        }
        assertTrue(File(dir, "track_mask_points.csv").length() > 0)
    }
}
