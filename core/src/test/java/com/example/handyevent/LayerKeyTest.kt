package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** Keyframes added to a committed track by later taps (2026-11-28): the cut follows the object. */
class LayerKeyTest {

    private val base = LayerSet(baseEventTsUs = 1_000L)
    private val square = PixelMask.build(10, 10) { _, _ -> true }

    /** A tap at (20..30, 30..40) committed over [100 ms, 600 ms) as a hidden one-keyframe track, on layer 1. */
    private fun committed(): LayerEdits.Result =
        LayerEdits.commit(base, LayerEdits.Selection(20, 30, 30, 40, square), 100_000L, 600_000L, LayerEdits.Commit.CUT)

    @Test
    fun `a tap's keyframe sits in the middle of the window its shape was measured over`() {
        assertEquals(980_000L, LayerEdits.keyTimeFor(1_000_000L, 40_000L))
        assertEquals(0L, LayerEdits.keyTimeFor(10_000L, 40_000L))
    }

    @Test
    fun `the target is the selected rule when it is a track, else the selected layer's only track`() {
        val r = committed()
        val track = r.rule as LayerRule.Track
        assertSame(track, LayerEdits.keyTarget(r.set, selectedLayerId = 0, selectedRuleId = track.id))
        assertSame(track, LayerEdits.keyTarget(r.set, selectedLayerId = 1))
        assertNull(LayerEdits.keyTarget(r.set, selectedLayerId = 0))
        // A layer with two tracks is ambiguous without a selected rule; a box rule is no target.
        val two = r.set.withRule(track.copy(id = 9))
        assertNull(LayerEdits.keyTarget(two, selectedLayerId = 1))
        val box = LayerEdits.commit(base, LayerEdits.Selection(0, 0, 5, 5), 0L, 10_000L, LayerEdits.Commit.LABEL)
        assertNull(LayerEdits.keyTarget(box.set, selectedLayerId = box.layerId, selectedRuleId = box.rule.id))
    }

    @Test
    fun `a keyframe inside the span makes the box move and keeps both ends`() {
        val r = committed()
        val track = r.rule as LayerRule.Track
        // The object moved 40 px to the right by 300 ms.
        val k = LayerEdits.addKey(r.set, track, LayerEdits.Selection(60, 30, 70, 40, square), 300_000L, holdUs = 20_000L)
        val t = k.rule as LayerRule.Track
        assertEquals(listOf(100_000L, 300_000L), t.keys.map { it.tUs })
        assertEquals(100_000L, t.t0Us)
        assertEquals(600_000L, t.t1Us)
        assertEquals(0L, t.leadUs)
        assertEquals(300_000L, t.holdUs)
        // Halfway (200 ms) the box is halfway: 40..50; the old place is free, the new one not yet reached.
        val box = IntArray(4)
        assertTrue(t.boxAt(200_000L, box))
        assertEquals(listOf(40, 30, 50, 40), box.toList())
        assertEquals(1, k.set.layerOf(45, 35, 1, 200_000L))
        assertEquals(0, k.set.layerOf(25, 35, 1, 200_000L))
        assertEquals(0, k.set.layerOf(65, 35, 1, 200_000L))
        // After the last keyframe its box holds to the old end.
        assertEquals(1, k.set.layerOf(65, 35, 1, 599_999L))
        assertEquals(0, k.set.layerOf(65, 35, 1, 600_000L))
        // Same layer, same rule id and priority.
        assertEquals(r.layerId, k.layerId)
        assertEquals(track.id, t.id)
        assertEquals(r.set.rules.map { it.id }, k.set.rules.map { it.id })
    }

    @Test
    fun `a keyframe past the end extends the track by the hold, one before the start moves the start`() {
        val r = committed()
        val track = r.rule as LayerRule.Track
        val late = LayerEdits.addKey(r.set, track, LayerEdits.Selection(60, 30, 70, 40, square), 800_000L, holdUs = 20_000L).rule as LayerRule.Track
        assertEquals(listOf(100_000L, 800_000L), late.keys.map { it.tUs })
        assertEquals(820_000L, late.t1Us)
        val early = LayerEdits.addKey(r.set, track, LayerEdits.Selection(0, 30, 10, 40, square), 50_000L, holdUs = 20_000L).rule as LayerRule.Track
        assertEquals(listOf(50_000L, 100_000L), early.keys.map { it.tUs })
        assertEquals(50_000L, early.t0Us)
        assertEquals(600_000L, early.t1Us)
    }

    @Test
    fun `a keyframe at an existing time replaces it, and a marquee gives a box keyframe`() {
        val r = committed()
        val track = r.rule as LayerRule.Track
        val k = LayerEdits.addKey(r.set, track, LayerEdits.Selection(21, 31, 31, 41), 100_000L, holdUs = 20_000L).rule as LayerRule.Track
        assertEquals(1, k.keys.size)
        assertEquals(LayerRule.Key(100_000L, 21, 31, 31, 41, null), k.keys.single())
        assertEquals(600_000L, k.t1Us)
    }

    @Test
    fun `an empty tap on a cut track's object says to tap it in the A view`() {
        val r = committed()                                   // layer 1 is hidden: a cut
        assertTrue(LayerEdits.emptyTapText(r.set, 1, 0, layersApplied = true, windowUs = 40_000L).contains("切到 A 视图"))
        assertEquals("此处 40 ms 内没有事件", LayerEdits.emptyTapText(r.set, 1, 0, layersApplied = false, windowUs = 40_000L))
        assertEquals("此处 10 ms 内没有事件", LayerEdits.emptyTapText(r.set, 0, 0, layersApplied = true, windowUs = 10_000L))
        val shown = r.set.withLayerVisible(1, true)
        assertEquals("此处 40 ms 内没有事件", LayerEdits.emptyTapText(shown, 1, 0, layersApplied = true, windowUs = 40_000L))
    }

    @Test
    fun `a commit puts its keyframe at the tap's time and holds the shape to both ends of the window`() {
        val tap = LayerEdits.keyTimeFor(1_000_000L, 40_000L)            // the frame at 1.00 s: its window's middle
        val r = LayerEdits.commit(base, LayerEdits.Selection(20, 30, 30, 40, square), 500_000L, 1_500_000L, LayerEdits.Commit.CUT, keyUs = tap)
        val t = r.rule as LayerRule.Track
        assertEquals(980_000L, t.keys.single().tUs)
        assertEquals(480_000L, t.leadUs)
        assertEquals(520_000L, t.holdUs)
        assertEquals(500_000L, t.t0Us)
        assertEquals(1_500_000L, t.t1Us)
        // The same tube as a keyframe at the start: the shape everywhere in the window, nowhere outside it.
        val atStart = LayerEdits.commit(base, LayerEdits.Selection(20, 30, 30, 40, square), 500_000L, 1_500_000L, LayerEdits.Commit.CUT)
        for (tUs in longArrayOf(499_999L, 500_000L, 980_000L, 1_499_999L, 1_500_000L)) {
            assertEquals(atStart.set.layerOf(25, 35, 1, tUs), r.set.layerOf(25, 35, 1, tUs))
        }
        // A tap outside the window is held to its nearer end.
        val outside = LayerEdits.commit(base, LayerEdits.Selection(20, 30, 30, 40, square), 500_000L, 1_500_000L, LayerEdits.Commit.CUT, keyUs = 2_000_000L)
        assertEquals(1_499_999L, (outside.rule as LayerRule.Track).keys.single().tUs)
    }

    @Test
    fun `retiming a one-keyframe track keeps its keyframe's time while it is inside the span`() {
        val r = LayerEdits.commit(base, LayerEdits.Selection(20, 30, 30, 40, square), 500_000L, 1_500_000L, LayerEdits.Commit.CUT, keyUs = 980_000L)
        val t = r.rule as LayerRule.Track
        val earlier = LayerEdits.withStart(t, 200_000L, 10_000_000L) as LayerRule.Track
        assertEquals(980_000L, earlier.keys.single().tUs)
        assertEquals(200_000L, earlier.t0Us)
        assertEquals(1_500_000L, earlier.t1Us)
        val shorter = LayerEdits.withEnd(t, 700_000L, 10_000_000L) as LayerRule.Track
        assertEquals(699_999L, shorter.keys.single().tUs)        // past the new end: held to it
        assertEquals(500_000L, shorter.t0Us)
        assertEquals(700_000L, shorter.t1Us)
    }

    @Test
    fun `removing a keyframe keeps the span and interpolates across the gap`() {
        val r = committed()                                     // one keyframe at 100 ms, span [100 ms, 600 ms)
        val track = r.rule as LayerRule.Track
        assertNull(LayerEdits.removeKey(r.set, track, 100_000L, 40_000L))   // a single keyframe stays
        // Keyframes at 100, 300 and 500 ms, the middle one off (the object at 60..70 instead of 40..50).
        var set = r.set
        var t = track
        for ((tUs, x0) in listOf(300_000L to 60, 500_000L to 60)) {
            val k = LayerEdits.addKey(set, t, LayerEdits.Selection(x0, 30, x0 + 10, 40, square), tUs, holdUs = 20_000L)
            set = k.set
            t = k.rule as LayerRule.Track
        }
        assertNull(LayerEdits.removeKey(set, t, 400_000L, 40_000L))          // nothing within 40 ms of 400 ms
        // Halfway between two keyframes the later one's shape is drawn (Track.keyAt): that is the one removed.
        val tie = LayerEdits.removeKey(set, t, 400_000L, 100_000L)!!.rule as LayerRule.Track
        assertEquals(listOf(100_000L, 300_000L), tie.keys.map { it.tUs })
        assertEquals(t.keyAt(400_000L)!!.tUs, 500_000L)
        val removed = LayerEdits.removeKey(set, t, 310_000L, 40_000L)!!
        val u = removed.rule as LayerRule.Track
        assertEquals(listOf(100_000L, 500_000L), u.keys.map { it.tUs })
        assertEquals(t.t0Us, u.t0Us)
        assertEquals(t.t1Us, u.t1Us)
        assertEquals(t.id, u.id)
        // At 300 ms the box is now halfway between 20..30 and 60..70: 40..50.
        val box = IntArray(4)
        assertTrue(u.boxAt(300_000L, box))
        assertEquals(listOf(40, 30, 50, 40), box.toList())
        // Removing the first or the last keyframe keeps both ends too.
        val noFirst = LayerEdits.removeKey(set, t, 100_000L, 0L)!!.rule as LayerRule.Track
        assertEquals(100_000L, noFirst.t0Us)
        assertEquals(t.t1Us, noFirst.t1Us)
        val noLast = LayerEdits.removeKey(set, t, 520_000L, 40_000L)!!.rule as LayerRule.Track
        assertEquals(listOf(100_000L, 300_000L), noLast.keys.map { it.tUs })
        assertEquals(t.t1Us, noLast.t1Us)
        assertEquals(t.t0Us, noLast.t0Us)
    }

    @Test
    fun `a tap on a keyframe's frame replaces that keyframe instead of adding one beside it`() {
        val r = committed()
        val ks = LayerEdits.addKey(r.set, r.rule as LayerRule.Track, LayerEdits.Selection(60, 30, 70, 40, square), 300_000L, holdUs = 20_000L)
        val k = ks.rule as LayerRule.Track                     // keyframes at 100 and 300 ms
        // On the frame of the 300 ms keyframe a 40 ms tap measures 20 ms earlier: with half its window as the range it
        // replaces that keyframe; without a range it lands beside it; farther than the range it is added.
        val sel = LayerEdits.Selection(62, 30, 72, 40, square)
        val replaced = LayerEdits.addKey(ks.set, k, sel, 280_000L, holdUs = 20_000L, replaceWithinUs = 20_000L).rule as LayerRule.Track
        assertEquals(listOf(100_000L, 280_000L), replaced.keys.map { it.tUs })
        assertEquals(k.t1Us, replaced.t1Us)
        val beside = LayerEdits.addKey(ks.set, k, sel, 280_000L, holdUs = 20_000L).rule as LayerRule.Track
        assertEquals(listOf(100_000L, 280_000L, 300_000L), beside.keys.map { it.tUs })
        val far = LayerEdits.addKey(ks.set, k, sel, 250_000L, holdUs = 20_000L, replaceWithinUs = 20_000L).rule as LayerRule.Track
        assertEquals(listOf(100_000L, 250_000L, 300_000L), far.keys.map { it.tUs })
    }

    @Test
    fun `adding a keyframe survives the sidecar round trip`() {
        val r = committed()
        val k = LayerEdits.addKey(r.set, r.rule as LayerRule.Track, LayerEdits.Selection(60, 30, 70, 40, square), 300_000L, 20_000L)
        val back = LayerSet.fromJson(k.set.toJson())
        assertEquals(k.set, back)
    }
}
