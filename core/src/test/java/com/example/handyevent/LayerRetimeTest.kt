package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** An existing rule's time span changed as the timeline's grips change it ([LayerEdits.withStart] and the rest). */
class LayerRetimeTest {

    private val duration = 10_000_000L
    private val min = LayerEdits.MIN_WINDOW_US

    private fun box(t0: Long, t1: Long, id: Int = 1, layer: Int = 1) = LayerRule.BoxTime(id, layer, 10, 10, 20, 20, t0, t1)

    @Test
    fun `a box's edges move inside the recording, keep the other edge and a minimum length`() {
        val b = box(1_000_000L, 2_000_000L)
        assertEquals(box(500_000L, 2_000_000L), LayerEdits.withStart(b, 500_000L, duration))
        assertEquals(box(0L, 2_000_000L), LayerEdits.withStart(b, -3_000_000L, duration))
        assertEquals(box(2_000_000L - min, 2_000_000L), LayerEdits.withStart(b, 2_500_000L, duration))
        assertEquals(box(1_000_000L, 4_000_000L), LayerEdits.withEnd(b, 4_000_000L, duration))
        assertEquals(box(1_000_000L, 1_000_000L + min), LayerEdits.withEnd(b, 0L, duration))
        // At or past the last event the window runs to the end, the last event included.
        assertEquals(box(1_000_000L, duration + 1), LayerEdits.withEnd(b, duration, duration))
        assertEquals(box(1_000_000L, duration + 1), LayerEdits.withEnd(b, duration + 5_000_000L, duration))
        // Unchanged: the same instance, so a caller can tell nothing moved.
        assertSame(b, LayerEdits.withStart(b, 1_000_000L, duration))
        assertSame(b, LayerEdits.withEnd(b, 2_000_000L, duration))
    }

    @Test
    fun `a box moves as a whole and stops at either end of the recording`() {
        val b = box(1_000_000L, 2_000_000L)
        assertTrue(LayerEdits.canMove(b, duration))
        assertEquals(box(1_250_000L, 2_250_000L), LayerEdits.movedBy(b, 250_000L, duration))
        assertEquals(box(0L, 1_000_000L), LayerEdits.movedBy(b, -5_000_000L, duration))
        assertEquals(box(duration + 1 - 1_000_000L, duration + 1), LayerEdits.movedBy(b, 50_000_000L, duration))
        // A window that already covers the whole recording has nowhere to go.
        assertFalse(LayerEdits.canMove(box(0L, duration + 1), duration))
        assertFalse(LayerEdits.canMove(box(-5L, 2_000_000L), duration))
        assertSame(b, LayerEdits.movedBy(b, 0L, duration))
    }

    @Test
    fun `a pixel set keeps its cells`() {
        val p = LayerRule.PixelSet(3, 2, 4, 10, 8, intArrayOf(1, 5, 17), 0L, duration + 1)
        val moved = LayerEdits.withStart(p, 3_000_000L, duration) as LayerRule.PixelSet
        assertEquals(3_000_000L, moved.t0Us)
        assertEquals(duration + 1, moved.t1Us)
        assertTrue(moved.cells.contentEquals(p.cells))
        assertEquals(p.cellSize, moved.cellSize)
        assertTrue(LayerEdits.canMove(moved, duration))
        assertFalse(LayerEdits.canMove(p, duration))
    }

    @Test
    fun `a noise rule's end at the end of the recording is to the end again`() {
        val n = LayerRule.Noise(5, 3, thresholdLogit128 = 40)
        assertFalse(LayerEdits.canMove(n, duration))
        val late = LayerEdits.withStart(n, 2_000_000L, duration) as LayerRule.Noise
        assertEquals(2_000_000L, late.t0Us)
        assertEquals(Long.MAX_VALUE, late.t1Us)
        assertEquals(40, late.thresholdLogit128)
        val short = LayerEdits.withEnd(late, 6_000_000L, duration) as LayerRule.Noise
        assertEquals(6_000_000L, short.t1Us)
        assertTrue(LayerEdits.canMove(short, duration))
        assertEquals(Long.MAX_VALUE, (LayerEdits.withEnd(short, duration, duration) as LayerRule.Noise).t1Us)
        assertEquals(duration - 1, (LayerEdits.withEnd(short, duration - 1, duration) as LayerRule.Noise).t1Us)
        val moved = LayerEdits.movedBy(short, -1_000_000L, duration) as LayerRule.Noise
        assertEquals(1_000_000L, moved.t0Us)
        assertEquals(5_000_000L, moved.t1Us)
    }

    private val ring = PixelMask.build(10, 8) { mx, my -> mx == 0 || my == 0 || mx == 9 || my == 7 }

    @Test
    fun `a one-keyframe track is as constant as a box - its keyframe follows the start`() {
        val t = LayerRule.Track(7, 4, listOf(LayerRule.Key(1_000_000L, 20, 30, 30, 38, ring)), holdUs = 500_000L, leadUs = 200_000L)
        assertEquals(800_000L, t.t0Us)
        assertTrue(LayerEdits.canMove(t, duration))
        val later = LayerEdits.withStart(t, 1_200_000L, duration) as LayerRule.Track
        assertEquals(1_200_000L, later.t0Us)
        assertEquals(1_500_000L, later.t1Us)
        assertEquals(1, later.keys.size)
        assertEquals(LayerRule.Key(1_200_000L, 20, 30, 30, 38, ring), later.keys.first())
        assertEquals(0L, later.leadUs)
        // The same pixels inside the new span as before.
        for (tUs in longArrayOf(1_200_000L, 1_300_000L, 1_499_999L)) for (y in 30 until 38) for (x in 20 until 30) {
            assertEquals(t.matches(x, y, 1, tUs), later.matches(x, y, 1, tUs))
        }
        assertFalse(later.matches(20, 30, 1, 1_500_000L))
        val longer = LayerEdits.withEnd(later, 3_000_000L, duration) as LayerRule.Track
        assertEquals(1_200_000L, longer.t0Us)
        assertEquals(3_000_000L, longer.t1Us)
        val moved = LayerEdits.movedBy(longer, 1_000_000L, duration) as LayerRule.Track
        assertEquals(2_200_000L, moved.keys.first().tUs)
        assertEquals(4_000_000L, moved.t1Us)
    }

    @Test
    fun `a tracked object's keyframes stay - only the lead and hold change`() {
        val keys = listOf(
            LayerRule.Key(1_000_000L, 0, 0, 10, 10),
            LayerRule.Key(2_000_000L, 50, 0, 60, 10)
        )
        val t = LayerRule.Track(8, 4, keys, holdUs = 100_000L)
        assertFalse(LayerEdits.canMove(t, duration))
        assertSame(t, LayerEdits.movedBy(t, 300_000L, duration))
        val lead = LayerEdits.withStart(t, 600_000L, duration) as LayerRule.Track
        assertEquals(keys, lead.keys)
        assertEquals(400_000L, lead.leadUs)
        // The start stops at the first keyframe, the end just after the last.
        assertEquals(0L, (LayerEdits.withStart(t, 1_700_000L, duration) as LayerRule.Track).leadUs)
        assertEquals(1L, (LayerEdits.withEnd(t, 1_500_000L, duration) as LayerRule.Track).holdUs)
        assertEquals(duration + 1 - 2_000_000L, (LayerEdits.withEnd(t, duration, duration) as LayerRule.Track).holdUs)
        assertEquals(500_000L, (LayerEdits.withEnd(t, 2_500_000L, duration) as LayerRule.Track).holdUs)
    }

    @Test
    fun `a motion field drops whole windows and never grows`() {
        // A 3 × 2 velocity grid, 6 windows of 40 ms from 1 s, window 2 without motion, per-window thresholds.
        val cells = 6
        val params = (0 until 6).map { w -> if (w == 2) null else LongArray(2 * cells) { (w * 100 + it).toLong() } }
        val m = LayerRule.MotionField.of(
            9, 5, 40_000L, 1_000_000L, params, thresholds = intArrayOf(3, -1, 4, 5, -1, 6),
            gridCols = 3, gridRows = 2, cellPx = 100
        )
        val other = LayerRule.MotionField.of(10, 6, 40_000L, 1_000_000L, List(6) { longArrayOf(1L, 2L) })
        assertFalse(LayerEdits.canMove(m, duration))
        // The start snaps to the nearest window edge: 1.000 + 1.6 windows → 2 windows dropped.
        val trimmed = LayerEdits.withStart(m, 1_064_000L, duration) as LayerRule.MotionField
        assertEquals(1_080_000L, trimmed.t0Us)
        assertEquals(4, trimmed.windows)
        assertEquals(m.t1Us, trimmed.t1Us)
        for (w in 0 until 4) {
            assertEquals(m.present[w + 2], trimmed.present[w])
            assertEquals(m.thresholdAt(w + 2), trimmed.thresholdAt(w))
            for (c in 0 until cells) {
                assertEquals(m.vxFp[(w + 2) * cells + c], trimmed.vxFp[w * cells + c])
                assertEquals(m.vyFp[(w + 2) * cells + c], trimmed.vyFp[w * cells + c])
            }
        }
        // Still on the grid every motion field shares.
        assertNull(LayerEdits.motionGridProblem(LayerSet(0L, rules = listOf(trimmed, other))))
        // It keeps at least one window, and does not grow back past the windows it has.
        assertEquals(1, (LayerEdits.withStart(m, 5_000_000L, duration) as LayerRule.MotionField).windows)
        assertSame(m, LayerEdits.withStart(m, 0L, duration))
        assertSame(m, LayerEdits.withEnd(m, duration, duration))
        val head = LayerEdits.withEnd(m, 1_100_000L, duration) as LayerRule.MotionField
        assertEquals(1_000_000L, head.t0Us)
        assertEquals(3, head.windows)
        assertEquals(1, (LayerEdits.withEnd(m, 0L, duration) as LayerRule.MotionField).windows)
        // A field whose last window runs past the last event, or whose first starts before 0, is drawn from 0 to the
        // end: an edge grabbed there and left there keeps every window.
        val over = LayerRule.MotionField.of(11, 5, 40_000L, -30_000L, List(251) { longArrayOf(1L, 2L) })
        val end = over.t1Us - 35_000L
        assertSame(over, LayerEdits.withEnd(over, end, end))
        assertSame(over, LayerEdits.withEnd(over, Long.MAX_VALUE, end))
        assertSame(over, LayerEdits.withStart(over, 0L, end))
        assertSame(over, LayerEdits.withStart(over, Long.MIN_VALUE, end))
        assertEquals(250, (LayerEdits.withEnd(over, end - 10_000L, end) as LayerRule.MotionField).windows)
    }

    @Test
    fun `a replaced rule keeps its priority`() {
        val a = box(0L, 1_000_000L, id = 1, layer = 1)
        val b = box(0L, 1_000_000L, id = 2, layer = 2)
        val set = LayerSet(0L, listOf(EventLayer(1, "a", 0), EventLayer(2, "b", 0)), listOf(a, b))
        // Both boxes cover pixel (15, 15); the later rule (b) wins.
        assertEquals(2, set.layerOf(15, 15, 1, 500_000L))
        val shorter = LayerEdits.withEnd(b, 400_000L, duration)
        val replaced = set.withRuleReplaced(shorter)
        assertEquals(listOf(1, 2), replaced.rules.map { it.id })
        assertEquals(2, replaced.layerOf(15, 15, 1, 300_000L))
        assertEquals(1, replaced.layerOf(15, 15, 1, 500_000L))
        // withRule puts a rule on top instead: a's edit would have made it win.
        assertEquals(listOf(2, 1), set.withRule(LayerEdits.withEnd(a, 2_000_000L, duration)).rules.map { it.id })
        assertEquals(listOf(1, 2), set.withRuleReplaced(LayerEdits.withEnd(a, 2_000_000L, duration)).rules.map { it.id })
    }
}
