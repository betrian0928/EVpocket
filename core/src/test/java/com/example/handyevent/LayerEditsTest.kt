package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** The editor's commit and overlay as pure functions: what the phone's playback screen builds, now in the core. */
class LayerEditsTest {

    private val base = LayerSet(baseEventTsUs = 1_000L)

    /** A ring-shaped cluster in a 10 × 8 box at (20, 30). */
    private val ring = PixelMask.build(10, 8) { mx, my -> mx == 0 || my == 0 || mx == 9 || my == 7 }

    @Test
    fun `a tapped cluster becomes a hidden one-keyframe track that holds for the window`() {
        val sel = LayerEdits.Selection(20, 30, 30, 38, ring)
        val r = LayerEdits.commit(base, sel, 100_000L, 600_000L, LayerEdits.Commit.CUT)
        assertEquals(1, r.layerId)
        val layer = r.set.layer(1)!!
        assertEquals("层 1", layer.name)
        assertEquals(LayerSet.paletteColor(1), layer.colorArgb)
        assertFalse(layer.visible)
        assertEquals(LayerKind.MANUAL, layer.kind)
        val track = r.rule as LayerRule.Track
        assertEquals(listOf(LayerRule.Key(100_000L, 20, 30, 30, 38, ring)), track.keys)
        assertEquals(500_000L, track.holdUs)
        assertEquals(100_000L, track.t0Us)
        assertEquals(600_000L, track.t1Us)
        // Membership: the ring's pixels inside the window, not its hole, not outside the window.
        assertEquals(1, r.set.layerOf(20, 30, 1, 100_000L))
        assertEquals(0, r.set.layerOf(25, 34, 1, 300_000L))
        assertEquals(1, r.set.layerOf(29, 37, 0, 599_999L))
        assertEquals(0, r.set.layerOf(20, 30, 1, 600_000L))
        assertEquals(0, r.set.layerOf(20, 30, 1, 99_999L))
    }

    @Test
    fun `a marquee becomes a box rule, and so does a mask that does not cover the box`() {
        val box = LayerEdits.commit(base, LayerEdits.Selection(5, 6, 50, 40), 0L, 10_000L, LayerEdits.Commit.LABEL)
        assertEquals(LayerRule.BoxTime(1, 1, 5, 6, 50, 40, 0L, 10_000L), box.rule)
        assertTrue(box.set.layer(1)!!.visible)
        // The phone only makes a track when the shape is exactly the box's size.
        val stale = LayerEdits.Selection(20, 30, 31, 38, ring)
        assertNull(stale.shape)
        assertTrue(LayerEdits.commit(base, stale, 0L, 10_000L, LayerEdits.Commit.CUT).rule is LayerRule.BoxTime)
    }

    @Test
    fun `isolate shows the new layer alone and ids continue after the existing ones`() {
        val existing = base
            .withLayer(EventLayer(3, "热像素", LayerSet.paletteColor(3), kind = LayerKind.HOT_PIXEL))
            .withRule(LayerRule.BoxTime(7, 3, 0, 0, 4, 4, 0L, 1_000L))
        val r = LayerEdits.commit(existing, LayerEdits.Selection(10, 10, 20, 20), 0L, 50_000L, LayerEdits.Commit.ISOLATE)
        assertEquals(4, r.layerId)
        assertEquals(8, r.rule.id)
        assertFalse(r.set.baseVisible)
        assertFalse(r.set.layer(3)!!.visible)
        assertTrue(r.set.layer(4)!!.visible)
        assertEquals(LayerSet.paletteColor(4), r.set.layer(4)!!.colorArgb)
        // The rest of the set is untouched.
        assertEquals(existing.rules + r.rule, r.set.rules)
    }

    @Test
    fun `window defaults and clamping follow the phone`() {
        assertEquals(0L, LayerEdits.defaultWindowStart(10_000L))
        assertEquals(960_000L, LayerEdits.defaultWindowStart(1_000_000L))
        assertEquals(0L to 10_000L, LayerEdits.clampWindow(-5L, 3L, 2_000_000L))
        // Only the start is pulled into the recording; the end just stays at least MIN_WINDOW_US after it.
        assertEquals(2_000_000L to 3_100_000L, LayerEdits.clampWindow(3_000_000L, 3_100_000L, 2_000_000L))
        assertEquals(2_000_000L to 2_010_000L, LayerEdits.clampWindow(3_000_000L, 1_000_000L, 2_000_000L))
        assertEquals(100L to 600_100L, LayerEdits.clampWindow(100L, 600_100L, 2_000_000L))
    }

    @Test
    fun `the window buttons follow the phone - start here, end here, a length, to the end`() {
        // Start here: a later end stays, an earlier or missing one becomes MIN_WINDOW_US after.
        assertEquals(200_000L to 260_000L, LayerEdits.windowStartingAt(200_000L, 260_000L))
        assertEquals(200_000L to 210_000L, LayerEdits.windowStartingAt(200_000L, 150_000L))
        assertEquals(200_000L to 210_000L, LayerEdits.windowStartingAt(200_000L, -1L))
        // End here: an earlier start stays (at least MIN_WINDOW_US before), a missing one is one pre-roll before.
        assertEquals(100_000L to 200_000L, LayerEdits.windowEndingAt(200_000L, 100_000L))
        assertEquals(190_000L to 200_000L, LayerEdits.windowEndingAt(200_000L, 200_000L))
        assertEquals(160_000L to 200_000L, LayerEdits.windowEndingAt(200_000L, -1L))
        assertEquals(0L to 5_000L, LayerEdits.windowEndingAt(5_000L, -1L))
        // A length keeps the start or takes the default one; to the end runs past the last event.
        assertEquals(100_000L to 600_000L, LayerEdits.windowOfLength(100_000L, 900_000L, 500_000L))
        assertEquals(860_000L to 960_000L, LayerEdits.windowOfLength(-1L, 900_000L, 100_000L))
        assertEquals(100_000L to 2_000_001L, LayerEdits.windowToEnd(100_000L, 900_000L, 2_000_000L))
        assertEquals(860_000L to 2_000_001L, LayerEdits.windowToEnd(-1L, 900_000L, 2_000_000L))
    }

    private fun mf(id: Int, layer: Int, windowUs: Long = 40_000L, t0: Long = 0L) =
        LayerRule.MotionField(id, layer, windowUs, t0, LongArray(2), LongArray(2), BooleanArray(2))

    @Test
    fun `type names are the sidecar's`() {
        assertEquals("box_time", LayerEdits.typeName(LayerRule.BoxTime(1, 1, 0, 0, 1, 1, 0L, 1L)))
        assertEquals("noise", LayerEdits.typeName(LayerRule.Noise(id = 1, layerId = 1)))
        assertEquals("motion_field", LayerEdits.typeName(mf(1, 1)))
        assertEquals("track", LayerEdits.typeName(LayerRule.Track(1, 1, listOf(LayerRule.Key(0L, 0, 0, 1, 1)), holdUs = 1L)))
    }

    @Test
    fun `a re-run replaces the layers it made, layers with other rules stay`() {
        val c = LayerSet.paletteColor(1)
        val set = base
            .withLayer(EventLayer(1, "背景（运动场）", c, kind = LayerKind.BACKGROUND))
            .withLayer(EventLayer(2, "对象", c, kind = LayerKind.MOTION))
            .withLayer(EventLayer(3, "手动", c))
            .withLayer(EventLayer(4, "空层", c))
            .withRule(mf(1, 1))
            .withRule(mf(2, 2))
            .withRule(LayerRule.BoxTime(3, 2, 0, 0, 4, 4, 0L, 10L))
            .withRule(LayerRule.BoxTime(4, 3, 0, 0, 4, 4, 0L, 10L))
        val out = LayerEdits.withoutLayersOfTypes(set, setOf("motion_field"))
        assertEquals(listOf(2, 3, 4), out.layers.map { it.id })
        assertEquals(listOf(2, 3, 4), out.rules.map { it.id })
        assertTrue(LayerEdits.withoutLayersOfTypes(set, emptySet()) === set)
    }

    @Test
    fun `merge - fresh ids after the base's, background rules below everything, the rest on top, rebased`() {
        val baseSet = LayerSet(baseEventTsUs = 1_000L)
            .withLayer(EventLayer(1, "热像素", LayerSet.paletteColor(1), kind = LayerKind.HOT_PIXEL))
            .withRule(LayerRule.BoxTime(5, 1, 0, 0, 4, 4, 0L, 1_000L))
        // A supplier that wrote against a base 1 ms earlier.
        val incoming = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "背景", 0xFF5B7C99.toInt(), kind = LayerKind.BACKGROUND))
            .withLayer(EventLayer(2, "物体", 0xFFFF8C42.toInt(), visible = false, kind = LayerKind.MOTION))
            .withRule(mf(1, 1, t0 = 1_000L))
            .withRule(LayerRule.BoxTime(2, 2, 10, 10, 20, 20, 1_000L, 5_000L))
            .withRule(LayerRule.BoxTime(3, 9, 0, 0, 1, 1, 0L, 1L))          // layer 9 is not in the set: dropped
        val m = LayerEdits.merge(baseSet, incoming)
        assertEquals(1_000L, m.baseEventTsUs)
        assertEquals(listOf(1, 2, 3), m.layers.map { it.id })
        assertEquals(EventLayer(2, "背景", 0xFF5B7C99.toInt(), kind = LayerKind.BACKGROUND), m.layer(2))
        assertEquals(EventLayer(3, "物体", 0xFFFF8C42.toInt(), visible = false, kind = LayerKind.MOTION), m.layer(3))
        assertEquals(listOf(6, 5, 7), m.rules.map { it.id })
        val bg = m.rules[0] as LayerRule.MotionField
        assertEquals(2, bg.layerId)
        assertEquals(0L, bg.t0Us)
        assertEquals(LayerRule.BoxTime(7, 3, 10, 10, 20, 20, 0L, 4_000L), m.rules[2])
    }

    @Test
    fun `addedBy gives what a full result added to its input`() {
        val input = base.withLayer(EventLayer(1, "盒", LayerSet.paletteColor(1))).withRule(LayerRule.BoxTime(1, 1, 0, 0, 4, 4, 0L, 10L))
        val result = input.withLayer(EventLayer(2, "背景", LayerSet.paletteColor(2), kind = LayerKind.BACKGROUND)).withRuleFirst(mf(2, 2))
        val added = LayerEdits.addedBy(result, input)
        assertEquals(listOf(2), added.layers.map { it.id })
        assertEquals(listOf(2), added.rules.map { it.id })
        assertEquals(result.baseEventTsUs, added.baseEventTsUs)
    }

    @Test
    fun `motion grid - one window length and phase, disabled rules do not count`() {
        assertNull(LayerEdits.motionGridProblem(base))
        assertNull(LayerEdits.motionGridProblem(base.withRule(mf(1, 1)).withRule(mf(2, 1, t0 = 80_000L))))
        assertTrue(LayerEdits.motionGridProblem(base.withRule(mf(1, 1)).withRule(mf(2, 1, t0 = 20_000L)))!!.contains("相位"))
        assertTrue(LayerEdits.motionGridProblem(base.withRule(mf(1, 1)).withRule(mf(2, 1, windowUs = 50_000L))) != null)
        assertNull(LayerEdits.motionGridProblem(base.withRule(mf(1, 1)).withRule(mf(2, 1, t0 = 20_000L).withEnabled(false))))
    }

    @Test
    fun `outlines - boxes always, tracks while alive or selected, cells while active or selected, verdict rules never`() {
        val cells = LayerRule.PixelSet(3, 2, cellSize = 1, cols = 64, rows = 48, cells = intArrayOf(0, 64 * 2 + 5), t0Us = 0L, t1Us = 1_000L)
        val set = base
            .withLayer(EventLayer(1, "盒", LayerSet.paletteColor(1), visible = false))
            .withLayer(EventLayer(2, "热像素", LayerSet.paletteColor(2), kind = LayerKind.HOT_PIXEL))
            .withLayer(EventLayer(4, "对象", LayerSet.paletteColor(4), kind = LayerKind.MOTION))
            .withLayer(EventLayer(5, "噪声", LayerSet.paletteColor(5), kind = LayerKind.NOISE))
            .withRule(LayerRule.BoxTime(1, 1, 10, 10, 20, 20, 500L, 900L))
            .withRule(cells)
            .withRule(
                LayerRule.Track(
                    4, 4,
                    keys = listOf(LayerRule.Key(0L, 0, 0, 10, 8, ring), LayerRule.Key(1_000L, 10, 0, 20, 8, ring)),
                    holdUs = 100L
                )
            )
            .withRule(LayerRule.Noise(id = 5, layerId = 5, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8))

        val at = LayerEdits.outlinesAt(set, 500L, selectedLayerId = 0, width = 64, height = 48)
        assertEquals(listOf(1, 3, 3, 4), at.map { it.ruleId })
        val box = at[0]
        assertTrue(box.active && box.hidden && !box.selected)
        assertEquals("盒", box.label)
        // Single-pixel cells are padded by 2 px and clamped to the sensor; they carry no label.
        assertEquals(listOf(0, 0, 3, 3), at[1].let { listOf(it.x0, it.y0, it.x1, it.y1) })
        assertEquals(listOf(3, 0, 8, 5), at[2].let { listOf(it.x0, it.y0, it.x1, it.y1) })
        assertEquals("", at[1].label)
        // The track halfway between its keyframes, with the later keyframe's shape (ties go to the later one).
        val track = at[3]
        assertEquals(listOf(5, 0, 15, 8), listOf(track.x0, track.y0, track.x1, track.y1))
        assertEquals(ring, track.mask)

        // After everything: the box stays (dim), the cells and the track go unless their layer is selected.
        val late = LayerEdits.outlinesAt(set, 5_000L, selectedLayerId = 0, width = 64, height = 48)
        assertEquals(listOf(1), late.map { it.ruleId })
        assertFalse(late[0].active)
        val lateSelected = LayerEdits.outlinesAt(set, 5_000L, selectedLayerId = 4, width = 64, height = 48)
        val first = lateSelected.single { it.ruleId == 4 }
        assertTrue(first.selected && !first.active)
        assertEquals(listOf(0, 0, 10, 8), listOf(first.x0, first.y0, first.x1, first.y1))
        assertEquals(2, LayerEdits.outlinesAt(set, 5_000L, selectedLayerId = 2, width = 64, height = 48).count { it.ruleId == 3 })
    }
}
