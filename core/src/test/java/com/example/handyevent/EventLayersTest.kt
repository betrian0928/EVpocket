package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EventLayersTest {

    private fun packed(x: Int, y: Int, p: Int) = (x shl 11) or (y shl 1) or p

    private val base = 1_000_000L

    private fun hiddenBox(id: Int = 1, polarity: Int? = null) = LayerSet(baseEventTsUs = base)
        .withLayer(EventLayer(id, "A", 0xFFFF0000.toInt(), visible = false))
        .withRule(
            LayerRule.BoxTime(
                id = 1, layerId = id,
                x0 = 100, y0 = 50, x1 = 200, y1 = 150,
                t0Us = 10_000, t1Us = 20_000, polarity = polarity
            )
        )

    @Test
    fun `hidden manual layer removes only its box and time window`() {
        val set = hiddenBox()
        val xyp = intArrayOf(
            packed(150, 100, 1),   // inside, in window → removed
            packed(150, 100, 0),   // inside, in window → removed
            packed(250, 100, 1),   // outside box → kept
            packed(150, 100, 1),   // after window → kept
            packed(199, 149, 1),   // last inside pixel, last µs → removed
            packed(200, 150, 1)    // x1/y1 are exclusive → kept
        )
        val ts = intArrayOf(1_015_000, 1_015_000, 1_015_000, 1_025_000, 1_019_999, 1_010_000)
        val stats = LayerFilterStats()

        val kept = set.filterInPlace(xyp, ts, 0, xyp.size, stats)

        assertEquals(3, kept)
        assertArrayEquals(
            intArrayOf(packed(250, 100, 1), packed(150, 100, 1), packed(200, 150, 1)),
            xyp.copyOf(3)
        )
        assertArrayEquals(intArrayOf(1_015_000, 1_025_000, 1_010_000), ts.copyOf(3))
        assertEquals(6L, stats.input)
        assertEquals(3L, stats.removed)
    }

    @Test
    fun `polarity restricted rule leaves the other polarity alone`() {
        val set = hiddenBox(polarity = 1)
        val xyp = intArrayOf(packed(150, 100, 1), packed(150, 100, 0))
        val ts = intArrayOf(1_015_000, 1_015_000)
        assertEquals(1, set.filterInPlace(xyp, ts, 0, 2))
        assertEquals(packed(150, 100, 0), xyp[0])
    }

    @Test
    fun `last matching rule wins so a later smaller box refines an earlier one`() {
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "outer", 1, visible = false))
            .withLayer(EventLayer(2, "inner", 2, visible = true))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 100, 100, 0, 1_000))
            .withRule(LayerRule.BoxTime(2, 2, 40, 40, 60, 60, 0, 1_000))
        assertEquals(1, set.layerOf(10, 10, 1, 500))
        assertEquals(2, set.layerOf(50, 50, 1, 500))
        assertEquals(0, set.layerOf(50, 50, 1, 5_000))
        val xyp = intArrayOf(packed(10, 10, 1), packed(50, 50, 1), packed(50, 50, 1))
        val ts = intArrayOf(500, 500, 5_000)
        assertEquals(2, set.filterInPlace(xyp, ts, 0, 3))
        assertEquals(packed(50, 50, 1), xyp[0])
        assertEquals(5_000, ts[1])
    }

    @Test
    fun `solo shows one layer and hides the base and every other layer`() {
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "A", 1))
            .withLayer(EventLayer(2, "B", 2))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 10, 10, 0, 100))
            .withRule(LayerRule.BoxTime(2, 2, 20, 0, 30, 10, 0, 100))
            .solo(2)
        assertFalse(set.baseVisible)
        assertFalse(set.isLayerVisible(1))
        assertTrue(set.isLayerVisible(2))
        val xyp = intArrayOf(packed(5, 5, 1), packed(25, 5, 0), packed(500, 300, 1))
        val ts = intArrayOf(50, 50, 50)
        assertEquals(1, set.filterInPlace(xyp, ts, 0, 3))
        assertEquals(packed(25, 5, 0), xyp[0])
        val restored = set.showAll()
        assertTrue(restored.isIdentity)
    }

    @Test
    fun `identity set and out-of-window slices are returned untouched`() {
        val identity = LayerSet(baseEventTsUs = base).withLayer(EventLayer(1, "A", 1))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 10, 10, 0, 100))
        assertTrue(identity.isIdentity)
        val xyp = intArrayOf(packed(5, 5, 1), packed(5, 5, 1))
        val ts = intArrayOf(1_000_010, 1_000_020)
        assertEquals(2, identity.filterInPlace(xyp, ts, 0, 2))

        val hidden = identity.withLayerVisible(1, false)
        assertFalse(hidden.isIdentity)
        val lateTs = intArrayOf(1_001_000, 1_002_000)   // entirely after the rule window
        val lateXyp = intArrayOf(packed(5, 5, 1), packed(5, 5, 1))
        assertEquals(2, hidden.filterInPlace(lateXyp, lateTs, 0, 2))
        assertArrayEquals(intArrayOf(packed(5, 5, 1), packed(5, 5, 1)), lateXyp)
    }

    @Test
    fun `compaction respects a non-zero offset`() {
        val set = hiddenBox()
        val xyp = intArrayOf(-1, -1, packed(150, 100, 1), packed(250, 100, 1), packed(150, 100, 0), -1)
        val ts = intArrayOf(0, 0, 1_015_000, 1_015_000, 1_015_000, 0)
        assertEquals(1, set.filterInPlace(xyp, ts, 2, 3))
        assertEquals(packed(250, 100, 1), xyp[2])
        assertEquals(-1, xyp[0])
        assertEquals(-1, xyp[1])
    }

    @Test
    fun `disabled rules and removed layers drop out of the predicate`() {
        val set = hiddenBox()
        assertTrue(set.withRuleEnabled(1, false).isIdentity)
        val without = set.withoutLayer(1)
        assertTrue(without.rules.isEmpty())
        assertTrue(without.layers.isEmpty())
        assertEquals(2, set.nextLayerId())
        assertEquals(2, set.nextRuleId())
    }

    @Test
    fun `sidecar json round trip is lossless`() {
        val set = LayerSet(baseEventTsUs = 123_456_789L)
            .withLayer(EventLayer(1, "摆 \"A\"\n", 0xFFFFD166.toInt(), visible = false))
            .withLayer(EventLayer(2, "B", 0x8038E69A.toInt(), visible = true, kind = LayerKind.MOTION))
            .withRule(LayerRule.BoxTime(1, 1, 100, 50, 200, 150, 10_000, 20_000, polarity = 0))
            .withRule(LayerRule.BoxTime(2, 2, 0, 0, 1280, 720, 0, 5_000_000, enabled = false))
            .withBaseVisible(false)
        val json = set.toJson()
        val parsed = LayerSet.fromJson(json)
        assertEquals(set, parsed)
        assertEquals(json, parsed.toJson())
    }

    @Test
    fun `sidecar parser tolerates unknown rule types and missing optional keys`() {
        val json = """
            {"version": 1, "base_event_ts_us": 5,
             "layers": [{"id": 3, "name": "x"}],
             "rules": [
               {"type": "future_rule", "id": 9, "layer": 3},
               {"type": "box_time", "id": 1, "layer": 3, "x0": 1, "y0": 2, "x1": 3, "y1": 4, "t0_us": 0, "t1_us": 10}
             ]}
        """.trimIndent()
        val set = LayerSet.fromJson(json)
        assertEquals(5L, set.baseEventTsUs)
        assertTrue(set.baseVisible)
        assertEquals(1, set.layers.size)
        assertEquals(LayerSet.paletteColor(3), set.layers[0].colorArgb)
        assertEquals(1, set.rules.size)
        assertEquals(3, set.rules[0].layerId)
    }
}
