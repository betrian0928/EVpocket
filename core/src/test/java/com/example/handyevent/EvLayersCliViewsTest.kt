package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** `evlayers ablate --views`: named views of a sidecar, each a complete layer set (the object-layer experiment's cut / keep points). */
class EvLayersCliViewsTest {

    /** Three nested boxes, outermost rule first, so the last match (the innermost box) wins. */
    private val nested: LayerSet = LayerSet(baseEventTsUs = 0L)
        .withLayer(EventLayer(1, "core", 0, visible = true))
        .withLayer(EventLayer(2, "ring", 0, visible = true))
        .withLayer(EventLayer(3, "outer", 0, visible = true))
        .withRule(LayerRule.BoxTime(1, 3, 0, 0, 300, 300, 0L, 1_000L))
        .withRule(LayerRule.BoxTime(2, 2, 50, 50, 250, 250, 0L, 1_000L))
        .withRule(LayerRule.BoxTime(3, 1, 100, 100, 200, 200, 0L, 1_000L))

    /** Whether an event at (x, y) at time 500 is in B under [set]. */
    private fun shown(set: LayerSet, x: Int, y: Int): Boolean = set.isLayerVisible(set.layerOf(x, y, 1, 500L))

    @Test
    fun `solo keeps only the named layers and hide removes only them`() {
        val text = """
            # keep the two inner layers, cut them, and a one-layer control
            keep 100 solo 1,2   # inner two
            cut  100 hide 1,2

            ctl  5   hide 3
        """.trimIndent()
        val points = EvLayersCli.views(text, nested)
        assertEquals(listOf("keep_100", "cut_100", "ctl_5"), points.map { it.id })
        assertEquals(listOf("solo:1+2", "hide:1+2", "hide:3"), points.map { it.label })
        assertEquals(listOf(100, 100, 5), points.map { it.param })

        val (keep, cut, ctl) = points.map { it.set }
        // core (150,150), ring (60,60), outer (10,10), outside every box (400,400)
        assertEquals(listOf(true, true, false, false), listOf(shown(keep, 150, 150), shown(keep, 60, 60), shown(keep, 10, 10), shown(keep, 400, 400)))
        assertEquals(listOf(false, false, true, true), listOf(shown(cut, 150, 150), shown(cut, 60, 60), shown(cut, 10, 10), shown(cut, 400, 400)))
        assertEquals(listOf(true, true, false, true), listOf(shown(ctl, 150, 150), shown(ctl, 60, 60), shown(ctl, 10, 10), shown(ctl, 400, 400)))
        assertFalse(keep.baseVisible)
        assertTrue(cut.baseVisible)
        // keep and cut partition every event: the two views are complements
        for ((x, y) in listOf(150 to 150, 60 to 60, 10 to 10, 400 to 400, 199 to 199, 200 to 200)) {
            assertTrue(shown(keep, x, y) != shown(cut, x, y))
        }
        // the rules are the sidecar's own: a view changes visibility, never membership
        for (p in points) assertEquals(nested.rules, p.set.rules)
    }

    @Test
    fun `malformed views are refused with the line they are on`() {
        fun refused(text: String): String = assertThrows(IllegalArgumentException::class.java) { EvLayersCli.views(text, nested, "v.txt") }.message!!
        assertTrue(refused("keep 100 solo 9").startsWith("v.txt:1: no layer 9"))
        assertTrue(refused("keep 100 solo 0").contains("no layer 0"))
        assertTrue(refused("\nkeep 100 show 1").startsWith("v.txt:2: the operation"))
        assertTrue(refused("keep 100 solo").startsWith("v.txt:1: want"))
        assertTrue(refused("none 1 hide 1").contains("not 'none'"))
        assertTrue(refused("Keep 1 hide 1").contains("not 'Keep'"))
        assertTrue(refused("keep x hide 1").contains("integer"))
        assertTrue(refused("keep 1 hide 1,1").contains("named twice"))
    }
}
