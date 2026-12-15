package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Colour slots for drawing by layer: the table, the bit packing the renderer relies on, the shades. */
class LayerPaletteTest {

    private fun packed(x: Int, y: Int, p: Int) = (x shl 11) or (y shl 1) or p

    @Test
    fun `layers get the slot of their colour, base and unknown ids are slot 0`() {
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "a", 0xFFFF0000.toInt()))
            .withLayer(EventLayer(2, "b", 0xFF00FF00.toInt(), visible = false))
            .withLayer(EventLayer(5, "c", 0xFFFF0000.toInt()))
        val p = LayerPalette.of(set)
        assertEquals(0, p.slotOf(0))
        assertEquals(1, p.slotOf(1))
        assertEquals(2, p.slotOf(2))
        assertEquals(1, p.slotOf(5))              // same colour, same slot
        assertEquals(0, p.slotOf(3))
        assertEquals(0, p.slotOf(99))
        assertEquals(0, p.slotOf(-1))
        assertEquals(3, p.slotCount)
        assertEquals(0xFFFF0000.toInt(), p.colors[1])
        assertEquals(0xFF00FF00.toInt(), p.colors[2])
        assertEquals(0, LayerPalette.EMPTY.slotOf(1))
        assertEquals(0, LayerPalette.of(LayerSet(0L)).slotOf(1))
    }

    @Test
    fun `beyond fifteen distinct colours the slots wrap`() {
        var set = LayerSet(baseEventTsUs = 0L)
        for (i in 1..20) set = set.withLayer(EventLayer(i, "l$i", 0xFF000000.toInt() or (i * 0x010203)))
        val p = LayerPalette.of(set)
        assertEquals(LayerPalette.MAX_SLOTS, p.slotCount)
        for (i in 1..15) assertEquals(i, p.slotOf(i))
        assertEquals(1, p.slotOf(16))
        assertEquals(5, p.slotOf(20))
        assertTrue((1..20).all { p.slotOf(it) in 1 until LayerPalette.MAX_SLOTS })
    }

    @Test
    fun `the slot travels in the spare bits and leaves x, y and polarity intact`() {
        for (x in intArrayOf(0, 1, 1279, 2047)) for (y in intArrayOf(0, 719, 1023)) for (p in 0..1) {
            for (slot in intArrayOf(0, 1, 7, 15)) {
                val v = LayerPalette.pack(packed(x, y, p), slot)
                assertEquals(x, LayerPalette.xOf(v))
                assertEquals(y, LayerPalette.yOf(v))
                assertEquals(p, LayerPalette.polarityOf(v))
                assertEquals(slot, LayerPalette.slotOf(v))
                assertEquals(packed(x, y, p), v and (LayerPalette.SLOT_MASK shl LayerPalette.SLOT_SHIFT).inv())
            }
        }
        val twice = LayerPalette.pack(LayerPalette.pack(packed(10, 20, 1), 3), 9)
        assertEquals(9, LayerPalette.slotOf(twice))
        assertEquals(10, LayerPalette.xOf(twice))
        // Unpacking x without the mask would read the slot bits as x: the renderer must mask.
        assertTrue((LayerPalette.pack(packed(10, 20, 1), 3) ushr 11) != 10)
    }

    @Test
    fun `the timeline queue carries packed slots to the consumer unchanged`() {
        val q = EventTimelineQueue(16)
        val xyp = intArrayOf(LayerPalette.pack(packed(5, 6, 1), 2), LayerPalette.pack(packed(7, 8, 0), 15))
        val ts = intArrayOf(100, 200)
        assertEquals(2, q.offerBatch(xyp, ts, 0, 2))
        val seen = ArrayList<Int>()
        q.drainUntil(1_000) { packed, _ -> seen += packed }
        assertEquals(xyp.toList(), seen)
        assertEquals(listOf(2, 15), seen.map { LayerPalette.slotOf(it) })
        assertEquals(listOf(5, 7), seen.map { LayerPalette.xOf(it) })
    }

    @Test
    fun `shader colour table and CPU shades agree on the maths`() {
        val red = 0xFFFF0000.toInt()
        val set = LayerSet(baseEventTsUs = 0L).withLayer(EventLayer(1, "r", red))
        val p = LayerPalette.of(set)
        val rgba = p.rgba()
        assertEquals(LayerPalette.MAX_SLOTS * 4, rgba.size)
        assertArrayEquals(floatArrayOf(0f, 0f, 0f, 0f), rgba.copyOfRange(0, 4), 0f)
        assertArrayEquals(floatArrayOf(1f, 0f, 0f, 1f), rgba.copyOfRange(4, 8), 0f)

        val bg = 0xFF1E2534.toInt()
        assertEquals(LayerPalette.blend(bg, red, LayerPalette.OFF_ALPHA), p.offColor(1, bg))
        assertEquals(red, LayerPalette.blend(bg, red, 255))
        assertEquals(bg, LayerPalette.blend(bg, red, 0))

        assertEquals(red, LayerPalette.towardsWhite(red, 255))
        assertEquals(0xFFFFFFFF.toInt(), LayerPalette.towardsWhite(red, 0))
        val half = LayerPalette.towardsWhite(red, 128)
        assertEquals(255, (half ushr 16) and 0xFF)
        assertEquals(127, (half ushr 8) and 0xFF)
        assertEquals(127, half and 0xFF)
    }
}
