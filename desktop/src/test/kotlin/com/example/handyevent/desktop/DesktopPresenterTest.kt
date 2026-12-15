package com.example.handyevent.desktop

import com.example.handyevent.EventLayer
import com.example.handyevent.LayerPalette
import com.example.handyevent.LayerSet
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The presenter's colours are the phone's (`EventRenderer`'s Canvas path), pixel by pixel. */
class DesktopPresenterTest {

    private fun packed(x: Int, y: Int, p: Int) = (x shl 11) or (y shl 1) or p

    private fun presenter(w: Int = 8, h: Int = 4) = DesktopPresenter(w, h).also { it.start() }

    @Test
    fun `nothing pushed draws the background and says so`() {
        val p = presenter()
        val out = IntArray(32)
        assertFalse(p.render(out, 10_000L))
        assertTrue(out.all { it == DesktopPresenter.ACCUM_BG })
    }

    @Test
    fun `accumulation - ON white, OFF blue inside the window, background outside, ages from the newest event`() {
        val p = presenter()
        p.pushEventsBatch(
            intArrayOf(packed(0, 0, 1), packed(1, 0, 0), packed(2, 0, 1)),
            intArrayOf(1_000, 15_000, 20_000),
            count = 3
        )
        val out = IntArray(32)
        assertTrue(p.render(out, windowUs = 10_000L))
        assertEquals(DesktopPresenter.ACCUM_BG, out[0])        // 19 ms old
        assertEquals(DesktopPresenter.ACCUM_OFF, out[1])       // 5 ms old
        assertEquals(DesktopPresenter.ACCUM_ON, out[2])        // newest
        assertEquals(DesktopPresenter.ACCUM_BG, out[3])        // never touched
        // Exactly the window's age is still inside (the phone's `ageUs <= winUs`).
        p.advanceEventClock(25_000)
        p.render(out, windowUs = 10_000L)
        assertEquals(DesktopPresenter.ACCUM_OFF, out[1])
        p.advanceEventClock(25_001)
        p.render(out, windowUs = 10_000L)
        assertEquals(DesktopPresenter.ACCUM_BG, out[1])
    }

    @Test
    fun `the fade tail blends towards the background as the phone does`() {
        val p = presenter()
        p.pushEventsBatch(intArrayOf(packed(0, 0, 1)), intArrayOf(0), count = 1)
        p.advanceEventClock(15_000)
        val out = IntArray(32)
        p.render(out, windowUs = 10_000L, fadeUs = 10_000L)
        val alpha = ((10_000L + 10_000L - 15_000L) * 255L / 10_000L).toInt()
        assertEquals(LayerPalette.blend(DesktopPresenter.ACCUM_BG, DesktopPresenter.ACCUM_ON, alpha), out[0])
        p.advanceEventClock(20_000)
        p.render(out, windowUs = 10_000L, fadeUs = 10_000L)
        assertEquals(DesktopPresenter.ACCUM_BG, out[0])
    }

    @Test
    fun `colour by layer - ON in the layer colour, OFF pulled to the background, base keeps polarity`() {
        val red = 0xFFFF5C70.toInt()
        val set = LayerSet(baseEventTsUs = 0L).withLayer(EventLayer(1, "对象", red))
        val palette = LayerPalette.of(set)
        val p = presenter()
        p.setLayerPalette(palette)
        p.colorByLayer = true
        p.pushEventsBatch(
            intArrayOf(packed(0, 0, 1), packed(1, 0, 0), packed(2, 0, 1)),
            intArrayOf(10, 20, 30),
            count = 3,
            layerIds = intArrayOf(1, 1, 0)
        )
        val out = IntArray(32)
        p.render(out, 10_000L)
        assertEquals(red, out[0])
        assertEquals(palette.offColor(palette.slotOf(1), DesktopPresenter.ACCUM_BG), out[1])
        assertEquals(DesktopPresenter.ACCUM_ON, out[2])
        // Off: the same events by polarity.
        p.colorByLayer = false
        p.render(out, 10_000L)
        assertEquals(DesktopPresenter.ACCUM_ON, out[0])
        assertEquals(DesktopPresenter.ACCUM_OFF, out[1])
    }

    @Test
    fun `time surface - the phone's decay, red ON and blue OFF towards white, layers through towardsWhite`() {
        val p = presenter()
        p.mode = DesktopPresenter.Mode.TIME_SURFACE
        p.pushEventsBatch(intArrayOf(packed(0, 0, 1), packed(1, 0, 0)), intArrayOf(0, 0), count = 2)
        p.advanceEventClock(30_000)
        val out = IntArray(32)
        p.render(out, 10_000L)
        val intensity = (kotlin.math.exp(-30.0 / 30.0) * 255).toInt()
        val fade = 255 - intensity
        assertEquals(0xFF000000.toInt() or (255 shl 16) or (fade shl 8) or fade, out[0])
        assertEquals(0xFF000000.toInt() or (fade shl 16) or (fade shl 8) or 255, out[1])
        assertEquals(DesktopPresenter.WHITE, out[2])
        p.advanceEventClock(400_000)                         // beyond the 300 ms horizon: white
        p.render(out, 10_000L)
        assertEquals(DesktopPresenter.WHITE, out[0])
    }

    @Test
    fun `events outside the sensor are ignored and start clears the frame`() {
        val p = presenter(w = 4, h = 2)
        p.pushEventsBatch(intArrayOf(packed(7, 0, 1), packed(1, 5, 1), packed(3, 1, 1)), intArrayOf(1, 2, 3), count = 3)
        val out = IntArray(8)
        p.render(out, 10_000L)
        assertEquals(1, out.count { it == DesktopPresenter.ACCUM_ON })
        assertEquals(DesktopPresenter.ACCUM_ON, out[1 * 4 + 3])
        p.start()
        assertFalse(p.render(out, 10_000L))
        assertTrue(out.all { it == DesktopPresenter.ACCUM_BG })
    }
}
