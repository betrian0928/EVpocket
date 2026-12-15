package com.example.handyevent.desktop

import com.example.handyevent.EventLayer
import com.example.handyevent.Evt3TimeIndex
import com.example.handyevent.LayerPalette
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import com.example.handyevent.PlaybackEngine
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.awt.EventQueue
import java.io.File
import javax.imageio.ImageIO

/**
 * A still frame of the desktop is the phone's pipeline end to end: the RAW decoded through the seek index, the
 * engine's frame job, the assignment pass and the B view's compaction, drawn by [DesktopPresenter]. Each frame here is
 * compared pixel for pixel with the accumulation computed straight from the event list ([SyntheticScene.expected]).
 */
class DesktopPlaybackTest {

    private val w = SyntheticScene.W
    private val h = SyntheticScene.H

    private fun inBox(s: SyntheticScene, i: Int, t0: Long, t1: Long): Boolean {
        val t = s.ts[i].toLong()
        return s.x(i) in 20 until 40 && s.y(i) in 10 until 30 && t >= t0 && t < t1
    }

    @Test
    fun `the A view frame is the exact accumulation of its window`() {
        val s = SyntheticScene.create()
        val index = Evt3TimeIndex.loadOrBuild(s.raw)!!
        val set = LayerSet(baseEventTsUs = index.firstEventUs)
        val frame = Snapshot.frame(s.raw, index, set, atRelUs = 150_000L, windowUs = 10_000L, applied = false)
        assertEquals(w, frame.width)
        assertEquals(h, frame.height)
        assertArrayEquals(s.expected(frame.targetUs, 10_000L), frame.pixels)
        assertTrue(frame.pixels.count { it != DesktopPresenter.ACCUM_BG } > 1_000)
    }

    @Test
    fun `the B view drops a hidden box layer and colour by layer paints a visible one`() {
        val s = SyntheticScene.create()
        val index = Evt3TimeIndex.loadOrBuild(s.raw)!!
        val base = index.firstEventUs
        // Rule times are relative to the first event; the box is active 100..200 ms of absolute time.
        val rule = LayerRule.BoxTime(1, 1, 20, 10, 40, 30, 100_000L - base, 200_000L - base)
        val hidden = LayerSet(baseEventTsUs = base)
            .withLayer(EventLayer(1, "盒子", LayerSet.paletteColor(1), visible = false))
            .withRule(rule)
        val at = 150_000L - base
        val b = Snapshot.frame(s.raw, index, hidden, atRelUs = at, windowUs = 20_000L, applied = true)
        assertArrayEquals(s.expected(b.targetUs, 20_000L, shown = { i -> !inBox(s, i, 100_000L, 200_000L) }), b.pixels)
        // Inside the box nothing is left in the window.
        for (y in 10 until 30) for (x in 20 until 40) assertEquals(DesktopPresenter.ACCUM_BG, b.pixels[y * w + x])

        val visible = hidden.withLayerVisible(1, true)
        val palette = LayerPalette.of(visible)
        val layerColor = LayerSet.paletteColor(1)
        val offColor = palette.offColor(palette.slotOf(1), DesktopPresenter.ACCUM_BG)
        val colored = Snapshot.frame(s.raw, index, visible, atRelUs = at, windowUs = 20_000L, byLayer = true, applied = true)
        assertArrayEquals(
            s.expected(colored.targetUs, 20_000L, color = { i ->
                val on = s.p(i) == 1
                when {
                    inBox(s, i, 100_000L, 200_000L) -> if (on) layerColor else offColor
                    on -> DesktopPresenter.ACCUM_ON
                    else -> DesktopPresenter.ACCUM_OFF
                }
            }),
            colored.pixels
        )
    }

    @Test
    fun `a window longer than the phone's 40 ms pre-roll is still complete`() {
        val s = SyntheticScene.create(seed = 11)
        val index = Evt3TimeIndex.loadOrBuild(s.raw)!!
        val set = LayerSet(baseEventTsUs = index.firstEventUs)
        val frame = Snapshot.frame(s.raw, index, set, atRelUs = 250_000L, windowUs = 100_000L, applied = false)
        val full = s.expected(frame.targetUs, 100_000L)
        assertArrayEquals(full, frame.pixels)
        // With the phone's pre-roll the pixels whose newest event is 40..100 ms old would be missing.
        val phone = s.expected(frame.targetUs, 100_000L, prerollUs = PlaybackEngine.FRAME_PREROLL_US)
        assertTrue(full.indices.count { full[it] != phone[it] } > 100)
    }

    @Test
    fun `the whole window renders off screen with a recording open`() {
        val s = SyntheticScene.create()
        val out = File.createTempFile("desktop-window", ".png").also { it.deleteOnExit() }
        val session = Snapshot.renderWindow(
            s.raw, sidecar = null, atRelUs = 120_000L, windowUs = 10_000L, mode = DesktopPresenter.Mode.ACCUMULATION,
            byLayer = false, applied = true, width = 1200, height = 800, out = out
        )
        EventQueue.invokeAndWait { session.close() }
        val image = ImageIO.read(out)
        assertEquals(1200, image.width)
        assertEquals(800, image.height)
        // The event view fills most of the window: somewhere in its middle the frame's own colours must show.
        var eventColours = 0
        for (y in 200 until 600 step 4) for (x in 200 until 800 step 4) {
            val rgb = image.getRGB(x, y)
            if (rgb == DesktopPresenter.ACCUM_ON || rgb == DesktopPresenter.ACCUM_OFF) eventColours++
        }
        assertTrue("no event pixels in the rendered window", eventColours > 50)
    }
}
