package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PresentationHoldTest {

    @Test
    fun `hold freezes presentation at the newest input and releases without a jump`() {
        val clock = PeriodicPresentationClock()
        val hz = 60f
        var wall = 1_000_000_000L
        clock.advance(100_000, wall, hz, 1f)
        wall += 16_667_000L
        clock.advance(120_000, wall, hz, 1f)
        wall += 16_667_000L
        val moving = clock.advance(140_000, wall, hz, 1f)
        assertTrue("clock should run while playing", moving > 100_000)

        // Paused: the display time snaps to the newest input and stays there however much
        // wall time passes, so the accumulation window keeps the last frame on screen.
        wall += 16_667_000L
        assertEquals(140_000, clock.advance(140_000, wall, hz, 1f, holdAtInput = true))
        wall += 500_000_000L
        assertEquals(140_000, clock.advance(140_000, wall, hz, 1f, holdAtInput = true))

        // Released with the next slice: advances by about one period, not by the pause.
        wall += 16_667_000L
        val resumed = clock.advance(150_000, wall, hz, 1f)
        assertTrue("resumed=$resumed", resumed > 140_000 && resumed <= 150_000 + 33_334)
    }
}
