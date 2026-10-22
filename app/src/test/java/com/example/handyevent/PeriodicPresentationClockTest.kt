package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class PeriodicPresentationClockTest {
    @Test fun `thermal sampled frame follows newest burst without waiting another period`() {
        val clock = PeriodicPresentationClock()
        clock.advance(1_000_000, 1_000_000_000L, 5f, 1f, 71_000)
        assertEquals(1_490_000, clock.advance(1_490_000, 1_200_000_000L, 5f, 1f, 71_000))
        assertEquals(1_530_000, clock.advance(1_530_000, 1_210_000_000L, 5f, 1f, 71_000))
    }

    @Test fun `thermal quiet source expires within short window and reanchors on reset`() {
        val clock = PeriodicPresentationClock()
        clock.advance(1_000_000, 1_000_000_000L, 5f, 1f, 71_000)
        assertEquals(1_071_000, clock.advance(1_000_000, 1_400_000_000L, 5f, 1f, 71_000))
        assertEquals(1_071_000, clock.advance(1_000_000, 4_000_000_000L, 5f, 1f, 71_000))
        assertEquals(200, clock.advance(200, 4_200_000_000L, 5f, 1f, 71_000))
    }

    @Test fun `thermal live sampling returns to normal periodic playback`() {
        val clock = PeriodicPresentationClock()
        clock.advance(1_000_000, 1_000_000_000L, 5f, 1f, 71_000)
        clock.advance(1_200_000, 1_200_000_000L, 5f, 1f, 71_000)
        val next = clock.advance(1_200_000, 1_217_000_000L, 60f, 2f)
        assertTrue(next in 1_233_332..1_233_334)
    }

    @Test
    fun `clock advances while latest event timestamp is unchanged`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        assertEquals(100_000, clock.advance(100_000, originNs, 60f, 1f))
        val next = clock.advance(100_000, originNs + 17_000_000L, 60f, 1f)
        assertTrue(next in 116_665..116_667)
    }

    @Test
    fun `clock never outruns newest queued event by more than accumulation window`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(100_000, originNs, 60f, 1f)
        clock.advance(100_000, originNs + 17_000_000L, 60f, 1f)
        val held = clock.advance(100_000, originNs + 117_000_000L, 60f, 1f)
        assertTrue(held in 133_332..133_334)
    }

    @Test
    fun `clock reanchors one frame behind a resumed producer`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(100_000, originNs, 60f, 1f)
        clock.advance(100_000, originNs + 100_000_000L, 60f, 1f)
        val resumed = clock.advance(300_000, originNs + 117_000_000L, 60f, 1f)
        assertTrue(resumed in 299_998..300_000)
    }

    @Test
    fun `missed display refresh skips timestamps instead of replaying backlog`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(500_000, originNs, 120f, 1f)
        val next = clock.advance(500_000, originNs + 17_000_000L, 120f, 1f)
        assertTrue(next in 516_665..516_667)
    }

    @Test
    fun `playback rate scales sensor time`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(200_000, originNs, 60f, 2f)
        val next = clock.advance(200_000, originNs + 17_000_000L, 60f, 2f)
        assertTrue(next in 233_332..233_334)
    }

    @Test
    fun `timestamp reset reanchors immediately`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(900_000, originNs, 60f, 1f)
        clock.advance(920_000, originNs + 17_000_000L, 60f, 1f)
        assertEquals(100, clock.advance(100, originNs + 34_000_000L, 60f, 1f))
    }

    @Test
    fun `five hz preview advances one full period on every frame`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(1_000_000, originNs, 5f, 1f)
        for (frame in 1..8) {
            val input = 1_000_000 + frame * 200_000
            assertEquals(input, clock.advance(input, originNs + frame * 200_000_000L, 5f, 1f))
        }
        assertEquals(200_000.0, clock.observedFramePeriodUs, 0.1)
    }

    @Test
    fun `fifteen hz preview does not accumulate the old fifty millisecond clamp`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(1_000_000, originNs, 15f, 1f)
        for (frame in 1..12) {
            val input = 1_000_000 + frame * 66_667
            val shown = clock.advance(input, originNs + frame * 66_666_667L, 15f, 1f)
            assertTrue("frame=$frame input=$input shown=$shown", kotlin.math.abs(input - shown) <= 16)
        }
        assertEquals(66_666.667, clock.observedFramePeriodUs, 0.1)
    }

    @Test
    fun `thermal cadence changes resize accumulation period immediately`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(1_000_000, originNs, 60f, 1f)
        val normal = clock.advance(1_017_000, originNs + 17_000_000L, 60f, 1f)
        val warm = clock.advance(1_217_000, originNs + 217_000_000L, 5f, 1f)
        assertEquals(normal + 200_000, warm)
        assertEquals(200_000.0, clock.observedFramePeriodUs, 0.1)
        val recovered = clock.advance(1_234_000, originNs + 234_000_000L, 60f, 1f)
        assertTrue(recovered - warm in 16_665..16_667)
        assertEquals(1_000_000.0 / 60.0, clock.observedFramePeriodUs, 0.1)
    }

    @Test
    fun `five hz missed frame skips periods without replaying queued timestamps`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(1_000_000, originNs, 5f, 1f)
        assertEquals(1_400_000, clock.advance(1_400_000, originNs + 400_000_000L, 5f, 1f))
    }

    @Test
    fun `five hz quiet input remains bounded by two target periods`() {
        val clock = PeriodicPresentationClock()
        val originNs = 1_000_000_000L
        clock.advance(1_000_000, originNs, 5f, 1f)
        val shown = clock.advance(1_000_000, originNs + 2_000_000_000L, 5f, 1f)
        assertEquals(1_400_000, shown)
        assertEquals(200_000.0, clock.observedFramePeriodUs, 0.1)
    }
}
