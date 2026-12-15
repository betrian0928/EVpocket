package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** The phone timeline's end grips (2026-11-28): which end a press takes, and where a dragged end snaps. */
class TimelineGripsTest {

    private val duration = 1_000_000L
    /** 1 px per ms over a 1 s recording. */
    private val xOf: (Long) -> Float = { it / 1_000f }

    private fun span(ruleId: Int, t0: Long, t1: Long, selected: Boolean = true) =
        EditTimelineView.Span(layerId = 1, t0Us = t0, t1Us = t1, color = 0, hidden = false, selected = selected, ruleId = ruleId)

    @Test
    fun `a press near an end of a selected span takes that end`() {
        val spans = listOf(span(7, 200_000L, 600_000L))
        val rows = intArrayOf(0)
        assertEquals(TimelineGrips.Grip(7, true, 200_000L), TimelineGrips.at(spans, rows, 0, 195f, 12f, 6f, duration, xOf))
        assertEquals(TimelineGrips.Grip(7, false, 600_000L), TimelineGrips.at(spans, rows, 0, 610f, 12f, 6f, duration, xOf))
        assertNull("the middle of a long span is no grip", TimelineGrips.at(spans, rows, 0, 400f, 12f, 6f, duration, xOf))
        assertNull("beyond the reach", TimelineGrips.at(spans, rows, 0, 170f, 12f, 6f, duration, xOf))
    }

    @Test
    fun `only selected spans with a rule have grips`() {
        val rows = intArrayOf(0)
        assertNull(TimelineGrips.at(listOf(span(7, 200_000L, 600_000L, selected = false)), rows, 0, 200f, 12f, 6f, duration, xOf))
        assertNull(TimelineGrips.at(listOf(span(0, 200_000L, 600_000L)), rows, 0, 200f, 12f, 6f, duration, xOf))
    }

    @Test
    fun `a narrow span keeps its two ends apart and an end past the recording is drawn at its edge`() {
        // 9 px wide: each end reaches 3 px inwards, so a press 2 px in takes the start and 7 px in the end.
        val narrow = listOf(span(3, 500_000L, 509_000L))
        val rows = intArrayOf(0)
        assertEquals(true, TimelineGrips.at(narrow, rows, 0, 502f, 12f, 6f, duration, xOf)?.start)
        assertEquals(false, TimelineGrips.at(narrow, rows, 0, 507f, 12f, 6f, duration, xOf)?.start)
        assertNull("the middle third belongs to neither", TimelineGrips.at(narrow, rows, 0, 504.5f, 12f, 6f, duration, xOf))
        // A rule from before the recording to after it: its grips sit at 0 and at the end.
        val whole = listOf(span(4, -5_000L, Long.MAX_VALUE))
        assertEquals(TimelineGrips.Grip(4, true, 0L), TimelineGrips.at(whole, rows, 0, 3f, 12f, 6f, duration, xOf))
        assertEquals(TimelineGrips.Grip(4, false, duration), TimelineGrips.at(whole, rows, 0, 995f, 12f, 6f, duration, xOf))
    }

    @Test
    fun `ends at the same place go by the row pressed`() {
        // Overlapping spans are drawn in different rows.
        val spans = listOf(span(1, 100_000L, 300_000L), span(2, 290_000L, 500_000L))
        val rows = intArrayOf(0, 1)
        assertEquals(TimelineGrips.Grip(1, false, 300_000L), TimelineGrips.at(spans, rows, 0, 296f, 12f, 6f, duration, xOf))
        assertEquals(TimelineGrips.Grip(2, true, 290_000L), TimelineGrips.at(spans, rows, 1, 296f, 12f, 6f, duration, xOf))
    }

    @Test
    fun `where one span ends and the next begins in the same row, the side of the press picks the grip`() {
        // Touching spans share a row (a span takes a row whose last span ended at or before its start).
        val spans = listOf(span(1, 100_000L, 300_000L), span(2, 300_000L, 500_000L))
        val rows = intArrayOf(0, 0)
        assertEquals("left of the edge: the first span's end", TimelineGrips.Grip(1, false, 300_000L),
            TimelineGrips.at(spans, rows, 0, 298f, 12f, 6f, duration, xOf))
        assertEquals("right of the edge: the second span's start", TimelineGrips.Grip(2, true, 300_000L),
            TimelineGrips.at(spans, rows, 0, 302f, 12f, 6f, duration, xOf))
    }

    @Test
    fun `a dragged end snaps to the recording's ends, the playhead and other rules' ends, not its own`() {
        val spans = listOf(span(1, 100_000L, 300_000L), span(2, 250_000L, 700_000L))
        val targets = TimelineGrips.targets(spans, ruleId = 1, durationUs = duration, extra = longArrayOf(420_000L, -1L))
        assertArrayEquals(longArrayOf(0L, duration, 420_000L, 250_000L, 700_000L), targets)
        assertEquals(250_000L, TimelineGrips.nearest(256_000L, targets, 8_000L))
        assertNull(TimelineGrips.nearest(270_000L, targets, 8_000L))
        assertEquals("a tie goes to the earlier target", 0L, TimelineGrips.nearest(5_000L, longArrayOf(10_000L, 0L), 8_000L))
    }
}
