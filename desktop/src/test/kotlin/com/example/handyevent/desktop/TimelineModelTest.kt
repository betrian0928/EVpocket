package com.example.handyevent.desktop

import com.example.handyevent.EventLayer
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** The timeline's viewport and ruler: zoom about the cursor, clamping, paging after the playhead, tick steps and labels. */
class TimelineModelTest {

    private val duration = 8_500_000L
    private val width = 1_000f

    @Test
    fun `zooming keeps the time under the cursor and stays inside the recording`() {
        val whole = TimelineViewport.whole(duration)
        assertTrue(whole.isWhole)
        val x = 730f
        val before = whole.timeAt(x, width)
        val zoomed = whole.zoomedAt(x, width, 4.0)
        assertEquals(duration / 4.0, zoomed.spanUs, 1e-6)
        assertEquals(before, zoomed.timeAt(x, width), 1e-6)
        assertFalse(zoomed.isWhole)
        // Zooming out past the whole recording gives the whole recording.
        assertEquals(whole, zoomed.zoomedAt(100f, width, 0.01))
        // Zooming in stops at the minimum span; near the end the view is pushed back inside.
        var v = whole
        repeat(200) { v = v.zoomedAt(width, width, 2.0) }
        assertEquals(TimelineViewport.MIN_SPAN_US, v.spanUs, 1e-9)
        assertEquals(duration.toDouble(), v.endUs, 1e-6)
        // A recording shorter than the minimum span is shown whole at any zoom.
        val short = TimelineViewport.whole(3_000L).zoomedAt(500f, width, 10.0)
        assertTrue(short.isWhole)
        assertEquals(0.0, short.startUs, 0.0)
    }

    @Test
    fun `panning and paging after the playhead`() {
        val v = TimelineViewport.whole(duration).zoomedAt(0f, width, 10.0)
        assertEquals(0.0, v.startUs, 1e-9)
        val panned = v.pannedBy(500f, width)
        assertEquals(v.spanUs / 2, panned.startUs, 1e-6)
        assertEquals(0.0, panned.pannedBy(-10_000f, width).startUs, 1e-9)
        assertEquals(duration - v.spanUs, panned.pannedBy(1e9f, width).startUs, 1e-6)
        // Inside: unchanged (the same instance, so Compose state does not change).
        assertSame(v, v.following(v.startUs + v.spanUs / 2))
        // Past the right edge: the next page, the playhead 5 % in.
        val paged = v.following(v.endUs + 1.0)
        assertEquals(v.endUs + 1.0 - 0.05 * v.spanUs, paged.startUs, 1e-6)
        // A whole view never moves.
        val whole = TimelineViewport.whole(duration)
        assertSame(whole, whole.following(duration + 5.0))
        // Showing a range keeps a margin around it.
        val shown = whole.showing(2_000_000.0, 2_500_000.0)
        assertEquals(600_000.0, shown.spanUs, 1e-6)
        assertEquals(1_950_000.0, shown.startUs, 1e-6)
        assertEquals(1_000_000.0, whole.zoomedAt(0f, width, 8.5).centredOn(4_000_000.0).spanUs, 1e-6)
    }

    @Test
    fun `tick steps are 1, 2 or 5 times a power of ten, labelled at least 84 px apart`() {
        assertEquals(1_000_000.0, TimelineRuler.majorStepUs(8_500.0), 1e-9)       // 8.5 s over 1,000 px
        assertEquals(2_000_000.0, TimelineRuler.majorStepUs(12_000.0), 1e-9)
        assertEquals(50.0, TimelineRuler.majorStepUs(0.5), 1e-9)
        assertEquals(5.0, TimelineRuler.majorStepUs(0.05), 1e-9)
        assertEquals(1.0, TimelineRuler.majorStepUs(0.001), 1e-9)                 // never below 1 µs
        assertEquals(30e6, TimelineRuler.majorStepUs(300_000.0), 1e-3)            // 5 min over 1,000 px: 30 s, not 50 s
        assertEquals(10e6, TimelineRuler.minorStepUs(30e6), 1e-3)
        assertEquals(5e6, TimelineRuler.minorStepUs(15e6), 1e-3)
        assertEquals(200_000.0, TimelineRuler.minorStepUs(1_000_000.0), 1e-9)
        assertEquals(500_000.0, TimelineRuler.minorStepUs(2_000_000.0), 1e-9)
        assertEquals(1_000.0, TimelineRuler.minorStepUs(5_000.0), 1e-9)
        assertEquals(0, TimelineRuler.decimalsFor(1_000_000.0))
        assertEquals(1, TimelineRuler.decimalsFor(500_000.0))
        assertEquals(2, TimelineRuler.decimalsFor(20_000.0))
        assertEquals(3, TimelineRuler.decimalsFor(1_000.0))
        assertEquals(4, TimelineRuler.decimalsFor(200.0))
        assertEquals("8.25 s", TimelineRuler.label(8_250_000.0, 2))
        assertEquals("1:00.000", TimelineRuler.minuteLabel(59_999_600.0, 3))
        assertEquals("1:05", TimelineRuler.minuteLabel(65_000_000.0, 0))
        assertEquals("12:03.25", TimelineRuler.minuteLabel(723_250_000.0, 2))
        // A recording of a minute or more is labelled in minutes.
        val long = TimelineRuler.ticks(TimelineViewport.whole(300_000_000L), 1_000f).filter { it.major }.map { it.label }
        assertEquals("0:00", long.first())
        assertTrue(long.toString(), long.contains("1:00") && long.contains("4:00"))
    }

    @Test
    fun `the ticks cover the view in order, majors labelled`() {
        val whole = TimelineViewport.whole(duration)
        val ticks = TimelineRuler.ticks(whole, width)
        val majors = ticks.filter { it.major }
        assertEquals((0..8).map { "$it s" }, majors.map { it.label })
        assertEquals(0.0, ticks.first().tUs, 0.0)
        assertTrue(ticks.zipWithNext().all { (a, b) -> b.tUs > a.tUs })
        assertEquals(8.5 / 0.2, ticks.size - 1.0, 1.0)
        // Zoomed into a 10 ms stretch: labels to the millisecond or finer, all inside the view.
        val v = TimelineViewport.of(duration, 4_000_000.0, 10_000.0)
        val fine = TimelineRuler.ticks(v, width)
        assertTrue(fine.all { it.tUs >= v.startUs - 1e-6 && it.tUs <= v.endUs + 1e-6 })
        val labels = fine.filter { it.major }.map { it.label!! }
        assertTrue(labels.toString(), labels.size in 8..12 && labels.all { it.matches(Regex("""4\.0\d{2,3} s""")) })
    }
    @Test
    fun `a drag snaps to the nearest target within reach, a move with the nearer edge`() {
        val targets = doubleArrayOf(0.0, 1_000.0, 5_000.0, 5_300.0)
        assertEquals(5_000.0, TimelineSnap.nearest(5_120.0, targets, 200.0)!!, 0.0)
        assertEquals(5_300.0, TimelineSnap.nearest(5_200.0, targets, 200.0)!!, 0.0)
        assertEquals(null, TimelineSnap.nearest(3_000.0, targets, 200.0))
        // A span [1 500, 2 500) moved by 2 620: its start lands at 4 120 (nothing near), its end at 5 120 (5 000 nearest).
        val (d, at) = TimelineSnap.move(1_500.0, 2_500.0, 2_620.0, targets, 200.0)
        assertEquals(5_000.0, at!!, 0.0)
        assertEquals(2_500.0, d, 0.0)
        assertEquals(10.0 to null, TimelineSnap.move(1_500.0, 2_500.0, 10.0, doubleArrayOf(9_000.0), 200.0))
    }

    private fun lanes(): List<Lane> {
        val set = LayerSet(0L, listOf(EventLayer(1, "a", 0), EventLayer(2, "b", 0)), listOf(
            LayerRule.BoxTime(1, 1, 0, 0, 5, 5, 100_000L, 200_000L),
            LayerRule.BoxTime(2, 1, 0, 0, 5, 5, 150_000L, 300_000L),
            LayerRule.Noise(3, 2)
        ))
        return LaneModel.of(set, 1_000_000L)
    }

    @Test
    fun `the snap targets are the recording's ends, the extras and every other rule's edges`() {
        val t = TimelineSnap.targets(lanes(), 1_000_000L, doubleArrayOf(42_000.0, -1.0), exceptRuleId = 2).sorted()
        // The noise rule runs over the whole recording: its edges are the recording's.
        assertEquals(listOf(0.0, 0.0, 42_000.0, 100_000.0, 200_000.0, 1_000_000.0, 1_000_000.0), t)
    }

    @Test
    fun `clicks go through rules lying on each other, top first`() {
        val lane = lanes()[1]
        assertEquals(2, lane.blockToPick(170_000.0, 10.0, 0)!!.rule.id)
        assertEquals(1, lane.blockToPick(170_000.0, 10.0, 2)!!.rule.id)
        assertEquals(2, lane.blockToPick(170_000.0, 10.0, 1)!!.rule.id)
        // Where only one lies, it stays picked.
        assertEquals(1, lane.blockToPick(120_000.0, 10.0, 1)!!.rule.id)
        assertEquals(null, lane.blockToPick(500_000.0, 10.0, 1))
    }

    @Test
    fun `a rule's span reads in seconds, with the recording's ends by name`() {
        assertEquals("0.100 s – 0.200 s", ruleSpanText(LayerRule.BoxTime(1, 1, 0, 0, 5, 5, 100_000L, 200_000L), 1_000_000L))
        assertEquals("开头 – 结尾", ruleSpanText(LayerRule.Noise(3, 2), 1_000_000L))
        assertEquals("0.500 s – 结尾", ruleSpanText(LayerRule.BoxTime(1, 1, 0, 0, 5, 5, 500_000L, 1_000_001L), 1_000_000L))
        val keys = listOf(LayerRule.Key(1_000_000L, 0, 0, 5, 5), LayerRule.Key(2_000_000L, 0, 0, 5, 5))
        assertTrue(retimeLimit(LayerRule.Track(4, 1, keys, 10L)).contains("2 帧"))
        assertTrue(retimeLimit(LayerRule.MotionField.of(5, 1, 40_000L, 0L, List(3) { longArrayOf(0L, 0L) })).contains("40 ms"))
    }
}
