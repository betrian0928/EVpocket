package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

/** Counterexamples to discarding out-of-ROI events before the window builder.
 * These are offline contract tests, not a simulation of sensor register behavior. */
class DagrLivePrefilterContractTest {
    private val roi = DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(640, 480),
        SensorGeometry(1280, 720), AlgorithmBox(0f, 0f, 640f, 480f),
        AlgorithmBox(100f, 100f, 200f, 200f)), 0)
    private fun packed(x: Int) = (x shl 11) or (150 shl 1) or 1
    private fun build(xs: IntArray, timestamps: IntArray, prefilter: Boolean): Pair<List<DagrLiveWindow>, DagrLiveWindowBuilderStats> {
        val indices = xs.indices.filter { !prefilter || roi.containsEvent(xs[it], 150) }
        val positions = indices.map { packed(xs[it]) }.toIntArray()
        val times = indices.map { timestamps[it] }.toIntArray()
        val out = mutableListOf<DagrLiveWindow>()
        val builder = DagrLiveWindowBuilder().also { it.reset(1) }
        builder.offer(positions, times, times.size, roi, 1, out::add)
        return out to builder.stats()
    }

    @Test fun outsideEventAnchorsWindowEvenThoughItContributesNoNode() {
        val xs = intArrayOf(0, 150, 150, 150)
        val ts = intArrayOf(0, 10_000, 50_000, 61_000)
        val (reference, _) = build(xs, ts, false)
        val (filtered, _) = build(xs, ts, true)
        assertEquals(1, reference.size); assertEquals(1, filtered.size)
        assertEquals(0L, reference.single().startUs)
        assertEquals(10_000L, filtered.single().startUs)
        assertEquals(1, reference.single().polarity.size)
        assertEquals(2, filtered.single().polarity.size)
        assertEquals(.01f.toRawBits(), reference.single().positions[2].toRawBits())
        assertEquals(0f.toRawBits(), filtered.single().positions[2].toRawBits())
    }

    @Test fun invalidOutsideTimestampMustStillInvalidatePartialWindow() {
        val xs = intArrayOf(150, 150, 0, 150, 150)
        val ts = intArrayOf(0, 10_000, 5_000, 20_000, 70_000)
        val (reference, originalStats) = build(xs, ts, false)
        val (filtered, filteredStats) = build(xs, ts, true)
        assertEquals(1L, originalStats.invalidTimestamps)
        assertEquals(0L, filteredStats.invalidTimestamps)
        assertEquals(20_000L, reference.single().startUs)
        assertEquals(0L, filtered.single().startUs)
        assertEquals(1, reference.single().polarity.size)
        assertEquals(3, filtered.single().polarity.size)
    }
}
