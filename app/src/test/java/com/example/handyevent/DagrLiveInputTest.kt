package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class DagrLiveInputTest {
    private fun roi(rotation: Int = 0) = DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(640, 480),
        SensorGeometry(1280, 720), AlgorithmBox(0f, 0f, 640f, 480f),
        AlgorithmBox(0f, 0f, 1280f, 720f)), rotation)
    private fun packed(x: Int, y: Int, positive: Boolean) = (x shl 11) or (y shl 1) or if (positive) 1 else 0

    @Test fun exactWindowBoundaryBelongsToNextWindowAndInsertionOrderIsKept() {
        val builder = DagrLiveWindowBuilder(); builder.reset(1)
        val out = mutableListOf<DagrLiveWindow>()
        val x = intArrayOf(packed(640, 360, true), packed(320, 180, false), packed(0, 0, true), packed(100, 100, true))
        builder.offer(x, intArrayOf(100, 50_099, 50_100, 100_100), 4, roi(), 999, out::add)
        assertEquals(2, out.size)
        assertEquals(100L, out[0].startUs); assertEquals(50_100L, out[0].endUs)
        assertArrayEquals(floatArrayOf(1f, -1f), out[0].polarity, 0f)
        assertArrayEquals(floatArrayOf(.5f, 107 / 215f, 0f, .25f, 53 / 215f, .049999f), out[0].positions, 0f)
        assertEquals(1, out[1].polarity.size)
        assertEquals(0f, out[1].positions[2], 0f)
    }
    @Test fun overflowingWindowIsRejectedWholeAndNextWindowCanRecover() {
        val builder = DagrLiveWindowBuilder(2); builder.reset(1)
        val out = mutableListOf<DagrLiveWindow>()
        builder.offer(IntArray(5) { packed(20, 20, true) }, intArrayOf(0, 1, 2, 50_000, 100_000), 5, roi(), 1, out::add)
        assertEquals(1L, builder.rejectedWindows)
        assertEquals(1, out.size); assertEquals(50_000L, out.single().startUs)
        assertEquals(1, out.single().polarity.size)
    }
    @Test fun timestampWrapIsContinuousAndGapDoesNotPublishPartialOldWindow() {
        val builder = DagrLiveWindowBuilder(); builder.reset(1)
        val out = mutableListOf<DagrLiveWindow>()
        builder.offer(intArrayOf(1, 1), intArrayOf(-10, 49_990), 2, roi(), 1, out::add)
        assertEquals(4_294_967_286L, out.single().startUs)
        builder.discardPartial()
        builder.offer(intArrayOf(1, 1), intArrayOf(70_000, 120_000), 2, roi(), 1, out::add)
        assertEquals(1, out.last().polarity.size)
        assertEquals(4_295_037_296L, out.last().startUs)
    }
    @Test fun staleGenerationAndMalformedBatchFailWithoutTruncation() {
        val builder = DagrLiveWindowBuilder(); builder.reset(3)
        assertThrows(IllegalArgumentException::class.java) { builder.offer(intArrayOf(1), intArrayOf(1), 1, roi(), 0) {} }
        builder.reset(1)
        assertThrows(IllegalArgumentException::class.java) { builder.offer(intArrayOf(1), intArrayOf(1), 2, roi(), 0) {} }
    }
    @Test fun segmentedCountersAttributeEveryOfferedEvent() {
        val builder = DagrLiveWindowBuilder(2); builder.reset(1)
        val out = mutableListOf<DagrLiveWindow>()
        // in ROI, in ROI, outside ROI, overflow (3rd node), invalid (backward) timestamp, next window
        val x = intArrayOf(packed(10, 10, true), packed(20, 20, false), packed(1280, 0, true),
            packed(30, 30, true), packed(40, 40, true), packed(50, 50, true))
        builder.offer(x, intArrayOf(0, 1, 2, 3, -5_000_000, 60_000), 6, roi(), 7, out::add)
        val stats = builder.stats()
        assertEquals(6L, stats.eventsOffered)
        assertEquals(3L, stats.eventsInRoi); assertEquals(1L, stats.eventsOutsideRoi)
        assertEquals(1L, stats.eventsOverflowed); assertEquals(1L, stats.invalidTimestamps)
        // The invalid timestamp discarded the overflowing partial window, so nothing was emitted or
        // rejected; the following event opened a new window at 60_000 with one node.
        assertEquals(0L, stats.windowsEmitted); assertEquals(0L, stats.windowsRejected); assertTrue(out.isEmpty())
        builder.offer(intArrayOf(packed(60, 60, true)), intArrayOf(120_000), 1, roi(), 8, out::add)
        val after = builder.stats()
        assertEquals(1L, after.windowsEmitted); assertEquals(1, after.lastWindowNodes); assertEquals(1, after.maxWindowNodes)
        assertEquals(4L, after.eventsInRoi)
        assertTrue(after.offerNs >= after.copyNs + after.emitNs && after.copyNs >= 0 && after.emitNs >= 0)
        assertEquals(60_000L, out.single().startUs)
    }
    @Test fun offsetRangeOfASharedArrayProducesTheSameWindowsAsACopiedBatch() {
        val x = IntArray(9) { packed(10 + it, 20, it % 2 == 0) }
        val t = IntArray(9) { it * 20_000 }
        val whole = mutableListOf<DagrLiveWindow>(); val ranged = mutableListOf<DagrLiveWindow>()
        DagrLiveWindowBuilder().also { it.reset(1) }.offer(x, t, 9, roi(90), 5, whole::add)
        val shared = IntArray(20).also { System.arraycopy(x, 0, it, 7, 9) }
        val sharedT = IntArray(20).also { System.arraycopy(t, 0, it, 7, 9) }
        val builder = DagrLiveWindowBuilder().also { it.reset(1) }
        builder.offer(shared, sharedT, 7, 4, roi(90), 5, ranged::add)
        builder.offer(shared, sharedT, 11, 5, roi(90), 5, ranged::add)
        assertEquals(whole.map { it.startUs }, ranged.map { it.startUs })
        whole.zip(ranged).forEach { (a, b) ->
            assertArrayEquals(a.positions, b.positions, 0f); assertArrayEquals(a.polarity, b.polarity, 0f)
        }
        assertEquals(9L, builder.stats().eventsOffered)
        assertThrows(IllegalArgumentException::class.java) { builder.offer(shared, sharedT, 16, 5, roi(90), 5) {} }
        assertThrows(IllegalArgumentException::class.java) { builder.offer(shared, sharedT, -1, 1, roi(90), 5) {} }
    }
    @Test fun batchRingKeepsBatchesContiguousAcrossWrapAndNeverDropsByItself() {
        val ring = DagrLiveBatchRing(eventCapacity = 10, batchCapacity = 3)
        fun batch(n: Int, first: Int) = IntArray(n) { first + it }
        assertTrue(ring.offer(batch(4, 100), batch(4, 200), 4, 1, roi(), 0, 0))
        assertTrue(ring.offer(batch(4, 300), batch(4, 400), 4, 1, roi(), 0, 0))
        assertEquals(8, ring.queuedEvents); assertEquals(2, ring.queuedBatches)
        assertFalse("no contiguous room for 4 more", ring.offer(batch(4, 500), batch(4, 600), 4, 1, roi(), 0, 0))
        val a = ring.take()!!
        assertEquals(0, a.offset); assertEquals(4, a.count)
        assertEquals(4, ring.queuedEvents); assertEquals(8, ring.liveEvents)
        // Still no room: the in-flight batch owns [0,4) and the queued one [4,8).
        assertFalse(ring.offer(batch(4, 500), batch(4, 600), 4, 1, roi(), 0, 0))
        ring.release(a)
        // [4,8) live; a 4-batch fits neither at the end ([8,10)) nor strictly below head ([0,4)).
        assertFalse(ring.offer(batch(4, 500), batch(4, 600), 4, 1, roi(), 0, 0))
        assertTrue(ring.offer(batch(2, 500), batch(2, 600), 2, 1, roi(), 0, 0))   // appended at [8,10)
        assertTrue(ring.offer(batch(1, 700), batch(1, 800), 1, 1, roi(), 0, 0))   // wraps to [0,1)
        assertFalse("descriptor limit", ring.offer(batch(1, 900), batch(1, 950), 1, 1, roi(), 0, 0))
        val b = ring.take()!!; assertEquals(4, b.offset); assertEquals(300, ring.xyp[b.offset]); assertEquals(400, ring.ts[b.offset])
        ring.release(b)
        val c = ring.take()!!; assertEquals(8, c.offset); assertEquals(500, ring.xyp[c.offset]); assertEquals(601, ring.ts[c.offset + 1])
        assertEquals(1, ring.queuedBatches)
        assertEquals(1, ring.dropQueued())            // in-flight batch survives a drop
        assertEquals(2, ring.liveEvents); assertEquals(0, ring.queuedEvents)
        assertTrue(ring.offer(batch(7, 1000), batch(7, 2000), 7, 1, roi(), 0, 0))  // wraps below the in-flight [8,10)
        ring.release(c)
        val d = ring.take()!!; assertEquals(0, d.offset); assertEquals(7, d.count); assertEquals(1006, ring.xyp[d.offset + 6])
        ring.release(d)
        assertNull(ring.take()); assertEquals(0, ring.liveEvents)
        assertTrue("empty ring accepts a full-capacity batch", ring.offer(batch(10, 1), batch(10, 1), 10, 1, roi(), 0, 0))
        assertThrows(IllegalArgumentException::class.java) { ring.offer(batch(1, 1), batch(1, 1), 0, 1, roi(), 0, 0) }
    }
    @Test fun rotationsMapAsymmetricLandmarkAndBoxesBackToOwnSensor() {
        val expected = listOf(80 to 53, 240 to 53, 240 to 161, 80 to 161)
        for ((i, rotation) in listOf(0, 90, 180, 270).withIndex()) {
            val region = roi(rotation)
            assertEquals(expected[i], region.eventToModel(320, 180))
            val box = region.modelToEvent(AlgorithmBox(0f, 0f, 320f, 215f))!!
            assertEquals(AlgorithmBox(0f, 0f, 1280f, 720f), box)
            assertNull(region.eventToModel(1280, 0)); assertNull(region.eventToModel(0, 720))
        }
    }
}
