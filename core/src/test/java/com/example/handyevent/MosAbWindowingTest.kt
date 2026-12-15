package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MosAbWindowingTest {

    private fun packed(x: Int, y: Int, p: Int) = (x shl 11) or (y shl 1) or p

    private val identity = LayerSet(baseEventTsUs = 1_000_000L)

    @Test
    fun `windows are anchored at the job start and split exactly at 40 ms boundaries`() {
        val out = ArrayList<MosAbWindow>()
        val acc = AbWindowAccumulator(sink = { out.add(it) })
        acc.reset(anchorUs = 1_000_000L)
        val xyp = IntArray(5) { packed(100 + it, 50, it and 1) }
        val ts = intArrayOf(1_000_000, 1_010_000, 1_039_999, 1_040_000, 1_050_000)
        acc.offer(xyp, ts, 0, 5, identity)
        assertEquals(1, out.size)                      // window 0 closed by the 40 ms event
        acc.flush(complete = false)
        assertEquals(2, out.size)

        val w0 = out[0]
        assertEquals(0, w0.index)
        assertEquals(1_000_000L, w0.startUs)
        assertEquals(1_040_000L, w0.endUs)
        assertTrue(w0.complete)
        assertEquals(3, w0.aCount)
        assertEquals(3, w0.bCount)
        assertEquals(1_039_999L, w0.lastEventUs)
        assertEquals(1, w0.stride)

        val w1 = out[1]
        assertEquals(1, w1.index)
        assertEquals(1_040_000L, w1.startUs)
        assertFalse(w1.complete)
        assertEquals(2, w1.aCount)
        assertEquals(1_040_000L, w1.at[0])
        assertEquals(103, w1.ax[0])
        assertEquals(50, w1.ay[0])
        assertEquals(1, w1.ap[0])                      // event 3 has polarity bit 1 → +1
    }

    @Test
    fun `polarity maps to plus and minus one`() {
        val out = ArrayList<MosAbWindow>()
        val acc = AbWindowAccumulator(sink = { out.add(it) })
        acc.reset(0L)
        acc.offer(intArrayOf(packed(1, 1, 1), packed(2, 2, 0)), intArrayOf(10, 20), 0, 2, identity)
        acc.flush(complete = true)
        assertEquals(1, out[0].ap[0])
        assertEquals(-1, out[0].ap[1])
    }

    @Test
    fun `B is the layered subset of the same thinned events`() {
        val out = ArrayList<MosAbWindow>()
        val acc = AbWindowAccumulator(maxEventsPerWindow = 10, sink = { out.add(it) })
        acc.reset(anchorUs = 1_000_000L)
        // 100 events across x = 0..99 inside one window; hide x < 50 for the whole window.
        val xyp = IntArray(100) { packed(it, 10, 1) }
        val ts = IntArray(100) { 1_000_000 + it * 100 }
        val layers = LayerSet(baseEventTsUs = 1_000_000L)
            .withLayer(EventLayer(1, "left", 1, visible = false))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 50, 720, 0, 1_000_000))
        acc.offer(xyp, ts, 0, 100, layers)
        acc.flush(complete = false)

        val w = out.single()
        assertEquals(100, w.rawCount)
        assertEquals(10, w.stride)
        assertEquals(10, w.aCount)                     // every 10th event: x = 0, 10, …, 90
        assertEquals(5, w.bCount)                      // x = 50, 60, 70, 80, 90 survive
        val aXs = w.ax.toList()
        assertEquals(listOf(0, 10, 20, 30, 40, 50, 60, 70, 80, 90), aXs)
        assertEquals(listOf(50, 60, 70, 80, 90), w.bx.toList())
        for (j in 0 until w.bCount) assertTrue("B event must come from A'", aXs.contains(w.bx[j]))
        assertEquals(5, w.removedCount)
    }

    @Test
    fun `an out-of-order event stays in the current window and the anchor falls back to the first event`() {
        val out = ArrayList<MosAbWindow>()
        val acc = AbWindowAccumulator(sink = { out.add(it) })
        acc.reset(Long.MIN_VALUE)
        assertFalse(acc.hasAnchor)
        acc.offer(intArrayOf(packed(1, 1, 1)), intArrayOf(500_000), 0, 1, identity)
        assertTrue(acc.hasAnchor)
        // 42 ms later opens window 1; then a straggler from window 0's time range arrives.
        acc.offer(
            intArrayOf(packed(2, 2, 1), packed(3, 3, 0)),
            intArrayOf(542_000, 539_000), 0, 2, identity
        )
        acc.flush(complete = false)
        assertEquals(2, out.size)
        assertEquals(500_000L, out[0].startUs)
        assertEquals(1, out[0].aCount)
        assertEquals(2, out[1].aCount)                 // straggler counted with window 1
        assertEquals(1, out[1].index)
    }

    @Test
    fun `offers that skip whole windows do not emit empty ones and a reset drops the partial window`() {
        val out = ArrayList<MosAbWindow>()
        val acc = AbWindowAccumulator(sink = { out.add(it) })
        acc.reset(0L)
        acc.offer(intArrayOf(packed(1, 1, 1)), intArrayOf(1_000), 0, 1, identity)
        acc.offer(intArrayOf(packed(1, 1, 1)), intArrayOf(200_000), 0, 1, identity)   // window 5
        assertEquals(1, out.size)
        assertEquals(0, out[0].index)
        acc.reset(0L)                                  // seek: the open window 5 is discarded
        acc.flush(complete = false)
        assertEquals(1, out.size)
        assertEquals(1L, acc.windowsEmitted)
    }

    @Test
    fun `greedy iou matching reports removed and added boxes`() {
        fun det(x1: Float, y1: Float, x2: Float, y2: Float, score: Float = 0.9f) =
            AlgorithmDetection(0, "person", score, AlgorithmBox(x1, y1, x2, y2))
        val a = listOf(det(0f, 0f, 100f, 100f, 0.8f), det(500f, 500f, 600f, 600f), det(900f, 100f, 1000f, 200f))
        val b = listOf(det(10f, 0f, 110f, 100f, 0.6f), det(505f, 500f, 605f, 600f), det(300f, 300f, 400f, 400f))
        val diff = DetectionDiffer.diff(a, b)
        assertEquals(2, diff.matched.size)
        assertEquals(1, diff.onlyA.size)
        assertEquals(900f, diff.onlyA[0].box.x1, 0f)
        assertEquals(1, diff.onlyB.size)
        assertEquals(300f, diff.onlyB[0].box.x1, 0f)
        assertEquals(3, diff.aCount)
        assertEquals(3, diff.bCount)
        assertFalse(diff.unchanged)
        val first = diff.matched.first { it.a.box.x1 == 0f }
        assertEquals(-0.2f, first.scoreDelta, 1e-6f)
        assertEquals(90f / 110f, first.iou, 1e-4f)
        assertTrue(diff.summary().contains("消失 1"))
        assertTrue(diff.summary().contains("新增 1"))
    }

    @Test
    fun `identical detections match fully and an empty pair is unchanged`() {
        val d = AlgorithmDetection(0, "person", 0.5f, AlgorithmBox(1f, 2f, 3f, 4f))
        val same = DetectionDiffer.diff(listOf(d), listOf(d))
        assertEquals(1, same.matched.size)
        assertEquals(1f, same.meanIou, 1e-6f)
        assertTrue(same.unchanged)
        assertTrue(DetectionDiffer.diff(emptyList(), emptyList()).unchanged)
        assertEquals(0f, DetectionDiffer.iou(AlgorithmBox(0f, 0f, 0f, 0f), AlgorithmBox(0f, 0f, 1f, 1f)), 0f)
    }
}
