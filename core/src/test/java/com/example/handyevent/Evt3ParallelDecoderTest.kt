package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.random.Random

class Evt3ParallelDecoderTest {
    private val w = SensorDefaults.CAM_W
    private val h = SensorDefaults.CAM_H

    /** A minimal EVT3 writer: TIME_HIGH / TIME_LOW / Y / X tokens, one event per X token. */
    private fun encodeRaw(xyp: IntArray, ts: IntArray): File {
        val out = ByteArrayOutputStream()
        fun word(type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0xFFF)
            out.write(token and 0xFF)
            out.write((token ushr 8) and 0xFF)
        }
        var lastHi = -1
        var lastLo = -1
        var lastY = -1
        for (i in xyp.indices) {
            val t = ts[i]
            val hi = (t ushr 12) and 0xFFF
            val lo = t and 0xFFF
            if (hi != lastHi) { word(0x8, hi); lastHi = hi; lastLo = -1 }
            if (lo != lastLo) { word(0x6, lo); lastLo = lo }
            val y = (xyp[i] ushr 1) and 0x3FF
            if (y != lastY) { word(0x0, y); lastY = y }
            word(0x2, (xyp[i] ushr 11) or ((xyp[i] and 1) shl 11))
        }
        val header = "% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n".toByteArray(Charsets.US_ASCII)
        return File.createTempFile("parallel-decode", ".raw").apply {
            deleteOnExit()
            Evt3TimeIndex.sidecarFor(this).deleteOnExit()
            writeBytes(header + out.toByteArray())
        }
    }

    /** [events] random events over [spanUs], time-sorted, so TIME_HIGH changes every 4,096 us. */
    private fun stream(seed: Int, events: Int, spanUs: Int): Pair<IntArray, IntArray> {
        val rnd = Random(seed)
        val ts = IntArray(events) { rnd.nextInt(spanUs) }.sortedArray()
        val xyp = IntArray(events) { (rnd.nextInt(w) shl 11) or (rnd.nextInt(h) shl 1) or rnd.nextInt(2) }
        return xyp to ts
    }

    private fun sequential(file: File, index: Evt3TimeIndex, fromUs: Long = Long.MIN_VALUE): Pair<IntArray, IntArray> {
        val seek = index.locate(fromUs)
        val decoder = Evt3Decoder().apply { restoreState(seek.state) }
        val bytes = file.readBytes()
        val xs = ArrayList<Int>()
        val tsOut = ArrayList<Int>()
        val xyp = IntArray(bytes.size * 6)
        val ts = IntArray(bytes.size * 6)
        var pos = seek.fileOffset.toInt()
        while (pos < bytes.size) {
            val n = minOf(16_384, bytes.size - pos) and 1.inv()
            if (n == 0) break
            val c = decoder.decode(bytes, pos, n, xyp, ts)
            for (i in 0 until c) { xs += xyp[i]; tsOut += ts[i] }
            pos += n
        }
        return xs.toIntArray() to tsOut.toIntArray()
    }

    private fun parallel(file: File, index: Evt3TimeIndex, lookahead: Int, fromUs: Long = Long.MIN_VALUE, stopAfter: Int = Int.MAX_VALUE): Pair<IntArray, IntArray> {
        val xs = ArrayList<Int>()
        val tsOut = ArrayList<Int>()
        var spans = 0
        Evt3ParallelDecoder(file, index, lookahead).decode(fromUs) { xyp, ts, count ->
            for (i in 0 until count) { xs += xyp[i]; tsOut += ts[i] }
            ++spans < stopAfter
        }
        return xs.toIntArray() to tsOut.toIntArray()
    }

    @Test
    fun `span-parallel decode equals the sequential decode from the start and from a seek`() {
        val (xyp, ts) = stream(3, 60_000, 200_000)        // ~49 TIME_HIGH changes
        val file = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(file, stepUs = 4_096L)!!
        assertTrue("several spans: ${index.entryCount}", index.entryCount >= 10)
        val (sx, st) = sequential(file, index)
        assertEquals(xyp.size, sx.size)
        assertArrayEquals(xyp, sx)
        assertArrayEquals(ts, st)
        for (lookahead in intArrayOf(1, 3, 8)) {
            val (px, pt) = parallel(file, index, lookahead)
            assertArrayEquals("lookahead $lookahead", sx, px)
            assertArrayEquals("lookahead $lookahead", st, pt)
        }
        // from a seek target in the middle: the same events a locate() + sequential decode gives
        val mid = 123_456L
        val (qx, qt) = sequential(file, index, mid)
        val (rx, rt) = parallel(file, index, 4, mid)
        assertArrayEquals(qx, rx)
        assertArrayEquals(qt, rt)
        assertTrue(qt.isNotEmpty() && qt[0].toLong() <= mid && qt.last() == ts.last())
        // the caller can stop early; the spans already in flight are waited for and dropped
        val (ex, _) = parallel(file, index, 4, Long.MIN_VALUE, stopAfter = 3)
        assertTrue(ex.size in 1 until xyp.size)
        assertArrayEquals(xyp.copyOf(ex.size), ex)
    }

    @Test
    fun `a bounded read stops at the span after its bound and decodes the same events up to there`() {
        val (xyp, ts) = stream(5, 60_000, 200_000)
        val file = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(file, stepUs = 4_096L)!!
        val until = 100_000L
        val xs = ArrayList<Int>()
        val tsOut = ArrayList<Int>()
        Evt3ParallelDecoder(file, index, 4).open(20_000L, until).use { spans ->
            while (spans.next()) for (i in 0 until spans.count) { xs += spans.xyp[i]; tsOut += spans.ts[i] }
        }
        val (qx, qt) = sequential(file, index, 20_000L)
        // The same events as an unbounded decode, as far as it went: past the bound, but not by more than one span.
        assertArrayEquals(qx.copyOf(xs.size), xs.toIntArray())
        assertArrayEquals(qt.copyOf(tsOut.size), tsOut.toIntArray())
        assertTrue("last ${tsOut.last()}", tsOut.last() >= until && tsOut.last() < until + 2 * 4_096L)
        assertTrue(tsOut.size < qt.size)
    }

    /** What the test stage leaves with a span: the order it was processed in and every event's running number. */
    private class Numbered {
        var preparedEntry = Int.MIN_VALUE
        var entry = Int.MIN_VALUE
        var seq = -1
        var count = -1
        var running = IntArray(0)
    }

    /**
     * Numbers the spans and their events as it processes them, a running count carried from span to span, so the
     * numbers only come out right when process() sees every span once, in file order and one at a time. Prepare sleeps
     * a little, differently per span, so the spans are ready out of order.
     */
    private class NumberingStage(private val failAt: Int = -1) : Evt3ParallelDecoder.SpanStage {
        private val inside = java.util.concurrent.atomic.AtomicInteger()
        private var processed = 0
        private var events = 0

        override fun newPayload(): Any = Numbered()

        override fun prepare(xyp: IntArray, ts: IntArray, count: Int, entry: Int, payload: Any) {
            (payload as Numbered).preparedEntry = entry
            Thread.sleep(Math.floorMod(entry * 7_919, 4).toLong())
        }

        override fun process(xyp: IntArray, ts: IntArray, count: Int, entry: Int, payload: Any) {
            check(inside.incrementAndGet() == 1) { "two spans processed at once" }
            try {
                val o = payload as Numbered
                check(o.preparedEntry == entry) { "span $entry processed before it was prepared" }
                check(processed != failAt) { "the stage failed on span $processed" }
                o.seq = processed++
                o.entry = entry
                o.count = count
                if (o.running.size < count) o.running = IntArray(count)
                for (i in 0 until count) o.running[i] = events + i
                events += count
            } finally {
                inside.decrementAndGet()
            }
        }
    }

    @Test
    fun `a span stage runs on every span once, in file order, after its prepare, and its payload comes with the span`() {
        val (xyp, ts) = stream(6, 60_000, 200_000)
        val file = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(file, stepUs = 4_096L)!!
        assertTrue("several spans: ${index.entryCount}", index.entryCount >= 10)
        for (lookahead in intArrayOf(1, 4, 8)) {
            var spansSeen = 0
            var total = 0
            Evt3ParallelDecoder(file, index, lookahead).open(Long.MIN_VALUE, stage = NumberingStage()).use { spans ->
                while (spans.next()) {
                    val o = spans.payload as Numbered
                    assertEquals("lookahead $lookahead: order", spansSeen, o.seq)
                    assertEquals("lookahead $lookahead: entry", spans.entry, o.entry)
                    assertEquals("lookahead $lookahead: count", spans.count, o.count)
                    for (i in 0 until spans.count) {
                        assertEquals("running number", total + i, o.running[i])
                        // The events themselves are the decoder's, untouched.
                        assertEquals(xyp[total + i], spans.xyp[i])
                        assertEquals(ts[total + i], spans.ts[i])
                    }
                    total += spans.count
                    spansSeen++
                }
                assertEquals(null, spans.payload)
            }
            assertEquals("lookahead $lookahead", xyp.size, total)
        }
    }

    @Test
    fun `a failing span stage surfaces its error from next at that span`() {
        val (xyp, ts) = stream(7, 60_000, 200_000)
        val file = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(file, stepUs = 4_096L)!!
        var spansSeen = 0
        val error = try {
            Evt3ParallelDecoder(file, index, 4).open(Long.MIN_VALUE, stage = NumberingStage(failAt = 3)).use { spans ->
                while (spans.next()) spansSeen++
            }
            null
        } catch (e: IllegalStateException) {
            e
        }
        assertEquals("the stage failed on span 3", error?.message)
        assertEquals(3, spansSeen)
    }

    @Test
    fun `a file without index entries decodes as one span`() {
        val (xyp, ts) = stream(4, 500, 3_000)                // all within one TIME_HIGH
        val file = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(file, stepUs = 4_096L)!!
        val (px, pt) = parallel(file, index, 2)
        assertArrayEquals(xyp, px)
        assertArrayEquals(ts, pt)
    }
}
