package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger
import kotlin.random.Random

/**
 * The timeline's event counts per TIME_HIGH step: equal to the events the decoder emits, binned by their timestamps,
 * for single and vector events, repeated TIME_HIGH tokens, a hole, a TIME_HIGH wrap and tokens before the first
 * TIME_HIGH, on any number of threads and any index step.
 */
class Evt3EventHistogramTest {

    private class Stream(val raw: File, val times: LongArray)

    /**
     * Events from 50 ms before the 2^24 µs TIME_HIGH wrap, with an 84 ms hole (no tokens at all, as when the phone
     * drops a buffer), runs of vector events next to single ones, and repeated TIME_HIGH tokens.
     */
    private fun stream(seed: Int): Stream {
        val rnd = Random(seed)
        val out = ByteArrayOutputStream()
        fun word(type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0xFFF)
            out.write(token and 0xFF)
            out.write((token ushr 8) and 0xFF)
        }
        // Not timed: before the first TIME_HIGH the decoder emits nothing.
        repeat(3) { word(0x2, rnd.nextInt(1280)) }
        val times = ArrayList<Long>()
        var t = (1L shl 24) - 50_000L
        val end = t + 400_000L
        var lastHi = -1
        var lastLo = -1
        while (t < end) {
            if (t in (1L shl 24) + 100_000L until (1L shl 24) + 184_000L) {
                t = (1L shl 24) + 184_000L
                continue
            }
            val hi = ((t ushr 12) and 0xFFF).toInt()
            val lo = (t and 0xFFF).toInt()
            if (hi != lastHi || rnd.nextInt(40) == 0) {
                word(0x8, hi)
                lastHi = hi
                lastLo = -1
            }
            if (lo != lastLo) {
                word(0x6, lo)
                lastLo = lo
            }
            word(0x0, rnd.nextInt(720))
            when (rnd.nextInt(4)) {
                0, 1 -> {
                    word(0x2, rnd.nextInt(1280) or (rnd.nextInt(2) shl 11))
                    times += t
                }
                2 -> {
                    word(0x3, rnd.nextInt(1200) or (rnd.nextInt(2) shl 11))
                    val mask = rnd.nextInt(1 shl 12)
                    word(0x4, mask)
                    repeat(Integer.bitCount(mask)) { times += t }
                }
                else -> {
                    word(0x3, rnd.nextInt(1200) or (rnd.nextInt(2) shl 11))
                    val mask = rnd.nextInt(1 shl 12)
                    word(0x5, mask)
                    repeat(Integer.bitCount(mask and 0xFF)) { times += t }
                }
            }
            t += 1 + rnd.nextInt(if (t % 200_000L < 40_000L) 4 else 40)
        }
        val dir = Files.createTempDirectory("evt-hist").toFile().also { it.deleteOnExit() }
        val header = "% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n".toByteArray(Charsets.US_ASCII)
        val raw = File(dir, "stream.raw").apply { writeBytes(header + out.toByteArray()); deleteOnExit() }
        return Stream(raw, times.toLongArray())
    }

    private fun index(raw: File, stepUs: Long): Evt3TimeIndex = Evt3TimeIndex.build(raw, stepUs)!!

    /** The decoder's events, binned by their timestamps (epoch included), from tick [startUs]. */
    private fun decodedCounts(raw: File, index: Evt3TimeIndex, startUs: Long, ticks: Int): IntArray {
        val counts = IntArray(ticks)
        val decoder = Evt3Decoder()
        val bytes = raw.readBytes()
        val offset = index.dataOffset.toInt()
        val xyp = IntArray(bytes.size * 6)
        val ts = IntArray(bytes.size * 6)
        val n = decoder.decode(bytes, offset, bytes.size - offset, xyp, ts, 0)
        for (i in 0 until n) counts[((ts[i].toLong() - startUs) / Evt3EventHistogram.TICK_US).toInt()]++
        return counts
    }

    @Test
    fun `the counts per tick are the decoder's events binned by timestamp, on any thread count and index step`() {
        val s = stream(seed = 3)
        for (step in longArrayOf(4_096L, 20_000L, 100_000L)) {
            val idx = index(s.raw, step)
            assertEquals(s.times.size.toLong(), idx.eventCount)
            val reference = Evt3EventHistogram.build(s.raw, idx, parallelism = 1)!!
            val startUs = (idx.labelAt(0) / Evt3EventHistogram.TICK_US) * Evt3EventHistogram.TICK_US
            assertEquals(startUs, reference.startUs)
            val expected = IntArray(reference.tickCount)
            for (t in s.times) expected[((t - startUs) / Evt3EventHistogram.TICK_US).toInt()]++
            val got = IntArray(reference.tickCount) { reference.countAt(it) }
            assertArrayEquals("step $step", expected, got)
            assertArrayEquals("step $step vs the decoder", decodedCounts(s.raw, idx, startUs, reference.tickCount), got)
            assertEquals(idx.eventCount, reference.total)
            for (threads in intArrayOf(2, 3, 8, 24)) {
                val h = Evt3EventHistogram.build(s.raw, idx, parallelism = threads)!!
                assertArrayEquals("step $step, $threads threads", got, IntArray(h.tickCount) { h.countAt(it) })
            }
        }
    }

    @Test
    fun `the hole and the wrap show as they are`() {
        val s = stream(seed = 4)
        val h = Evt3EventHistogram.build(s.raw, index(s.raw, 20_000L))!!
        val tick = Evt3EventHistogram.TICK_US
        // The hole [2^24 + 100 ms, 2^24 + 184 ms): no events in the ticks wholly inside it.
        val holeFrom = (1L shl 24) + 100_000L
        val holeTo = (1L shl 24) + 184_000L
        val firstInside = ((holeFrom - h.startUs + tick - 1) / tick).toInt()
        val lastInside = ((holeTo - h.startUs) / tick).toInt() - 1
        assertTrue(lastInside - firstInside >= 18)
        for (k in firstInside..lastInside) assertEquals("tick $k", 0, h.countAt(k))
        // Around the wrap the counts go on: the ticks just before and after 2^24 have events.
        val wrapTick = (((1L shl 24) - h.startUs) / tick).toInt()
        assertTrue(h.countAt(wrapTick - 1) > 0 && h.countAt(wrapTick) > 0)
        assertEquals(s.times.size.toLong(), h.total)
    }

    @Test
    fun `ranges count whole ticks exactly and cut ticks in proportion`() {
        val h = Evt3EventHistogram.of(8_192L, intArrayOf(10, 0, 30, 5))
        val tick = Evt3EventHistogram.TICK_US.toDouble()
        assertEquals(45L, h.total)
        assertEquals(30, h.peak)
        assertEquals(40.0, h.eventsBetween(8_192.0, 8_192.0 + 3 * tick), 1e-9)
        assertEquals(45.0, h.eventsBetween(0.0, 1e9), 1e-9)
        // Half of tick 0 and half of tick 2 (tick 1 is empty).
        assertEquals(5.0 + 15.0, h.eventsBetween(8_192.0 + tick / 2, 8_192.0 + 2.5 * tick), 1e-9)
        assertEquals(0.0, h.eventsBetween(8_192.0 + 1.1 * tick, 8_192.0 + 1.9 * tick), 1e-9)
        assertEquals(0.0, h.eventsBetween(5.0, 5.0), 1e-9)
        assertEquals(30, h.peakBetween(8_192.0 + 1.5 * tick, 8_192.0 + 2.1 * tick))
        assertEquals(0, h.peakBetween(8_192.0 + 1.2 * tick, 8_192.0 + 1.8 * tick))
        assertEquals(10, h.peakBetween(-1e9, 8_192.0 + 0.5 * tick))
        assertEquals(1, h.emptyTicks)
        assertEquals(1, h.emptyTicksBetween(8_192.0 + 0.9 * tick, 8_192.0 + 1.1 * tick))
        assertEquals(0, h.emptyTicksBetween(8_192.0 + 2.0 * tick, 1e9))
        assertEquals(0, h.emptyTicksBetween(-1e9, 8_000.0))
        assertEquals(0, h.countAt(-1))
        assertEquals(0, h.countAt(4))
    }

    /**
     * `-Dhandyevent.realRaw=<evt3.raw>`: counts a real recording (its index loaded or built next to it), checks the
     * total against the index, and reports the time on 1 thread and on all of them.
     */
    @Test
    fun `on a real recording the counts add up to the index`() {
        val rawPath = System.getProperty("handyevent.realRaw").orEmpty()
        org.junit.Assume.assumeTrue("set -Dhandyevent.realRaw to run", rawPath.isNotEmpty())
        val raw = File(rawPath)
        val idx = Evt3TimeIndex.loadOrBuild(raw)!!
        for (threads in intArrayOf(1, Runtime.getRuntime().availableProcessors())) {
            val started = System.nanoTime()
            val h = Evt3EventHistogram.build(raw, idx, parallelism = threads)!!
            val seconds = (System.nanoTime() - started) / 1e9
            assertEquals(idx.eventCount, h.total)
            val zero = (0 until h.tickCount).count { h.countAt(it) == 0 }
            println(
                String.format(
                    java.util.Locale.US, "%s: %,d events, %,d ticks (%,d empty), peak %,d per tick, %d threads %.2f s (%.0f MB/s)",
                    raw.name, h.total, h.tickCount, zero, h.peak, threads, seconds, raw.length() / 1e6 / seconds
                )
            )
        }
    }

    @Test
    fun `a cancelled count gives nothing`() {
        val s = stream(seed = 5)
        val idx = index(s.raw, 4_096L)
        val calls = AtomicInteger()
        assertNull(Evt3EventHistogram.build(s.raw, idx, parallelism = 4, isCancelled = { calls.incrementAndGet() > 3 }))
    }
}
