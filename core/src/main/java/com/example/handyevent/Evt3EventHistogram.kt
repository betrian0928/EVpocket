package com.example.handyevent

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.util.concurrent.ExecutionException
import java.util.concurrent.ForkJoinPool
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.stream.IntStream

/**
 * Exact event counts of an EVT3 recording per tick of [TICK_US] µs, one TIME_HIGH step: what the timeline's event-rate
 * strip draws. An event's decoder timestamp is `epoch + (TIME_HIGH shl 12 | TIME_LOW)`, so its tick is the TIME_HIGH
 * step it was emitted under, whatever its TIME_LOW: counting events per TIME_HIGH step needs no decoding, only the
 * token scan [Evt3TimeIndex.build] already makes (type 0x2 one event, 0x4 and 0x5 one per set bit, all after the first
 * TIME_HIGH). Every index span starts at a TIME_HIGH token whose step is the span's label, so the spans are counted in
 * parallel, each from its label; the counts add up to [Evt3TimeIndex.eventCount].
 *
 * Within a tick the events are taken as uniform when a time range cuts it ([eventsBetween]); a hole in the recording
 * (the phone's RAWs have ~84 ms ones) shows as ticks with no events, to the tick.
 */
class Evt3EventHistogram private constructor(
    /** Decoder time (µs) at which tick 0 starts: the first index label, a multiple of [TICK_US]. */
    val startUs: Long,
    private val counts: IntArray
) {
    /** Events before tick k ([counts] summed below k); size [tickCount] + 1. */
    private val prefix = LongArray(counts.size + 1).also { p ->
        for (k in counts.indices) p[k + 1] = p[k] + counts[k]
    }

    val tickCount: Int get() = counts.size

    /** Decoder time (µs) at which the last tick ends. */
    val endUs: Long get() = startUs + counts.size * TICK_US

    /** All events counted: the index's event count. */
    val total: Long get() = prefix[counts.size]

    /** The largest count of one tick. */
    val peak: Int = counts.maxOrNull() ?: 0

    /** Events in tick [k] (0 outside the recording). */
    fun countAt(k: Int): Int = if (k in counts.indices) counts[k] else 0

    /**
     * Events with decoder timestamps in `[fromUs, toUs)`; a tick the range cuts contributes in proportion to the part
     * of it inside (its events taken as uniform over it). Exact whenever both ends fall on tick boundaries.
     */
    fun eventsBetween(fromUs: Double, toUs: Double): Double {
        if (!(toUs > fromUs) || counts.isEmpty()) return 0.0
        return cumulative(toUs) - cumulative(fromUs)
    }

    /** Events before decoder time [tUs], ticks cut in proportion. */
    private fun cumulative(tUs: Double): Double {
        val x = (tUs - startUs) / TICK_US
        if (x <= 0.0) return 0.0
        if (x >= counts.size) return prefix[counts.size].toDouble()
        val k = x.toInt()
        return prefix[k] + counts[k] * (x - k)
    }

    /** Empty ticks before tick k; size [tickCount] + 1. */
    private val emptyPrefix = IntArray(counts.size + 1).also { p ->
        for (k in counts.indices) p[k + 1] = p[k] + if (counts[k] == 0) 1 else 0
    }

    /** Ticks without a single event: inside a dense recording, its holes (lost buffers). */
    val emptyTicks: Int get() = emptyPrefix[counts.size]

    /** The largest count of one tick among the ticks that `[fromUs, toUs)` touches (0 when it touches none). */
    fun peakBetween(fromUs: Double, toUs: Double): Int {
        val (a, b) = touched(fromUs, toUs) ?: return 0
        var best = 0
        for (k in a until b) if (counts[k] > best) best = counts[k]
        return best
    }

    /** Empty ticks among those `[fromUs, toUs)` touches. */
    fun emptyTicksBetween(fromUs: Double, toUs: Double): Int {
        val (a, b) = touched(fromUs, toUs) ?: return 0
        return emptyPrefix[b] - emptyPrefix[a]
    }

    /** The ticks `[a, b)` that `[fromUs, toUs)` touches, or null when it touches none. */
    private fun touched(fromUs: Double, toUs: Double): Pair<Int, Int>? {
        if (!(toUs > fromUs) || counts.isEmpty()) return null
        val a = Math.floor((fromUs - startUs) / TICK_US).coerceIn(0.0, counts.size.toDouble()).toInt()
        val b = Math.ceil((toUs - startUs) / TICK_US).coerceIn(0.0, counts.size.toDouble()).toInt()
        return if (b > a) a to b else null
    }

    companion object {
        /** One TIME_HIGH step. */
        const val TICK_US = 4_096L
        /** More ticks than this (some 76 hours) means a damaged index or RAW; [build] refuses it. */
        const val MAX_TICKS = 1 shl 26
        private const val READ_BYTES = 1 shl 20
        private const val TASKS_PER_THREAD = 8

        /** A histogram from known counts, for tests and callers that have them already. */
        fun of(startUs: Long, counts: IntArray): Evt3EventHistogram {
            require(Math.floorMod(startUs, TICK_US) == 0L) { "ticks start on a multiple of $TICK_US us" }
            return Evt3EventHistogram(startUs, counts.copyOf())
        }

        /**
         * Counts [raw]'s events per tick, the spans of [index] scanned on [parallelism] threads; [onProgress] gets
         * 0..1 (from worker threads). Null when cancelled; an index without entries (no TIME_HIGH at all) gives an
         * empty histogram, as such a file has no timed events.
         */
        fun build(
            raw: File,
            index: Evt3TimeIndex,
            parallelism: Int = Runtime.getRuntime().availableProcessors(),
            onProgress: ((Float) -> Unit)? = null,
            isCancelled: () -> Boolean = { false }
        ): Evt3EventHistogram? {
            val entries = index.entryCount
            if (entries == 0) return Evt3EventHistogram(0L, IntArray(0))
            val firstTick = Math.floorDiv(index.labelAt(0), TICK_US)
            val lastTick = Math.floorDiv(maxOf(index.lastEventUs, index.labelAt(entries - 1)), TICK_US)
            val ticks = lastTick - firstTick + 1
            require(ticks in 1..MAX_TICKS.toLong()) { "recording spans $ticks ticks of $TICK_US us" }
            val counts = IntArray(ticks.toInt())
            val threads = parallelism.coerceIn(1, entries)
            val tasks = minOf(entries, threads * TASKS_PER_THREAD)
            val done = AtomicInteger()
            val cancelled = AtomicBoolean(false)
            RandomAccessFile(raw, "r").use { file ->
                val channel = file.channel
                // A parallel stream started from a task of its own pool runs in that pool: [threads] workers at most.
                val pool = ForkJoinPool(threads)
                try {
                    pool.submit {
                        IntStream.range(0, tasks).parallel().forEach { task ->
                            val a = (task.toLong() * entries / tasks).toInt()
                            val b = ((task + 1).toLong() * entries / tasks).toInt()
                            if (!cancelled.get() && !countRange(channel, index, a, b, firstTick, counts, isCancelled)) {
                                cancelled.set(true)
                            }
                            onProgress?.invoke(done.incrementAndGet().toFloat() / tasks)
                        }
                    }.get()
                } catch (e: ExecutionException) {
                    throw e.cause ?: e
                } finally {
                    pool.shutdown()
                }
            }
            if (cancelled.get() || isCancelled()) return null
            return Evt3EventHistogram(firstTick * TICK_US, counts)
        }

        /**
         * Counts the spans of entries `[a, b)`: bytes from entry a's offset to the end of entry b - 1's span, the
         * TIME_HIGH step followed from entry a's label. The ticks a range writes lie before the label of entry b, so
         * ranges never write the same tick. False when cancelled.
         */
        private fun countRange(
            channel: FileChannel,
            index: Evt3TimeIndex,
            a: Int,
            b: Int,
            firstTick: Long,
            counts: IntArray,
            isCancelled: () -> Boolean
        ): Boolean {
            var position = index.offsetAt(a)
            val end = index.spanEndAt(b - 1)
            var tick = Math.floorDiv(index.labelAt(a), TICK_US)
            var slot = (tick - firstTick).toInt()
            var high = (tick and 0xFFF).toInt()
            val bytes = ByteArray(READ_BYTES)
            val buffer = ByteBuffer.wrap(bytes)
            var carry = 0
            var pending = 0
            while (position < end) {
                if (isCancelled()) return false
                buffer.clear()
                buffer.position(carry)
                buffer.limit((carry + minOf(READ_BYTES - carry.toLong(), end - position)).toInt())
                val n = channel.read(buffer, position)
                if (n <= 0) break
                position += n
                val limit = carry + n
                var i = 0
                while (i + 1 < limit) {
                    val token = (bytes[i].toInt() and 0xFF) or ((bytes[i + 1].toInt() and 0xFF) shl 8)
                    val payload = token and 0xFFF
                    when (token ushr 12) {
                        0x2 -> pending++
                        0x4 -> pending += Integer.bitCount(payload)
                        0x5 -> pending += Integer.bitCount(payload and 0xFF)
                        0x8 -> if (payload != high) {
                            if (pending != 0) {
                                if (slot in counts.indices) counts[slot] += pending
                                pending = 0
                            }
                            // Forward to the new step; a smaller value wrapped past 4,095 (the decoder's epoch).
                            val delta = (payload - high) and 0xFFF
                            high = payload
                            tick += delta
                            slot = (tick - firstTick).toInt()
                        }
                    }
                    i += 2
                }
                if (i < limit) {
                    bytes[0] = bytes[i]
                    carry = 1
                } else {
                    carry = 0
                }
            }
            if (pending != 0 && slot in counts.indices) counts[slot] += pending
            return true
        }
    }
}
