package com.example.handyevent

import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.util.ArrayDeque
import java.util.concurrent.CompletableFuture
import java.util.concurrent.ExecutionException
import java.util.concurrent.ForkJoinPool
import java.util.concurrent.Future

/**
 * Decodes an EVT3 file span by span on the common pool and hands the spans to the caller in file
 * order, on the caller's thread. A span is the stretch between two entries of the [Evt3TimeIndex]
 * (about [Evt3TimeIndex.stepUs] of recording), and every span starts from the decoder state the
 * index stored for its first byte, so the events equal a sequential decode token for token (the
 * index's contract, checked by `Evt3TimeIndexTest`; `Evt3ParallelDecoderTest` checks this class
 * against it). Only the wall time changes: [lookahead] spans are decoding while the caller
 * consumes the current one. A session may also run a [SpanStage] over every span, in file order
 * and ahead of the caller as well.
 *
 * Memory: `lookahead + 1` span buffers, each sized to its span's events (a dense 20 ms span of s4
 * is about 600k events, 4.6 MB) plus a 64 KB read buffer each; the buffers are reused across
 * spans and the decoder writes into them directly.
 */
class Evt3ParallelDecoder(
    private val raw: File,
    private val index: Evt3TimeIndex,
    private val lookahead: Int = LayerAssigner.DEFAULT_PARALLELISM
) {
    init {
        require(lookahead >= 1) { "at least one span must decode ahead" }
    }

    /**
     * Work on every decoded span ahead of the caller, on the common pool (2026-12-11: the playback engine's MLPF logits
     * and layer ids). [prepare] runs right after the span's decode, spans in any order and at the same time; [process]
     * runs in file order, one span at a time, once the span is prepared and the previous span processed, so it may carry
     * state from span to span. Both write into the stage's own object for the span buffer ([newPayload], made once per
     * buffer and reused), which the session hands over with the span ([Session.payload]). `entry` is the span's index
     * entry ([Session.entry]).
     */
    interface SpanStage {
        fun newPayload(): Any
        fun prepare(xyp: IntArray, ts: IntArray, count: Int, entry: Int, payload: Any) {}
        fun process(xyp: IntArray, ts: IntArray, count: Int, entry: Int, payload: Any)
    }

    /** A decoded span; its arrays belong to the decoder and are valid while the caller holds the span. */
    private class Span {
        var xyp = IntArray(0)
        var ts = IntArray(0)
        /** The session's [SpanStage] object for this buffer; null without one. */
        var payload: Any? = null
        var count = 0
        var fileOffset = 0L
        var length = 0L
        /** The index entry the span starts at; -1 for the stretch before the first entry. */
        var entry = -1
        val read: ByteBuffer = ByteBuffer.allocate(READ_BYTES)
    }

    /**
     * One pull-style run over the spans from the index entry at or before `fromUs` (the file's
     * first byte when there is none) to the end of the file: [next] moves to the next span, whose
     * events are then [xyp], [ts] and [count] until the following call. The events older than
     * `fromUs` at the front of the first span are included, as they are after a seek through
     * [Evt3TimeIndex.locate]. [close] waits for the spans still decoding (they read the file) and
     * closes it.
     */
    inner class Session internal constructor(
        fromUs: Long,
        private val untilUs: Long,
        private val stage: SpanStage?
    ) : Closeable {
        // RandomAccessFile's channel (API 1) rather than java.nio.file (API 26): positional reads are thread-safe.
        private val file = RandomAccessFile(raw, "r")
        private val channel: FileChannel = file.channel
        private val free = ArrayDeque<Span>()
        private val inFlight = ArrayDeque<Future<Span>>()
        private val last = index.entryCount - 1
        private var nextEntry = index.entryAtOrBefore(fromUs)        // -1: the stretch before the first entry
        private var current: Span? = null
        /** The stage's pass over the span submitted last: the next span's pass waits for it. */
        private var staged: CompletableFuture<Span>? = null

        var xyp: IntArray = EMPTY
            private set
        var ts: IntArray = EMPTY
            private set
        var count: Int = 0
            private set
        /**
         * The index entry the current span starts at (-1: the stretch before the first entry). Its events are the
         * ones a sequential decode numbers from the entry's first event on ([MlpfLogitCache.ordinalOf]).
         */
        var entry: Int = -1
            private set
        /** The session's [SpanStage] object for the current span, with what the stage wrote; null without a stage. */
        var payload: Any? = null
            private set

        init {
            repeat(lookahead + 1) { free.addLast(Span()) }
            repeat(lookahead) { submit() }
        }

        private fun submit() {
            if (nextEntry > last) return
            // A bounded read: a span whose events all come after untilUs (an entry's label is a lower bound of its
            // events) is not wanted, nor is any after it.
            if (nextEntry >= 0 && index.seekPointAt(nextEntry).labelUs > untilUs) {
                nextEntry = last + 1
                return
            }
            val k = nextEntry++
            val span = free.removeFirst()
            span.entry = k
            val state: Evt3DecoderState
            if (k < 0) {
                span.fileOffset = index.dataOffset
                span.length = (if (last >= 0) index.seekPointAt(0).fileOffset else index.rawLength) - index.dataOffset
                state = Evt3DecoderState.INITIAL
            } else {
                val point = index.seekPointAt(k)
                span.fileOffset = point.fileOffset
                span.length = index.spanEndAt(k) - point.fileOffset
                state = point.state
            }
            val pool = ForkJoinPool.commonPool()
            if (stage == null) {
                inFlight.addLast(pool.submit<Span> { decodeSpan(channel, span, state) })
                return
            }
            // The span decodes and is prepared at once; its pass waits for that and for the previous span's pass.
            val payload = span.payload ?: stage.newPayload().also { span.payload = it }
            val decoded = CompletableFuture.supplyAsync({
                decodeSpan(channel, span, state)
                stage.prepare(span.xyp, span.ts, span.count, span.entry, payload)
                span
            }, pool)
            val previous = staged
            val ready = if (previous == null) decoded else decoded.thenCombine(previous) { s, _ -> s }
            val passed = ready.thenApplyAsync({ s ->
                stage.process(s.xyp, s.ts, s.count, s.entry, payload)
                s
            }, pool)
            staged = passed
            inFlight.addLast(passed)
        }

        /** Moves to the next span in file order; false (and empty arrays) at the end of the file. */
        fun next(): Boolean {
            current?.let {
                free.addLast(it)
                current = null
            }
            val future = inFlight.pollFirst()
            if (future == null) {
                xyp = EMPTY
                ts = EMPTY
                payload = null
                count = 0
                return false
            }
            val span = try {
                future.get()
            } catch (e: ExecutionException) {
                throw e.cause ?: e
            }
            current = span
            xyp = span.xyp
            ts = span.ts
            payload = span.payload
            count = span.count
            entry = span.entry
            submit()
            return true
        }

        override fun close() {
            while (inFlight.isNotEmpty()) {
                try {
                    inFlight.removeFirst().get()
                } catch (_: Exception) {
                    // only the file must outlive the task; its result is dropped
                }
            }
            file.close()
        }
    }

    /**
     * A decode from the span holding [fromUs] on; with [untilUs], no span that starts after it is decoded (a bounded
     * read, such as a walk back's chunk, instead of decoding ahead to the end of the file).
     */
    fun open(fromUs: Long, untilUs: Long = Long.MAX_VALUE, stage: SpanStage? = null): Session = Session(fromUs, untilUs, stage)

    /** [open] and [Session.next] in a loop, each span to [block] until it returns false. */
    fun decode(fromUs: Long, block: (xyp: IntArray, ts: IntArray, count: Int) -> Boolean) {
        open(fromUs).use { session ->
            while (session.next()) {
                if (!block(session.xyp, session.ts, session.count)) break
            }
        }
    }

    private fun decodeSpan(channel: FileChannel, span: Span, state: Evt3DecoderState): Span {
        val decoder = Evt3Decoder()
        decoder.restoreState(state)
        // About two bytes an event is the usual density; the arrays grow when a stretch is denser.
        val estimate = (span.length / 2 + MAX_EVENTS_PER_READ).coerceIn(MAX_EVENTS_PER_READ.toLong(), Int.MAX_VALUE.toLong()).toInt()
        if (span.xyp.size < estimate) {
            span.xyp = IntArray(estimate)
            span.ts = IntArray(estimate)
        }
        var count = 0
        var position = span.fileOffset
        val end = span.fileOffset + span.length
        val buf = span.read
        while (position < end) {
            buf.clear()
            val want = minOf(buf.capacity().toLong(), end - position).toInt()
            buf.limit(want)
            var read = 0
            while (read < want) {
                val n = channel.read(buf, position + read)
                if (n <= 0) break
                read += n
            }
            // Tokens are two bytes and spans begin and end on token boundaries; an odd byte can
            // only be the file's trailing one, which a sequential decode drops as well.
            val even = read and 1.inv()
            if (even == 0) break
            // Room for the worst case of this read (a VECT_12 token is two bytes for 12 events).
            if (count + even / 2 * 12 > span.xyp.size) {
                val cap = maxOf(count + even / 2 * 12, span.xyp.size + span.xyp.size / 2)
                span.xyp = span.xyp.copyOf(cap)
                span.ts = span.ts.copyOf(cap)
            }
            count += decoder.decode(buf.array(), 0, even, span.xyp, span.ts, count)
            position += even
        }
        span.count = count
        return span
    }

    private companion object {
        const val READ_BYTES = 64 * 1024
        const val MAX_EVENTS_PER_READ = READ_BYTES / 2 * 12
        val EMPTY = IntArray(0)
    }
}
