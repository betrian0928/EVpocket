package com.example.handyevent

import kotlin.math.floor

/** Explicit, manually chosen approximation of a common plane; not a calibration. */
internal data class DagrLiveRoi(val regions: CommonViewRoi, val eventRotation: Int) {
    init { require(eventRotation in setOf(0, 90, 180, 270)) }

    fun imageRoi(frame: OwnedRgbFrame): DagrImageRoi {
        require(frame.streamGeneration == regions.rgbGeneration)
        val box = regions.rgb
        // Use the very same integral crop for preprocessing and inverse box projection.
        val left = floor(box.x1.toDouble()).toInt().coerceAtLeast(frame.cropLeft)
        val top = floor(box.y1.toDouble()).toInt().coerceAtLeast(frame.cropTop)
        val right = kotlin.math.ceil(box.x2.toDouble()).toInt().coerceAtMost(frame.cropLeft + frame.width)
        val bottom = kotlin.math.ceil(box.y2.toDouble()).toInt().coerceAtMost(frame.cropTop + frame.height)
        require(right > left && bottom > top) { "RGB ROI is outside the analysis crop" }
        return DagrImageRoi(left - frame.cropLeft, top - frame.cropTop, right - left, bottom - top)
    }

    fun eventToModel(x: Int, y: Int): Pair<Int, Int>? {
        val packed = eventToPackedModel(x, y)
        return if (packed < 0) null else (packed ushr 8) to (packed and 255)
    }

    fun containsEvent(x: Int, y: Int): Boolean {
        val r = regions.event
        return !(x < r.x1 || x >= r.x2 || y < r.y1 || y >= r.y2)
    }

    /** Allocation-free hot path on every event. */
    fun eventToPackedModel(x: Int, y: Int): Int {
        val r = regions.event
        if (!containsEvent(x, y)) return -1
        val u = (x - r.x1) / (r.x2 - r.x1)
        val v = (y - r.y1) / (r.y2 - r.y1)
        val a: Float; val b: Float
        when (eventRotation) {
            0 -> { a = u; b = v }
            90 -> { a = 1f - v; b = u }
            180 -> { a = 1f - u; b = 1f - v }
            else -> { a = v; b = 1f - u }
        }
        return ((a * 320).toInt().coerceIn(0, 319) shl 8) or (b * 215).toInt().coerceIn(0, 214)
    }

    fun modelToEvent(box: AlgorithmBox): AlgorithmBox? {
        val r = regions.event
        fun point(x: Float, y: Float): Pair<Float, Float> {
            val u = x / 320f; val v = y / 215f
            val p = when (eventRotation) {
                0 -> u to v
                90 -> v to (1f - u)
                180 -> (1f - u) to (1f - v)
                else -> (1f - v) to u
            }
            return (r.x1 + p.first * (r.x2 - r.x1)) to (r.y1 + p.second * (r.y2 - r.y1))
        }
        val corners = listOf(point(box.x1, box.y1), point(box.x2, box.y1),
            point(box.x1, box.y2), point(box.x2, box.y2))
        val result = AlgorithmBox(corners.minOf { it.first }.coerceAtLeast(r.x1),
            corners.minOf { it.second }.coerceAtLeast(r.y1),
            corners.maxOf { it.first }.coerceAtMost(r.x2), corners.maxOf { it.second }.coerceAtMost(r.y2))
        return result.takeIf { it.x2 > it.x1 && it.y2 > it.y1 }
    }
}

/** Immutable suffixes shared by candidate prefixes; only the input worker constructs them. */
internal class DagrEventChunk private constructor(
    val previous: DagrEventChunk?, private val pos: FloatArray, private val pol: FloatArray,
) {
    val nodes: Int = pol.size
    val totalNodes: Int = Math.addExact(previous?.totalNodes ?: 0, nodes)
    fun copyOwnInto(positions: FloatArray, polarity: FloatArray) {
        val offset=totalNodes-nodes
        pos.copyInto(positions,offset*3);pol.copyInto(polarity,offset)
    }
    companion object {
        fun seal(previous:DagrEventChunk?,positions:FloatArray,polarity:FloatArray,from:Int,to:Int):DagrEventChunk {
            require(from==(previous?.totalNodes ?: 0) && to>from && to<=polarity.size && to*3<=positions.size)
            return DagrEventChunk(previous,positions.copyOfRange(from*3,to*3),polarity.copyOfRange(from,to))
        }
    }
}

/** Counters cross the input/event workers; no retained window or array reference. */
internal class DagrDeferredWindowStats {
    private val emitted=java.util.concurrent.atomic.AtomicLong()
    private val chunks=java.util.concurrent.atomic.AtomicLong()
    private val sealedNodes=java.util.concurrent.atomic.AtomicLong()
    private val materialized=java.util.concurrent.atomic.AtomicLong()
    private val materializedNodes=java.util.concurrent.atomic.AtomicLong()
    private val materializeNs=java.util.concurrent.atomic.AtomicLong()
    fun seal(nodes:Int) {chunks.incrementAndGet();sealedNodes.addAndGet(nodes.toLong())}
    fun emit() {emitted.incrementAndGet()}
    fun materialize(nodes:Int,ns:Long) {
        materializedNodes.addAndGet(nodes.toLong());materializeNs.addAndGet(ns);materialized.incrementAndGet()
    }
    fun snapshot()=linkedMapOf("deferredEmitted" to emitted.get(),"sealedChunks" to chunks.get(),
        "sealedNodes" to sealedNodes.get(),"materializedWindows" to materialized.get(),
        "materializedNodes" to materializedNodes.get(),"materializeNs" to materializeNs.get())
}

/** Normal constructor retains the existing array contract. Deferred factory owns immutable
 * suffixes, and creates one private active-array pair at first access, on the consumer. */
internal class DagrLiveWindow private constructor(
    val generation:Long,val startUs:Long,val endUs:Long,val receivedNs:Long,
    private val payload:Lazy<Pair<FloatArray,FloatArray>>,
) {
    constructor(generation:Long,startUs:Long,endUs:Long,positions:FloatArray,polarity:FloatArray,receivedNs:Long):
        this(generation,startUs,endUs,receivedNs,lazyOf(positions to polarity))
    val positions:FloatArray get()=payload.value.first
    val polarity:FloatArray get()=payload.value.second
    internal val materialized:Boolean get()=payload.isInitialized()
    companion object {
        fun deferred(generation:Long,startUs:Long,endUs:Long,receivedNs:Long,tail:DagrEventChunk?,
            nodes:Int,stats:DagrDeferredWindowStats):DagrLiveWindow {
            require(nodes==(tail?.totalNodes ?: 0))
            stats.emit()
            return DagrLiveWindow(generation,startUs,endUs,receivedNs,lazy(LazyThreadSafetyMode.SYNCHRONIZED) {
                val start=System.nanoTime()
                val positions=FloatArray(Math.multiplyExact(nodes,3));val polarity=FloatArray(nodes)
                var chunk=tail
                while(chunk!=null) {chunk.copyOwnInto(positions,polarity);chunk=chunk.previous}
                stats.materialize(nodes,System.nanoTime()-start)
                positions to polarity
            })
        }
    }
}


/**
 * A fixed ROI is separable in the integer sensor x/y coordinates. Cache the same Float
 * division, rotation, truncation and clamp as eventToPackedModel(), without replacing a
 * division with a reciprocal (which can move a point across a pixel boundary).
 *
 * The source ROI is immutable. Tables cover the declared sensor, including -1 entries
 * outside the half-open ROI. Unusual sensor geometries keep the reference implementation;
 * this bounds cache storage to 32 KiB and does not change which events are accepted.
 */
internal class DagrLiveRoiLookup private constructor(
    private val x: IntArray,
    private val y: IntArray,
) {
    val bytes: Int get() = (x.size + y.size) * Int.SIZE_BYTES

    fun eventToPackedModel(px: Int, py: Int): Int {
        if (px !in x.indices || py !in y.indices) return -1
        val a = x[px]
        val b = y[py]
        return if (a < 0 || b < 0) -1 else a or b
    }

    companion object {
        const val MAX_AXIS = 4096
        const val MAX_BYTES = 2 * MAX_AXIS * Int.SIZE_BYTES

        fun create(roi: DagrLiveRoi): DagrLiveRoiLookup? {
            val geometry = roi.regions.eventGeometry
            if (geometry.width !in 1..MAX_AXIS || geometry.height !in 1..MAX_AXIS) return null
            val r = roi.regions.event
            val rotation = roi.eventRotation
            fun axis(length: Int, lo: Float, hi: Float, horizontal: Boolean): IntArray =
                IntArray(length) { p ->
                    if (p < lo || p >= hi) -1 else {
                        val normalized = (p - lo) / (hi - lo)
                        val reversed = if (horizontal) rotation == 180 || rotation == 270
                            else rotation == 90 || rotation == 180
                        val value = if (reversed) 1f - normalized else normalized
                        val modelX = horizontal == (rotation == 0 || rotation == 180)
                        if (modelX) (value * 320).toInt().coerceIn(0, 319) shl 8
                        else (value * 215).toInt().coerceIn(0, 214)
                    }
                }
            return DagrLiveRoiLookup(axis(geometry.width, r.x1, r.x2, true),
                axis(geometry.height, r.y1, r.y2, false))
        }
    }
}

/** Segmented counters of the input worker's own work; every field is monotonic since reset(). */
internal data class DagrLiveWindowBuilderStats(
    val eventsOffered: Long, val eventsInRoi: Long, val eventsOutsideRoi: Long, val eventsOverflowed: Long,
    val invalidTimestamps: Long, val windowsEmitted: Long, val windowsRejected: Long,
    /** Time inside offer() including window copies and the emit callback. */
    val offerNs: Long,
    /** Copying a completed window out of the reusable buffers. */
    val copyNs: Long,
    /** Time inside the emit callback (session lock, image pairing). */
    val emitNs: Long,
    val maxWindowNodes: Int, val lastWindowNodes: Int,
)

/**
 * Bounded, contiguous storage for queued event batches. One producer (the USB decode thread)
 * and one consumer (the input worker) call offer/take/release under the session lock; the
 * consumer reads its in-flight range without it. Replaces two copyOf() allocations per batch
 * (up to ~800 batches/s at 16 KiB decode chunks) with one copy into reused storage.
 *
 * Limits keep the previous event budget: [eventCapacity] events in total, and a batch must be
 * contiguous, so a full ring holds fewer events when the in-flight batch splits the free space.
 * [batchCapacity] bounds descriptor count only. The caller decides what to do when offer()
 * returns false; this class never drops or truncates by itself.
 */
internal class DagrLiveBatchRing(val eventCapacity: Int = 600_000, val batchCapacity: Int = 1024) {
    class Batch(val offset: Int, val count: Int, val revision: Long, val roi: DagrLiveRoi,
                val arrival: Long, val gap: Long)
    val xyp = IntArray(eventCapacity)
    val ts = IntArray(eventCapacity)
    private val queue = ArrayDeque<Batch>()
    private var inFlight: Batch? = null
    private var head = 0   // offset of the oldest live (queued or in-flight) batch
    private var tail = 0   // next free offset; equals head only when nothing is live
    /** Queued plus in-flight events. */
    var liveEvents = 0; private set
    var queuedEvents = 0; private set
    val queuedBatches: Int get() = queue.size
    val full: Boolean get() = queue.size >= batchCapacity

    init { require(eventCapacity > 0 && batchCapacity > 0) }

    fun offer(srcXyp: IntArray, srcTs: IntArray, count: Int, revision: Long, roi: DagrLiveRoi,
              arrival: Long, gap: Long): Boolean {
        require(count in 1..minOf(srcXyp.size, srcTs.size))
        if (queue.size >= batchCapacity) return false
        val offset = reserve(count)
        if (offset < 0) return false
        System.arraycopy(srcXyp, 0, xyp, offset, count)
        System.arraycopy(srcTs, 0, ts, offset, count)
        queue.addLast(Batch(offset, count, revision, roi, arrival, gap))
        liveEvents += count; queuedEvents += count
        return true
    }

    private fun reserve(count: Int): Int {
        if (liveEvents == 0) { head = 0; tail = 0 }
        if (tail >= head) {
            if (count <= eventCapacity - tail) { val offset = tail; tail += count; return offset }
            if (count < head) { tail = count; return 0 }   // wrap; the gap at the end is dead until head passes
            return -1
        }
        if (count < head - tail) { val offset = tail; tail += count; return offset }
        return -1
    }

    fun take(): Batch? {
        check(inFlight == null) { "A batch is already in flight" }
        val batch = queue.removeFirstOrNull() ?: return null
        inFlight = batch
        queuedEvents -= batch.count
        return batch
    }

    fun release(batch: Batch) {
        check(inFlight === batch) { "Released batch is not in flight" }
        inFlight = null
        liveEvents -= batch.count
        val next = queue.firstOrNull()
        if (next == null) { head = 0; tail = 0 } else head = next.offset
    }

    /** Discards every queued batch (never the in-flight one) and returns how many. */
    fun dropQueued(): Int {
        val dropped = queue.size
        queue.clear(); queuedEvents = 0
        val flying = inFlight
        if (flying == null) { head = 0; tail = 0; liveEvents = 0 }
        else { head = flying.offset; tail = flying.offset + flying.count; liveEvents = flying.count }
        return dropped
    }
}

/**
 * Input worker only. Rejects whole overflowing/incomplete windows instead of truncating nodes.
 *
 * Two implementations of the same per-event loop: the Kotlin reference, and [DagrInputNative]
 * as an optional candidate ([native] = true). Production uses Kotlin after device ABBA.
 * They must produce identical windows; the JNI
 * side is checked against a float32 port of this class on the desktop
 * (tools/dagr_check_live_input_core.py) and against this class on the phone
 * (DagrLiveInputDeviceTest).
 */
internal class DagrLiveWindowBuilder(
    private val capacity: Int = 150_000,
    private val native: Boolean = false,
    /** Kotlin candidate only; leave off until device parity and overload/control ABBA pass. */
    private val skipOverflowMapping: Boolean = false,
    /** Kotlin candidate only; default remains the arithmetic reference until device ABBA. */
    private val roiLookup: Boolean = false,
    private val prefixPeriodUs: Long = WINDOW_US,
    private val deferredWindows: Boolean = false,
) {
    private val unwrap = EventTimestampUnwrapper()
    private var generation = 0L
    private var start = -1L        // Kotlin path: < 0 means no open window
    private var count = 0
    private var overflow = false
    private var nextPrefixUs = prefixPeriodUs
    private var sealedTail:DagrEventChunk?=null
    private var sealedNodes=0
    private var sealedBegin=Long.MIN_VALUE
    private val deferredLedger=DagrDeferredWindowStats()
    fun deferredStats()=deferredLedger.snapshot()
    private fun resetDeferred() {sealedTail=null;sealedNodes=0;sealedBegin=Long.MIN_VALUE}
    private val pos = FloatArray(capacity * 3)
    private val pol = FloatArray(capacity)
    private var lookupRoi: DagrLiveRoi? = null
    private var lookup: DagrLiveRoiLookup? = null
    internal val roiLookupBytes: Int get() = lookup?.bytes ?: 0
    private val state = LongArray(DagrInputNative.STATE_SIZE).also {
        it[DagrInputNative.LAST_LOW] = -1L; it[DagrInputNative.START] = -1L
        it[DagrInputNative.CAPACITY] = capacity.toLong()
    }
    @Volatile var rejectedWindows = 0L; private set
    @Volatile var invalidTimestamps = 0L; private set
    @Volatile private var eventsOffered = 0L
    @Volatile private var eventsInRoi = 0L
    @Volatile private var eventsOutsideRoi = 0L
    @Volatile private var eventsOverflowed = 0L
    @Volatile private var windowsEmitted = 0L
    @Volatile private var offerNs = 0L
    @Volatile private var copyNs = 0L
    @Volatile private var emitNs = 0L
    @Volatile private var maxWindowNodes = 0
    @Volatile private var lastWindowNodes = 0

    init {
        require(capacity > 0 && capacity <= 150_000)
        require(prefixPeriodUs in 1L..WINDOW_US && WINDOW_US % prefixPeriodUs == 0L)
        require(!native || prefixPeriodUs == WINDOW_US) { "Interframe builder currently uses the Kotlin path" }
        require(!native || !roiLookup) { "ROI lookup is a Kotlin-only candidate" }
        require(!native || !deferredWindows) { "Deferred prefixes use the Kotlin builder" }
    }
    fun reset(sourceGeneration: Long) {
        generation = sourceGeneration
        unwrap.reset(sourceGeneration)
        state[DagrInputNative.LAST_LOW] = -1L
        state[DagrInputNative.LAST_UNWRAPPED] = 0L
        discardPartial()
    }
    fun discardPartial() {
        resetDeferred()
        start = -1L; count = 0; overflow = false; nextPrefixUs = prefixPeriodUs
        state[DagrInputNative.START] = -1L; state[DagrInputNative.COUNT] = 0L; state[DagrInputNative.OVERFLOW] = 0L
    }

    /** Counters are written by the input worker only; other threads read a consistent-enough snapshot. */
    fun stats() = DagrLiveWindowBuilderStats(eventsOffered, eventsInRoi, eventsOutsideRoi, eventsOverflowed,
        invalidTimestamps, windowsEmitted, rejectedWindows, offerNs, copyNs, emitNs, maxWindowNodes, lastWindowNodes)

    fun offer(xyp: IntArray, ts: IntArray, size: Int, roi: DagrLiveRoi, receivedNs: Long,
              emit: (DagrLiveWindow) -> Unit) = offer(xyp, ts, 0, size, roi, receivedNs, emit)

    /** Consumes events [offset, offset + size) of the given arrays. */
    fun offer(xyp: IntArray, ts: IntArray, offset: Int, size: Int, roi: DagrLiveRoi, receivedNs: Long,
              emit: (DagrLiveWindow) -> Unit) {
        require(offset >= 0 && size >= 0 && offset.toLong() + size <= minOf(xyp.size, ts.size))
        require(generation == roi.regions.eventGeneration)
        val begun = System.nanoTime()
        if (native) offerNative(xyp, ts, offset, size, roi, receivedNs, emit)
        else offerKotlin(xyp, ts, offset, size, roi, receivedNs, emit)
        eventsOffered += size
        offerNs += System.nanoTime() - begun
    }

    private fun emitWindow(begin: Long, nodes: Int, receivedNs: Long, emit: (DagrLiveWindow) -> Unit, cutoffUs: Long = WINDOW_US) {
        val copyBegun = System.nanoTime()
        val window = if(deferredWindows) {
            if(sealedBegin!=begin) {resetDeferred();sealedBegin=begin}
            check(nodes>=sealedNodes)
            if(nodes>sealedNodes) {
                sealedTail=DagrEventChunk.seal(sealedTail,pos,pol,sealedNodes,nodes)
                deferredLedger.seal(nodes-sealedNodes);sealedNodes=nodes
            }
            DagrLiveWindow.deferred(generation,begin,begin+cutoffUs,receivedNs,sealedTail,nodes,deferredLedger)
        } else DagrLiveWindow(generation, begin, begin + cutoffUs,
            pos.copyOf(nodes * 3), pol.copyOf(nodes), receivedNs)
        val copied = System.nanoTime()
        emit(window)
        emitNs += System.nanoTime() - copied
        copyNs += copied - copyBegun
        windowsEmitted++
        lastWindowNodes = nodes
        if (nodes > maxWindowNodes) maxWindowNodes = nodes
    }

    private fun offerKotlin(xyp: IntArray, ts: IntArray, offset: Int, size: Int, roi: DagrLiveRoi,
                            receivedNs: Long, emit: (DagrLiveWindow) -> Unit) {
        // Equal ROI values from another batch reuse the cache as well as identical objects.
        if (roiLookup && lookupRoi != roi) {
            lookup = DagrLiveRoiLookup.create(roi)
            lookupRoi = roi
        }
        val mapping = if (roiLookup) lookup else null
        var inRoi = 0L; var outsideRoi = 0L; var overflowed = 0L; var invalid = 0L
        for (i in offset until offset + size) {
            val t = unwrap.unwrapOrInvalid(ts[i], generation)
            if (t == EventTimestampUnwrapper.INVALID) {
                invalid++
                discardPartial()
                continue
            }
            if (start < 0L) start = t
            var begin = start
            // Close each prefix BEFORE adding its boundary event. Old event coordinates
            // retain the same fixed 1e6 time scale and epoch origin across all outputs.
            while (nextPrefixUs < WINDOW_US && t - begin >= nextPrefixUs) {
                if (!overflow) emitWindow(begin,count,receivedNs,emit,nextPrefixUs)
                nextPrefixUs += prefixPeriodUs
            }
            if (t - begin >= WINDOW_US) {
                if (overflow) rejectedWindows++
                else emitWindow(begin, count, receivedNs, emit)
                begin += ((t - begin) / WINDOW_US) * WINDOW_US
                start = begin; count = 0; overflow = false; nextPrefixUs = prefixPeriodUs
                resetDeferred()
            }
            val packed = xyp[i]
            val x = packed ushr 11
            val y = (packed ushr 1) and 0x3ff
            // Timestamp invalidation and the window boundary must precede this shortcut.
            // A full window is rejected only when another IN-ROI event arrives.
            if (skipOverflowMapping && count == capacity) {
                if (roi.containsEvent(x, y)) { overflow = true; overflowed++ }
                else outsideRoi++
                continue
            }
            val xy = mapping?.eventToPackedModel(x, y) ?: roi.eventToPackedModel(x, y)
            if (xy < 0) { outsideRoi++; continue }
            if (count == capacity) { overflow = true; overflowed++; continue }
            pos[3 * count] = (xy ushr 8) / 320f
            pos[3 * count + 1] = (xy and 255) / 215f
            pos[3 * count + 2] = (t - begin) / 1_000_000f
            pol[count++] = if (packed and 1 == 1) 1f else -1f
            inRoi++
        }
        eventsInRoi += inRoi; eventsOutsideRoi += outsideRoi
        eventsOverflowed += overflowed; invalidTimestamps += invalid
    }

    private fun offerNative(xyp: IntArray, ts: IntArray, offset: Int, size: Int, roi: DagrLiveRoi,
                            receivedNs: Long, emit: (DagrLiveWindow) -> Unit) {
        val box = roi.regions.event
        state[DagrInputNative.IN_ROI] = 0L; state[DagrInputNative.OUTSIDE_ROI] = 0L; state[DagrInputNative.OVERFLOWED] = 0L
        var invalid = 0L
        var i = offset
        val end = offset + size
        while (i < end) {
            val stop = DagrInputNative.advance(xyp, ts, i, end, box.x1, box.y1, box.x2, box.y2,
                roi.eventRotation, state, pos, pol)
            when (state[DagrInputNative.STATUS]) {
                DagrInputNative.STATUS_DONE -> { check(stop == end); i = end }
                DagrInputNative.STATUS_BOUNDARY -> {
                    // The event at `stop` belongs to a later window; the open window is complete.
                    check(stop in i until end)
                    if (state[DagrInputNative.OVERFLOW] != 0L) rejectedWindows++
                    else emitWindow(state[DagrInputNative.START], state[DagrInputNative.COUNT].toInt(), receivedNs, emit)
                    state[DagrInputNative.START] = state[DagrInputNative.NEXT_START]
                    state[DagrInputNative.COUNT] = 0L; state[DagrInputNative.OVERFLOW] = 0L
                    i = stop
                }
                DagrInputNative.STATUS_INVALID -> {
                    check(stop in i until end)
                    invalid++
                    discardPartial()
                    i = stop + 1
                }
                else -> error("Unknown DAGr input status ${state[DagrInputNative.STATUS]}")
            }
        }
        eventsInRoi += state[DagrInputNative.IN_ROI]; eventsOutsideRoi += state[DagrInputNative.OUTSIDE_ROI]
        eventsOverflowed += state[DagrInputNative.OVERFLOWED]; invalidTimestamps += invalid
    }
    companion object { const val WINDOW_US = 50_000L }
}
