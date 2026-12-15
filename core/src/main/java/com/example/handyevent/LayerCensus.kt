package com.example.handyevent

import java.io.File

/**
 * Where each layer takes its events over a whole recording: events per layer id per time bin, from one assignment pass
 * from the top of the RAW with the [LayerAssigner] the playback runs. The pass starts cold at the first event, as a
 * playback from the top does, so stateful rules (BAF, MLPF, motion fields) give the ids [PlaybackEngine.SliceTap] sees
 * when the recording plays through; with an [MlpfLogitCache] the MLPF verdicts are read off it, the same verdicts.
 *
 * Layer ids depend on the enabled rules alone (visibility only decides what the B view drops), so a census holds while
 * layers are shown, hidden, renamed or recoloured; [countsFor] tells whether a set still has the same rules.
 *
 * The bins lie on the [Evt3EventHistogram] tick grid ([binUs] a whole number of ticks, from the first index label),
 * so a lane's counts and the event-rate strip line up. While [run] goes the bins fill from the start; [coveredUs]
 * says up to where they are final, and readers on other threads may draw them meanwhile (a racy read of a count only
 * shows it one update late).
 */
class LayerCensus(
    private val set: LayerSet,
    /** Decoder time (µs) at which bin 0 starts. */
    val startUs: Long,
    val binUs: Long,
    val binCount: Int
) {
    init {
        require(binUs > 0 && binCount >= 0) { "bins must be positive" }
    }

    /** The enabled rules the counts are for, in order (the order decides which rule wins). */
    val rules: List<LayerRule> = set.rules.filter { it.enabled }

    private val maxId = rules.maxOfOrNull { it.layerId }?.coerceAtLeast(0) ?: 0

    /** Counts per id (index = layer id, 0 = no rule); null for ids no rule assigns. */
    private val perId: Array<IntArray?> = arrayOfNulls<IntArray>(maxId + 1).also { a ->
        a[0] = IntArray(binCount)
        for (r in rules) if (r.layerId >= 0 && a[r.layerId] == null) a[r.layerId] = IntArray(binCount)
    }
    private val totals = LongArray(maxId + 1)

    /** Decoder time up to which the bins are final: [startUs] before the pass, [endUs] once it is [complete]. */
    @Volatile var coveredUs: Long = startUs
        private set

    @Volatile var complete: Boolean = false
        private set

    /** Events the pass has counted so far. */
    @Volatile var counted: Long = 0L
        private set

    val endUs: Long get() = startUs + binCount * binUs

    /** True when [other] assigns the same ids: the same enabled rules in the same order. */
    fun countsFor(other: LayerSet): Boolean = other.baseEventTsUs == set.baseEventTsUs && other.rules.filter { it.enabled } == rules

    /** The ids that can receive events: 0 and every rule's layer. */
    fun layerIds(): List<Int> = perId.indices.filter { perId[it] != null }

    /** The live counts of [layerId] per bin (do not write), or null when no rule assigns it. */
    fun counts(layerId: Int): IntArray? = perId.getOrNull(layerId)

    /** Events counted for [layerId] so far. */
    fun total(layerId: Int): Long = if (layerId in totals.indices) totals[layerId] else 0L

    /** Fraction of the recording the pass has covered, 0..1. */
    val progress: Float get() = if (complete) 1f else ((coveredUs - startUs).toDouble() / maxOf(1L, endUs - startUs)).toFloat().coerceIn(0f, 1f)

    /**
     * Runs the pass over [raw] (decoded span by span on the common pool, as the playback does) and fills the bins; the
     * assigner judges large slices on [parallelism] threads. False when [isCancelled] stopped it; true when the whole
     * recording was counted ([complete]). Call once.
     */
    fun run(
        raw: File,
        index: Evt3TimeIndex,
        geometry: SensorGeometry,
        cache: MlpfLogitCache? = null,
        parallelism: Int = LayerAssigner.DEFAULT_PARALLELISM,
        isCancelled: () -> Boolean = { false }
    ): Boolean {
        check(!complete && counted == 0L) { "a census runs once" }
        val assigner = LayerAssigner(set, geometry.width, geometry.height, parallelism, mlpfFromCache = cache != null)
        assigner.reset()
        var ids = IntArray(1 shl 16)
        var logitBuf = ShortArray(if (cache != null) 1 shl 16 else 0)
        val sink = LayerAssigner.Sink { _, ts, got, offset, count -> tally(ts, got, offset, count) }
        Evt3ParallelDecoder(raw, index, DECODE_LOOKAHEAD).open(Long.MIN_VALUE).use { session ->
            while (session.next()) {
                if (isCancelled()) return false
                val count = session.count
                if (count == 0) continue
                val logits = if (cache == null) null else {
                    if (logitBuf.size < count) logitBuf = ShortArray(maxOf(count, logitBuf.size * 2))
                    cache.read(cache.ordinalOf(session.entry), count, logitBuf, 0)
                    logitBuf
                }
                if (assigner.isWindowStateful) {
                    // Motion fields judge whole windows: events come back a window late, through the sink.
                    assigner.offer(session.xyp, session.ts, 0, count, sink, logits)
                } else {
                    if (ids.size < count) ids = IntArray(maxOf(count, ids.size * 2))
                    assigner.assign(session.xyp, session.ts, 0, count, ids, logits)
                    tally(session.ts, ids, 0, count)
                }
            }
            if (assigner.isWindowStateful) assigner.flush(sink)
        }
        if (isCancelled()) return false
        coveredUs = endUs
        complete = true
        return true
    }

    private var lastTs = Long.MIN_VALUE

    private fun tally(ts: IntArray, ids: IntArray, offset: Int, count: Int) {
        val end = offset + count
        for (i in offset until end) {
            // The decoder's timestamps are Ints and wrap after 2^31 us (~35.8 min); the difference to the newest one
            // so far, taken in Int arithmetic, carries the time on in Long like the index labels the bins come from.
            val raw = ts[i]
            val t = if (lastTs == Long.MIN_VALUE) raw.toLong() else lastTs + (raw - lastTs.toInt()).toLong()
            val id = ids[i]
            val counts = if (id in perId.indices) perId[id] else null
            if (counts != null) {
                val bin = ((t - startUs) / binUs).toInt()
                if (bin in counts.indices) counts[bin]++
                totals[id]++
            }
            if (t > lastTs) lastTs = t
        }
        counted += count
        // Bins before the newest event's are final (events arrive in stream order, within a slice's jitter).
        coveredUs = startUs + ((lastTs - startUs) / binUs) * binUs
    }

    companion object {
        /** At most this many bins: a census of a long recording stays a few hundred kB per layer. */
        const val MAX_BINS = 8_192
        private const val DECODE_LOOKAHEAD = 4

        /**
         * The census bins for [index]: from the first label's tick, [Evt3EventHistogram.TICK_US] wide or the smallest
         * whole number of ticks that keeps them at most [MAX_BINS].
         */
        fun forIndex(set: LayerSet, index: Evt3TimeIndex): LayerCensus {
            if (index.entryCount == 0) return LayerCensus(set, 0L, Evt3EventHistogram.TICK_US, 0)
            val tick = Evt3EventHistogram.TICK_US
            val firstTick = Math.floorDiv(index.labelAt(0), tick)
            val lastTick = Math.floorDiv(maxOf(index.lastEventUs, index.labelAt(index.entryCount - 1)), tick)
            val ticks = lastTick - firstTick + 1
            val perBin = (ticks + MAX_BINS - 1) / MAX_BINS
            val bins = ((ticks + perBin - 1) / perBin).toInt()
            return LayerCensus(set, firstTick * tick, perBin * tick, bins)
        }
    }
}
