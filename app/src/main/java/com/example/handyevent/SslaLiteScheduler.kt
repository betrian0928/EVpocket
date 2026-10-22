package com.example.handyevent

import java.util.Arrays
import kotlin.math.ceil
import kotlin.math.ln

/** Fixed-shape geometry and per-deadline budget for the SSLA-inspired reference path. */
data class SslaLiteConfig(
    val sensorWidth: Int = 1280,
    val sensorHeight: Int = 720,
    val tileSize: Int = 16,
    val microBatchUs: Long = 1_000L,
    val topK: Int = 64,
    val deadlineUs: Long = microBatchUs,
    /**
     * Dispatch trigger. Zero keeps the periodic sensor-time trigger: a dispatch fires when
     * an event crosses the next microBatchUs boundary. A positive value makes dispatch
     * event-driven instead -- fire as soon as this many tiles are dirty -- which is what
     * makes the inference asynchronous rather than frame-like. Arrival stays periodic
     * either way, so the schema-v4 event/batch production gates are unaffected.
     */
    val asyncTriggerTiles: Int = 0,
    /** Latency backstop for the event-driven trigger: fire anyway once the oldest pending
     *  event is this old in sensor time, so sparse regions cannot starve. */
    val asyncMaxAgeUs: Long = microBatchUs,
    /** One-microsecond cumulative latency bins, plus one overflow bin. */
    val latencyHistogramMaxUs: Int = 100_000
) {
    val tilesX: Int = tileExtent(sensorWidth, tileSize, "sensorWidth")
    val tilesY: Int = tileExtent(sensorHeight, tileSize, "sensorHeight")
    val tileCount: Int = Math.multiplyExact(tilesX, tilesY)

    init {
        require(sensorWidth > 0 && sensorHeight > 0) { "Sensor geometry must be positive" }
        require(tileSize > 0) { "tileSize must be positive" }
        require(sensorWidth <= MAX_PACKED_SENSOR_WIDTH && sensorHeight <= MAX_PACKED_SENSOR_HEIGHT) {
            "Sensor geometry exceeds the packed x/y event representation"
        }
        require(microBatchUs > 0L) { "microBatchUs must be positive" }
        require(deadlineUs > 0L) { "deadlineUs must be positive" }
        require(topK > 0 && topK <= tileCount) { "topK must be in 1..tileCount" }
        require(asyncTriggerTiles in 0..tileCount) { "asyncTriggerTiles must be in 0..tileCount" }
        require(asyncMaxAgeUs > 0L) { "asyncMaxAgeUs must be positive" }
        require(latencyHistogramMaxUs > 0) { "latencyHistogramMaxUs must be positive" }
        require(tileCount <= Int.MAX_VALUE / MAX_ACTIVE_TILES_PER_SEED) {
            "Tile geometry is too large"
        }
    }

    companion object {
        const val MAX_ACTIVE_TILES_PER_SEED = 9
        private const val MAX_PACKED_SENSOR_WIDTH = 1 shl 21
        private const val MAX_PACKED_SENSOR_HEIGHT = 1 shl 10

        private fun tileExtent(extent: Int, tileSize: Int, label: String): Int {
            require(extent > 0) { "$label must be positive" }
            require(tileSize > 0) { "tileSize must be positive" }
            return 1 + (extent - 1) / tileSize
        }
    }
}

/**
 * One deadline's bounded native-backend input.
 *
 * [features] is active-tile-major and has [FEATURE_COUNT] values per tile:
 * log(1 + event count), mean polarity, local centroid x/y in [0, 1], and the
 * event-source-to-active-tile relative dx/dy in [-1, 1]. Overlapping one-hop
 * neighborhoods are merged by event-count-weighted sums in seed order.
 *
 * Arrays are owned by this descriptor. Backends must treat them as read-only.
 */
data class SslaLiteDispatchDescriptor(
    val sequence: Long,
    val windowStartUs: Long,
    val windowEndUs: Long,
    val seedTileIndices: IntArray,
    val activeTileIndices: IntArray,
    val features: FloatArray,
    val sourceEventCounts: LongArray
) {
    init {
        require(sequence >= 0L)
        require(windowEndUs > windowStartUs)
        require(features.size == activeTileIndices.size * FEATURE_COUNT)
        require(sourceEventCounts.size == activeTileIndices.size)
        require(seedTileIndices.isNotEmpty())
        require(activeTileIndices.size <= seedTileIndices.size * SslaLiteConfig.MAX_ACTIVE_TILES_PER_SEED)
        require(seedTileIndices.all { it >= 0 }) { "Seed tile indices must be non-negative" }
        require(activeTileIndices.all { it >= 0 }) { "Active tile indices must be non-negative" }
        for (index in 1 until activeTileIndices.size) {
            require(activeTileIndices[index - 1] < activeTileIndices[index]) {
                "Active tile indices must be strictly increasing and unique"
            }
        }
    }

    val seedCount: Int get() = seedTileIndices.size
    val activeCount: Int get() = activeTileIndices.size

    fun feature(activeIndex: Int, featureIndex: Int): Float {
        require(activeIndex in activeTileIndices.indices)
        require(featureIndex in 0 until FEATURE_COUNT)
        return features[activeIndex * FEATURE_COUNT + featureIndex]
    }

    companion object {
        const val FEATURE_COUNT = 6
    }
}

/** Result returned by either the CPU reference implementation or a real device backend. */
data class SslaLiteBackendResult(
    val success: Boolean,
    val backendName: String,
    /** Active-tile-major objectness, dx, dy, log-width, and log-height. */
    val headOutputs: FloatArray = FloatArray(0),
    /** Optional device-reported GPU execution time; host wall time is measured separately. */
    val gpuNanos: Long? = null,
    val errorMessage: String? = null
) {
    init {
        require(backendName.isNotBlank())
        require(gpuNanos == null || gpuNanos >= 0L)
    }

    companion object {
        const val HEAD_OUTPUT_COUNT = 5

        fun success(
            backendName: String,
            activeTileCount: Int,
            headOutputs: FloatArray = FloatArray(activeTileCount * HEAD_OUTPUT_COUNT),
            gpuNanos: Long? = null
        ): SslaLiteBackendResult {
            require(activeTileCount >= 0)
            require(headOutputs.size == activeTileCount * HEAD_OUTPUT_COUNT)
            return SslaLiteBackendResult(
                success = true,
                backendName = backendName,
                headOutputs = headOutputs,
                gpuNanos = gpuNanos
            )
        }

        fun failure(backendName: String, errorMessage: String): SslaLiteBackendResult =
            SslaLiteBackendResult(
                success = false,
                backendName = backendName,
                errorMessage = errorMessage
            )
    }
}

/** Stateful backend contract. Implementations update persistent state only for active tiles. */
interface SslaLiteBackend {
    val name: String

    /** True when [beginExecute]/[finishExecute] provide a submit-now, await-later path. */
    val supportsDeferredExecution: Boolean get() = false

    fun execute(descriptor: SslaLiteDispatchDescriptor): SslaLiteBackendResult

    /** Submits without waiting. Only valid when [supportsDeferredExecution]. */
    fun beginExecute(descriptor: SslaLiteDispatchDescriptor) {
        throw UnsupportedOperationException("backend has no deferred execution path")
    }

    /** Completes the submission started by [beginExecute]. */
    fun finishExecute(): SslaLiteBackendResult {
        throw UnsupportedOperationException("backend has no deferred execution path")
    }

    fun reset()
}

data class SslaLiteDispatchResult(
    val descriptor: SslaLiteDispatchDescriptor,
    val backendResult: SslaLiteBackendResult,
    val hostNanos: Long,
    /** Source events retired from selected seed tiles by this successful dispatch. */
    val committedSeedEvents: Long,
    /** Oldest source-event timestamp among the seed tiles selected for this dispatch. */
    val oldestSelectedEventTimestampUs: Long,
    val pendingDirtyTilesAfter: Int,
    val pendingEventsAfter: Long
)

data class SslaLiteMetrics(
    val inputEvents: Long = 0L,
    val invalidCoordinateEvents: Long = 0L,
    /** Valid source events retired by successful backend dispatches. */
    val committedEvents: Long = 0L,
    val dispatches: Long = 0L,
    val failedDispatches: Long = 0L,
    val seedTiles: Long = 0L,
    val activeTiles: Long = 0L,
    val pendingDirtyTiles: Int = 0,
    val pendingEvents: Long = 0L,
    val maxBacklogTiles: Int = 0,
    val maxBacklogEvents: Long = 0L,
    val maxBacklogAgeUs: Long = 0L,
    val totalHostNanos: Long = 0L,
    val totalGpuNanos: Long = 0L,
    // Phase breakdown of totalHostNanos. Without it, "the scheduler costs N ms" is not
    // actionable: the fix for a sort-bound path is not the fix for an upload-bound one.
    // Whatever these four do not account for is validation and state commit.
    val totalSelectNanos: Long = 0L,
    val totalExpandNanos: Long = 0L,
    val totalSortNanos: Long = 0L,
    val totalFeatureNanos: Long = 0L,
    /** Split of totalFeatureNanos: descriptor array allocation vs the per-active-tile loop. */
    val totalFeatureAllocNanos: Long = 0L,
    val totalFeatureLoopNanos: Long = 0L,
    val totalBackendNanos: Long = 0L,
    /** Number of dispatches for which the backend supplied a valid GPU timestamp delta. */
    val gpuTimingSamples: Long = 0L,
    val p50HostNanos: Long = 0L,
    val p95HostNanos: Long = 0L,
    val p99HostNanos: Long = 0L,
    val deadlineMisses: Long = 0L,
    /** This scheduler never discards overload: unselected work remains explicit backlog. */
    val droppedEvents: Long = 0L,
    /** Failed backend submissions remain dirty and are retried at a later deadline. */
    val droppedBatches: Long = 0L
)

/** Exact dispatch-shape distribution; tile counts use one integer bin per possible count. */
data class SslaLiteDispatchShapeMetrics(
    val observations: Long = 0L,
    val p50SeedTiles: Int = 0,
    val p95SeedTiles: Int = 0,
    val p99SeedTiles: Int = 0,
    val maxSeedTiles: Int = 0,
    val p50ActiveTiles: Int = 0,
    val p95ActiveTiles: Int = 0,
    val p99ActiveTiles: Int = 0,
    val maxActiveTiles: Int = 0
)

/**
 * Ordered fixed-state scheduler for a phone-native SSLA-like feasibility baseline.
 *
 * Calls are synchronous and serialized. Events in the same tile and micro-batch are
 * coalesced. At a deadline, exactly min(topK, dirty tiles) seed tiles are selected by
 * descending event count and then ascending tile index. Only a successful backend
 * result commits those seeds; every other dirty tile remains visible as backlog.
 */
class SslaLiteScheduler(
    val config: SslaLiteConfig = SslaLiteConfig(),
    private val backend: SslaLiteBackend,
    private val nanoTime: () -> Long = System::nanoTime,
    /**
     * Collects the per-phase breakdown of host time. Off by default: it costs extra clock
     * reads, and making it unconditional would force every test that drives the injected
     * clock to encode how many times this class happens to read it.
     */
    private val phaseTiming: Boolean = false,
    /**
     * Re-checks every head value for finiteness after the backend already checked its own
     * output. That is a second full scalar pass over activeCount*HEAD_OUTPUT_COUNT floats on
     * every dispatch, so a throughput run may switch it off under the same declared policy
     * as the backend's own checks. The O(1) size check is never skipped.
     */
    private val strictOutputValidation: Boolean = true
) {
    private val eventCounts = LongArray(config.tileCount)
    private val polaritySums = LongArray(config.tileCount)
    private val localXSums = LongArray(config.tileCount)
    private val localYSums = LongArray(config.tileCount)
    private val oldestEventTimestampsUs = LongArray(config.tileCount) { NO_WINDOW }
    private val dirty = BooleanArray(config.tileCount)
    // Dense dirty indexing avoids scanning all 3,600 tiles at every deadline when the learned
    // gate leaves only a small support. Removal is O(1) by swapping the last dense entry.
    private val dirtyTileIndices = IntArray(config.tileCount)
    private val dirtyTilePositions = IntArray(config.tileCount) { NO_DIRTY_POSITION }
    private val xTileLookup = IntArray(config.sensorWidth) { it / config.tileSize }
    private val yTileLookup = IntArray(config.sensorHeight) { it / config.tileSize }
    private val xLocalLookup = IntArray(config.sensorWidth) { it % config.tileSize }
    private val yLocalLookup = IntArray(config.sensorHeight) { it % config.tileSize }
    private val selectionHeap = IntArray(config.topK)
    /**
     * Capacity bound for one dispatch's active set. This used to back an IntArray that
     * collected touched tiles for sorting and for clearing the first-touch marks; the
     * bitmap emit needs neither, so only the bound survives.
     */
    private val maxActiveTilesPerDispatch = minOf(
        config.tileCount,
        Math.multiplyExact(config.topK, SslaLiteConfig.MAX_ACTIVE_TILES_PER_SEED)
    )
    // Reused feature-building scratch. Only touched active entries are initialized and cleared;
    // this keeps sparse descriptor construction proportional to the selected support instead of
    // filling seven full-frame arrays on every deadline.
    /**
     * First-touch marker for the merged accumulators, as a bitmap rather than a byte per
     * tile. Tile ids are bounded by tileCount, so scanning the words in order yields the
     * active set already sorted -- that replaces an O(activeCount log activeCount) sort of
     * ~35k ints with an O(tileCount/64) word scan, and clearing becomes one 11 KB fill
     * instead of one store per active tile.
     */
    private val mergedActiveBits = LongArray((config.tileCount + 63) ushr 6)
    /**
     * Per-tile merge accumulators, interleaved. Six separate tileCount-sized arrays meant
     * six cache lines scattered across 4.3 MB for every active tile, in both the expand
     * scatter-write and the feature sequential read. Interleaved, one tile's integer pair
     * is 16 bytes and its double quad is 32, so a tile costs two lines instead of six.
     * Types are kept as-is: counts stay Long, sums stay Double, so this is exact.
     */
    private val mergedCounts = LongArray(Math.multiplyExact(config.tileCount, COUNT_STRIDE))
    private val mergedSums = DoubleArray(Math.multiplyExact(config.tileCount, SUM_STRIDE))
    /**
     * ln(1 + n) for the small merged event counts that dominate. A 5 ms window at 1 MEv/s
     * puts on the order of one event on most active tiles, so nearly every lookup hits.
     * The table stores the same ln() results, so features stay bit-identical to computing
     * it inline -- this trades a transcendental for a 16 KB load, not accuracy.
     */
    private val lnPlusOneTable = FloatArray(LN_TABLE_SIZE) { ln(1.0 + it.toDouble()).toFloat() }
    private val latencyHistogram = LongArray(config.latencyHistogramMaxUs + 2)
    private val seedTileCountHistogram = LongArray(config.tileCount + 1)
    private val activeTileCountHistogram = LongArray(config.tileCount + 1)
    private val timestampUnwrapper = IntTimestampUnwrapper()

    private var totalSelectNanos = 0L
    private var totalExpandNanos = 0L
    private var totalSortNanos = 0L
    private var totalFeatureNanos = 0L
    private var totalFeatureAllocNanos = 0L
    private var totalFeatureLoopNanos = 0L
    private var totalBackendNanos = 0L
    private var dirtyTileCount = 0
    private var dirtyEventCount = 0L
    private var maxBacklogTiles = 0
    private var maxBacklogEvents = 0L
    private var maxBacklogAgeUs = 0L
    private var openWindowStartUs = NO_WINDOW
    /** Sensor time of the oldest event still pending, or NO_WINDOW when nothing is dirty. */
    private var oldestDirtyEventUs = NO_WINDOW

    /**
     * The dispatch submitted to a deferred backend and not yet completed. Its seeds were
     * cleared optimistically at submission; the GPU runs it while the worker aggregates the
     * next window's events, so the fence wait at harvest is usually already satisfied.
     */
    private class InFlightDispatch(
        val descriptor: SslaLiteDispatchDescriptor,
        val selectedSeedEvents: Long,
        val oldestSelectedEventTimestampUs: Long,
        val submitNanos: Long,
        val pendingDirtyTilesAfter: Int,
        val pendingEventsAfter: Long
    )

    private var inFlightDispatch: InFlightDispatch? = null
    private var lastUnwrappedTimestampUs = NO_WINDOW
    private var nextSequence = 0L

    private var inputEvents = 0L
    private var invalidCoordinateEvents = 0L
    private var committedEvents = 0L
    private var dispatches = 0L
    private var failedDispatches = 0L
    private var seedTiles = 0L
    private var activeTiles = 0L
    private var totalHostNanos = 0L
    private var totalGpuNanos = 0L
    private var gpuTimingSamples = 0L
    private var latencyObservations = 0L
    private var deadlineMisses = 0L

    /**
     * Offers events in causal array order and returns every deadline crossed by this call.
     * The current partial micro-batch stays open across calls until crossed or [flush]ed.
     */
    @Synchronized
    fun offer(
        packedXyp: IntArray,
        timestampsUs: IntArray,
        count: Int,
        offset: Int = 0
    ): List<SslaLiteDispatchResult> {
        require(offset >= 0 && count >= 0)
        require(offset.toLong() + count <= minOf(packedXyp.size, timestampsUs.size).toLong())
        if (count == 0) return emptyList()

        var results: MutableList<SslaLiteDispatchResult>? = null
        val end = offset + count
        for (index in offset until end) {
            val timestampUs = timestampUnwrapper.unwrap(timestampsUs[index])
            lastUnwrappedTimestampUs = timestampUs
            inputEvents++

            if (openWindowStartUs == NO_WINDOW) {
                openWindowStartUs = alignWindowStart(timestampUs)
            } else if (config.asyncTriggerTiles > 0) {
                // Event-driven: the window closes when enough tiles are dirty, or when the
                // oldest pending event reaches the age backstop. Checked before the current
                // event is aggregated so the closed window never contains it.
                while (
                    dirtyTileCount >= config.asyncTriggerTiles ||
                    (
                        oldestDirtyEventUs != NO_WINDOW &&
                            timestampUs - oldestDirtyEventUs >= config.asyncMaxAgeUs
                        )
                ) {
                    val windowEndUs = maxOf(timestampUs, openWindowStartUs + 1L)
                    if (results == null) results = ArrayList()
                    if (!dispatchWindowEventDriven(windowEndUs, results!!)) break
                }
            } else {
                while (timestampUs >= openWindowStartUs + config.microBatchUs) {
                    val dispatched = dispatchOpenWindow()
                    if (dispatched != null) {
                        if (results == null) results = ArrayList()
                        results!!.add(dispatched)
                    }
                    if (dispatched?.backendResult?.success == false) {
                        // Preserve the failed work but do not auto-retry it for every skipped
                        // sensor deadline. The experiment runner decides whether to stop.
                        openWindowStartUs = alignWindowStart(timestampUs)
                        break
                    }
                    openWindowStartUs += config.microBatchUs
                    if (dirtyTileCount == 0 &&
                        timestampUs >= openWindowStartUs + config.microBatchUs
                    ) {
                        // Empty sensor-time gaps are advanced in O(1). If debt exists, each
                        // crossed deadline above still receives its own strict top-K budget.
                        openWindowStartUs = alignWindowStart(timestampUs)
                        break
                    }
                }
            }

            val packed = packedXyp[index]
            val x = packed ushr 11
            val y = (packed ushr 1) and 0x03FF
            if (x !in 0 until config.sensorWidth || y !in 0 until config.sensorHeight) {
                invalidCoordinateEvents++
                continue
            }
            aggregateEvent(x, y, packed and 1, timestampUs)
        }
        return results ?: emptyList()
    }

    /**
     * Bulk ingestion for the shared-pyramid front end: per-tile aggregates instead of raw
     * events, already unwrapped to 64-bit sensor time. Aggregating each event once at the
     * finest scale and reducing upward is what keeps a four-scale deployment at ~0.17 us
     * per event instead of four times that; this entry point is how the coarser scales
     * receive their share. Trigger semantics are the event-driven path's, evaluated once
     * after the whole batch is merged.
     */
    @Synchronized
    fun offerTileAggregates(
        tileIndices: IntArray,
        counts: LongArray,
        polaritySums: LongArray,
        localXSums: LongArray,
        localYSums: LongArray,
        minTimestampsUs: LongArray,
        rowCount: Int,
        batchEndTimestampUs: Long
    ): List<SslaLiteDispatchResult> {
        require(rowCount >= 0 && rowCount <= tileIndices.size)
        if (rowCount == 0) return emptyList()

        var batchOldest = Long.MAX_VALUE
        for (row in 0 until rowCount) {
            val tileIndex = tileIndices[row]
            require(tileIndex in 0 until config.tileCount) { "tile $tileIndex out of range" }
            val added = counts[row]
            require(added > 0L) { "aggregate rows must carry at least one event" }
            val timestampUs = minTimestampsUs[row]
            batchOldest = minOf(batchOldest, timestampUs)
            if (!dirty[tileIndex]) {
                dirty[tileIndex] = true
                oldestEventTimestampsUs[tileIndex] = timestampUs
                dirtyTileIndices[dirtyTileCount] = tileIndex
                dirtyTilePositions[tileIndex] = dirtyTileCount
                if (oldestDirtyEventUs == NO_WINDOW) oldestDirtyEventUs = timestampUs
                dirtyTileCount++
                maxBacklogTiles = maxOf(maxBacklogTiles, dirtyTileCount)
            } else {
                oldestEventTimestampsUs[tileIndex] =
                    minOf(oldestEventTimestampsUs[tileIndex], timestampUs)
                oldestDirtyEventUs = minOf(oldestDirtyEventUs, timestampUs)
            }
            eventCounts[tileIndex] += added
            this.polaritySums[tileIndex] += polaritySums[row]
            this.localXSums[tileIndex] += localXSums[row]
            this.localYSums[tileIndex] += localYSums[row]
            dirtyEventCount += added
            inputEvents += added
            maxBacklogEvents = maxOf(maxBacklogEvents, dirtyEventCount)
        }
        lastUnwrappedTimestampUs = maxOf(lastUnwrappedTimestampUs, batchEndTimestampUs)
        if (openWindowStartUs == NO_WINDOW) {
            openWindowStartUs = alignWindowStart(batchOldest)
        }

        var results: MutableList<SslaLiteDispatchResult>? = null
        if (config.asyncTriggerTiles > 0) {
            while (
                dirtyTileCount >= config.asyncTriggerTiles ||
                (
                    oldestDirtyEventUs != NO_WINDOW &&
                        batchEndTimestampUs - oldestDirtyEventUs >= config.asyncMaxAgeUs
                    )
            ) {
                val windowEndUs = maxOf(batchEndTimestampUs, openWindowStartUs + 1L)
                if (results == null) results = ArrayList()
                if (!dispatchWindowEventDriven(windowEndUs, results!!)) break
            }
        }
        return results ?: emptyList()
    }

    /** Dispatches one partial deadline. Repeated calls do not silently drain top-K backlog. */
    @Synchronized
    fun flush(): SslaLiteDispatchResult? {
        harvestInFlight()?.let { return it }
        if (openWindowStartUs == NO_WINDOW) return null
        val result = dispatchOpenWindow()
        openWindowStartUs = NO_WINDOW
        oldestDirtyEventUs = NO_WINDOW
        return result
    }

    /**
     * Explicitly services retained debt at end-of-stream. This is separate from [flush] so a
     * caller cannot accidentally hide overload by draining more than one budget per deadline.
     * A backend failure stops the drain with all failed seed data still pending.
     */
    @Synchronized
    fun drainBacklog(maxDeadlines: Int = config.tileCount): List<SslaLiteDispatchResult> {
        require(maxDeadlines > 0) { "maxDeadlines must be positive" }
        val deferredTail = harvestInFlight()
        if (dirtyTileCount == 0) {
            openWindowStartUs = NO_WINDOW
            return listOfNotNull(deferredTail)
        }
        if (openWindowStartUs == NO_WINDOW) {
            openWindowStartUs = alignWindowStart(lastUnwrappedTimestampUs.coerceAtLeast(0L))
        }
        val results = ArrayList<SslaLiteDispatchResult>()
        deferredTail?.let(results::add)
        while (dirtyTileCount > 0 && results.size < maxDeadlines) {
            val result = dispatchOpenWindow() ?: break
            results += result
            if (!result.backendResult.success) break
            openWindowStartUs += config.microBatchUs
        }
        if (dirtyTileCount == 0) openWindowStartUs = NO_WINDOW
        return results
    }

    @Synchronized
    fun metricsSnapshot(): SslaLiteMetrics {
        val latency = latencyPercentiles()
        return SslaLiteMetrics(
            inputEvents = inputEvents,
            invalidCoordinateEvents = invalidCoordinateEvents,
            committedEvents = committedEvents,
            dispatches = dispatches,
            failedDispatches = failedDispatches,
            seedTiles = seedTiles,
            activeTiles = activeTiles,
            pendingDirtyTiles = dirtyTileCount,
            pendingEvents = dirtyEventCount,
            maxBacklogTiles = maxBacklogTiles,
            maxBacklogEvents = maxBacklogEvents,
            maxBacklogAgeUs = maxBacklogAgeUs,
            totalHostNanos = totalHostNanos,
            totalGpuNanos = totalGpuNanos,
            totalSelectNanos = totalSelectNanos,
            totalExpandNanos = totalExpandNanos,
            totalSortNanos = totalSortNanos,
            totalFeatureNanos = totalFeatureNanos,
            totalFeatureAllocNanos = totalFeatureAllocNanos,
            totalFeatureLoopNanos = totalFeatureLoopNanos,
            totalBackendNanos = totalBackendNanos,
            gpuTimingSamples = gpuTimingSamples,
            p50HostNanos = latency.p50Nanos,
            p95HostNanos = latency.p95Nanos,
            p99HostNanos = latency.p99Nanos,
            deadlineMisses = deadlineMisses,
            droppedEvents = 0L,
            droppedBatches = 0L
        )
    }

    /** O(1) worker-side debt read; full percentile snapshots are intentionally reporter-rate. */
    @Synchronized
    fun pendingEventsSnapshot(): Long = dirtyEventCount

    @Synchronized
    fun dispatchShapeSnapshot(): SslaLiteDispatchShapeMetrics =
        SslaLiteDispatchShapeMetrics(
            observations = dispatches,
            p50SeedTiles = shapePercentile(seedTileCountHistogram, 0.50),
            p95SeedTiles = shapePercentile(seedTileCountHistogram, 0.95),
            p99SeedTiles = shapePercentile(seedTileCountHistogram, 0.99),
            maxSeedTiles = shapeMaximum(seedTileCountHistogram),
            p50ActiveTiles = shapePercentile(activeTileCountHistogram, 0.50),
            p95ActiveTiles = shapePercentile(activeTileCountHistogram, 0.95),
            p99ActiveTiles = shapePercentile(activeTileCountHistogram, 0.99),
            maxActiveTiles = shapeMaximum(activeTileCountHistogram)
        )

    /** Clears scheduler metrics, pending features, timestamp epoch, and backend state. */
    @Synchronized
    fun reset() {
        eventCounts.fill(0L)
        polaritySums.fill(0L)
        localXSums.fill(0L)
        localYSums.fill(0L)
        oldestEventTimestampsUs.fill(NO_WINDOW)
        dirty.fill(false)
        dirtyTilePositions.fill(NO_DIRTY_POSITION)
        clearFeatureScratch()
        latencyHistogram.fill(0L)
        seedTileCountHistogram.fill(0L)
        activeTileCountHistogram.fill(0L)
        timestampUnwrapper.reset()
        backend.reset()

        dirtyTileCount = 0
        dirtyEventCount = 0L
        maxBacklogTiles = 0
        maxBacklogEvents = 0L
        maxBacklogAgeUs = 0L
        inFlightDispatch = null
        openWindowStartUs = NO_WINDOW
        oldestDirtyEventUs = NO_WINDOW
        lastUnwrappedTimestampUs = NO_WINDOW
        nextSequence = 0L
        inputEvents = 0L
        invalidCoordinateEvents = 0L
        committedEvents = 0L
        dispatches = 0L
        failedDispatches = 0L
        seedTiles = 0L
        activeTiles = 0L
        totalHostNanos = 0L
        // reset() zeroed the total but not its breakdown, so after a reset the phase sums
        // no longer added up to it. Clear them together or the split silently drifts.
        totalSelectNanos = 0L
        totalExpandNanos = 0L
        totalSortNanos = 0L
        totalFeatureNanos = 0L
        totalFeatureAllocNanos = 0L
        totalFeatureLoopNanos = 0L
        totalBackendNanos = 0L
        totalGpuNanos = 0L
        gpuTimingSamples = 0L
        latencyObservations = 0L
        deadlineMisses = 0L
    }

    private fun aggregateEvent(x: Int, y: Int, polarityBit: Int, timestampUs: Long) {
        val tileX = xTileLookup[x]
        val tileY = yTileLookup[y]
        val tileIndex = tileY * config.tilesX + tileX
        if (!dirty[tileIndex]) {
            dirty[tileIndex] = true
            oldestEventTimestampsUs[tileIndex] = timestampUs
            dirtyTileIndices[dirtyTileCount] = tileIndex
            dirtyTilePositions[tileIndex] = dirtyTileCount
            if (oldestDirtyEventUs == NO_WINDOW) oldestDirtyEventUs = timestampUs
            dirtyTileCount++
            maxBacklogTiles = maxOf(maxBacklogTiles, dirtyTileCount)
        }
        eventCounts[tileIndex]++
        polaritySums[tileIndex] += if (polarityBit == 1) 1L else -1L
        localXSums[tileIndex] += xLocalLookup[x].toLong()
        localYSums[tileIndex] += yLocalLookup[y].toLong()
        dirtyEventCount++
        maxBacklogEvents = maxOf(maxBacklogEvents, dirtyEventCount)
    }

    private fun harvestInFlight(): SslaLiteDispatchResult? {
        val pending = inFlightDispatch ?: return null
        inFlightDispatch = null
        val awaitStartedNanos = nanoTime()
        val rawResult = try {
            backend.finishExecute()
        } catch (exception: Exception) {
            SslaLiteBackendResult.failure(
                backendName = backend.name,
                errorMessage = exception.message ?: exception.javaClass.simpleName
            )
        }
        val backendResult = validateBackendResult(rawResult, pending.descriptor)
        val committedSeedEvents = if (backendResult.success) {
            committedEvents = Math.addExact(committedEvents, pending.selectedSeedEvents)
            pending.selectedSeedEvents
        } else {
            // The seeds were cleared optimistically at submission and their aggregates are
            // gone, so conservation is intentionally not restored: the run is failed from
            // this point and failedDispatches flags it.
            failedDispatches++
            0L
        }
        val awaitNanos = (nanoTime() - awaitStartedNanos).coerceAtLeast(0L)
        if (phaseTiming) totalBackendNanos += awaitNanos
        val hostNanos = pending.submitNanos + awaitNanos
        dispatches++
        seedTileCountHistogram[pending.descriptor.seedCount]++
        activeTileCountHistogram[pending.descriptor.activeCount]++
        seedTiles += pending.descriptor.seedCount
        activeTiles += pending.descriptor.activeCount
        totalHostNanos += hostNanos
        backendResult.gpuNanos?.let {
            totalGpuNanos += it
            gpuTimingSamples++
        }
        recordLatency(hostNanos)
        if (hostNanos > config.deadlineUs * NANOS_PER_MICROSECOND) deadlineMisses++
        return SslaLiteDispatchResult(
            descriptor = pending.descriptor,
            backendResult = backendResult,
            hostNanos = hostNanos,
            committedSeedEvents = committedSeedEvents,
            oldestSelectedEventTimestampUs = pending.oldestSelectedEventTimestampUs,
            pendingDirtyTilesAfter = pending.pendingDirtyTilesAfter,
            pendingEventsAfter = pending.pendingEventsAfter
        )
    }

    /**
     * Completes a deferred dispatch, if one is in flight. The harness must call this after
     * the arrival phase and before reading pre-drain metrics: while a dispatch is in
     * flight, its events are neither pending nor committed, so conservation only holds
     * again once the flight is harvested.
     */
    @Synchronized
    fun completeInFlight(): SslaLiteDispatchResult? = harvestInFlight()

    /**
     * Event-driven window close. On a deferred backend this harvests the previous
     * submission (whose GPU execution overlapped event aggregation) and submits this
     * window without waiting for it. Returns false when the trigger loop must stop.
     */
    private fun dispatchWindowEventDriven(
        windowEndUs: Long,
        results: MutableList<SslaLiteDispatchResult>
    ): Boolean {
        if (!backend.supportsDeferredExecution) {
            val dispatched = dispatchOpenWindow(windowEndUs) ?: return false
            results.add(dispatched)
            openWindowStartUs = windowEndUs
            return dispatched.backendResult.success
        }
        if (dirtyTileCount == 0) return false
        harvestInFlight()?.let { harvested ->
            results.add(harvested)
            if (!harvested.backendResult.success) return false
        }
        val startedNanos = nanoTime()
        updateBacklogAge(windowEndUs)
        val selectedSeeds = selectTopKSeeds()
        if (phaseTiming) totalSelectNanos += nanoTime() - startedNanos
        val oldestSelectedEventTimestampUs = selectedSeeds.minOf {
            oldestEventTimestampsUs[it]
        }
        check(oldestSelectedEventTimestampUs != NO_WINDOW)
        var selectedSeedEvents = 0L
        for (tileIndex in selectedSeeds) {
            selectedSeedEvents = Math.addExact(selectedSeedEvents, eventCounts[tileIndex])
        }
        val descriptor = buildDescriptor(selectedSeeds, windowEndUs)
        val backendStartedNanos = if (phaseTiming) nanoTime() else 0L
        try {
            backend.beginExecute(descriptor)
        } catch (exception: Exception) {
            // Nothing was cleared yet, so the seeds stay dirty and conservation holds; the
            // run still stops here because a submission failure poisons the backend.
            failedDispatches++
            return false
        }
        if (phaseTiming) totalBackendNanos += nanoTime() - backendStartedNanos
        for (tileIndex in selectedSeeds) clearSeed(tileIndex)
        // Seeds are gone; whatever is still dirty now owns the age backstop. Usually a
        // no-op scan because the trigger threshold bounds the dirty set.
        oldestDirtyEventUs = if (dirtyTileCount == 0) NO_WINDOW else {
            var oldest = Long.MAX_VALUE
            for (dirtyIndex in 0 until dirtyTileCount) {
                oldest = minOf(oldest, oldestEventTimestampsUs[dirtyTileIndices[dirtyIndex]])
            }
            oldest
        }
        nextSequence++
        inFlightDispatch = InFlightDispatch(
            descriptor = descriptor,
            selectedSeedEvents = selectedSeedEvents,
            oldestSelectedEventTimestampUs = oldestSelectedEventTimestampUs,
            submitNanos = (nanoTime() - startedNanos).coerceAtLeast(0L),
            pendingDirtyTilesAfter = dirtyTileCount,
            pendingEventsAfter = dirtyEventCount
        )
        openWindowStartUs = windowEndUs
        return true
    }

    private fun dispatchOpenWindow(
        windowEndUs: Long = openWindowStartUs + config.microBatchUs
    ): SslaLiteDispatchResult? {
        if (dirtyTileCount == 0) return null
        // This is the deadline-facing latency: selection, neighborhood expansion,
        // feature construction, backend execution, validation, and state commit.
        // Device-only GPU time remains separately reported by the backend.
        val startedNanos = nanoTime()
        updateBacklogAge(windowEndUs)
        val selectedSeeds = selectTopKSeeds()
        if (phaseTiming) totalSelectNanos += nanoTime() - startedNanos
        val selectedSeedEvents = selectedSeeds.sumOf { eventCounts[it] }
        check(selectedSeedEvents > 0L)
        val oldestSelectedEventTimestampUs = selectedSeeds.minOf {
            oldestEventTimestampsUs[it]
        }
        check(oldestSelectedEventTimestampUs != NO_WINDOW)
        val descriptor = buildDescriptor(selectedSeeds, windowEndUs)
        val backendStartedNanos = if (phaseTiming) nanoTime() else 0L
        val rawResult = try {
            backend.execute(descriptor)
        } catch (exception: Exception) {
            SslaLiteBackendResult.failure(
                backendName = backend.name,
                errorMessage = exception.message ?: exception.javaClass.simpleName
            )
        }
        if (phaseTiming) totalBackendNanos += nanoTime() - backendStartedNanos
        val backendResult = validateBackendResult(rawResult, descriptor)

        val committedSeedEvents = if (backendResult.success) {
            for (tileIndex in selectedSeeds) clearSeed(tileIndex)
            // Seeds are gone; whatever is still dirty now owns the age backstop. Usually a
            // no-op scan because top-K normally covers the whole dirty set.
            oldestDirtyEventUs = if (dirtyTileCount == 0) NO_WINDOW else {
                var oldest = Long.MAX_VALUE
                for (dirtyIndex in 0 until dirtyTileCount) {
                    oldest = minOf(oldest, oldestEventTimestampsUs[dirtyTileIndices[dirtyIndex]])
                }
                oldest
            }
            committedEvents = Math.addExact(committedEvents, selectedSeedEvents)
            selectedSeedEvents
        } else {
            failedDispatches++
            0L
        }
        val hostNanos = (nanoTime() - startedNanos).coerceAtLeast(0L)

        dispatches++
        seedTileCountHistogram[descriptor.seedCount]++
        activeTileCountHistogram[descriptor.activeCount]++
        seedTiles += descriptor.seedCount
        activeTiles += descriptor.activeCount
        totalHostNanos += hostNanos
        backendResult.gpuNanos?.let {
            totalGpuNanos += it
            gpuTimingSamples++
        }
        recordLatency(hostNanos)
        if (hostNanos > config.deadlineUs * NANOS_PER_MICROSECOND) deadlineMisses++

        nextSequence++
        return SslaLiteDispatchResult(
            descriptor = descriptor,
            backendResult = backendResult,
            hostNanos = hostNanos,
            committedSeedEvents = committedSeedEvents,
            oldestSelectedEventTimestampUs = oldestSelectedEventTimestampUs,
            pendingDirtyTilesAfter = dirtyTileCount,
            pendingEventsAfter = dirtyEventCount
        )
    }

    private fun validateBackendResult(
        result: SslaLiteBackendResult,
        descriptor: SslaLiteDispatchDescriptor
    ): SslaLiteBackendResult {
        if (!result.success) return result
        val expected = descriptor.activeCount * SslaLiteBackendResult.HEAD_OUTPUT_COUNT
        return if (result.headOutputs.size != expected) {
            SslaLiteBackendResult.failure(
                backendName = result.backendName,
                errorMessage = "Expected $expected head values, received ${result.headOutputs.size}"
            )
        } else if (strictOutputValidation && !result.headOutputs.all(Float::isFinite)) {
            SslaLiteBackendResult.failure(
                backendName = result.backendName,
                errorMessage = "Backend produced a non-finite local head value"
            )
        } else {
            result
        }
    }

    private fun selectTopKSeeds(): IntArray {
        val limit = minOf(config.topK, dirtyTileCount)
        val heap = selectionHeap
        var heapSize = 0
        for (dirtyIndex in 0 until dirtyTileCount) {
            val candidate = dirtyTileIndices[dirtyIndex]
            check(dirty[candidate])
            if (heapSize < limit) {
                heap[heapSize] = candidate
                siftWorstUp(heap, heapSize)
                heapSize++
            } else if (isHigherPriority(candidate, heap[0])) {
                heap[0] = candidate
                siftWorstDown(heap, heapSize, 0)
            }
        }
        check(heapSize == limit)

        // Pop worst-to-best into the array's tail, leaving the final descriptor in strict
        // descending priority without boxing or sorting all 3,600 tiles.
        val selected = IntArray(limit)
        for (outputIndex in limit - 1 downTo 0) {
            selected[outputIndex] = heap[0]
            heapSize--
            if (heapSize > 0) {
                heap[0] = heap[heapSize]
                siftWorstDown(heap, heapSize, 0)
            }
        }
        return selected
    }

    private fun isHigherPriority(candidate: Int, incumbent: Int): Boolean =
        eventCounts[candidate] > eventCounts[incumbent] ||
            (eventCounts[candidate] == eventCounts[incumbent] && candidate < incumbent)

    /** Heap root is the least desirable retained candidate. */
    private fun siftWorstUp(heap: IntArray, startIndex: Int) {
        var index = startIndex
        while (index > 0) {
            val parent = (index - 1) ushr 1
            if (!isHigherPriority(heap[parent], heap[index])) break
            val swap = heap[parent]
            heap[parent] = heap[index]
            heap[index] = swap
            index = parent
        }
    }

    private fun siftWorstDown(heap: IntArray, size: Int, startIndex: Int) {
        var index = startIndex
        while (true) {
            val left = index * 2 + 1
            if (left >= size) return
            val right = left + 1
            var worseChild = left
            if (right < size && isHigherPriority(heap[left], heap[right])) worseChild = right
            if (!isHigherPriority(heap[index], heap[worseChild])) return
            val swap = heap[index]
            heap[index] = heap[worseChild]
            heap[worseChild] = swap
            index = worseChild
        }
    }

    private fun buildDescriptor(
        selectedSeeds: IntArray,
        windowEndUs: Long
    ): SslaLiteDispatchDescriptor {
        var activeCount = 0
        val expandStartedNanos = if (phaseTiming) nanoTime() else 0L
        try {
            for (seedTile in selectedSeeds) {
                val seedX = seedTile % config.tilesX
                val seedY = seedTile / config.tilesX
                val count = eventCounts[seedTile]
                check(count > 0L)
                val tileWidth = minOf(config.tileSize, config.sensorWidth - seedX * config.tileSize)
                val tileHeight = minOf(config.tileSize, config.sensorHeight - seedY * config.tileSize)
                val centroidXContribution =
                    normalizedCentroid(localXSums[seedTile], count, tileWidth) * count
                val centroidYContribution =
                    normalizedCentroid(localYSums[seedTile], count, tileHeight) * count
                for (dy in -1..1) {
                    val activeY = seedY + dy
                    if (activeY !in 0 until config.tilesY) continue
                    for (dx in -1..1) {
                        val activeX = seedX + dx
                        if (activeX !in 0 until config.tilesX) continue
                        val activeTile = activeY * config.tilesX + activeX
                        val activeWord = activeTile ushr 6
                        val activeBit = 1L shl (activeTile and 63)
                        val countBase = activeTile * COUNT_STRIDE
                        val sumBase = activeTile * SUM_STRIDE
                        if (mergedActiveBits[activeWord] and activeBit == 0L) {
                            check(activeCount < maxActiveTilesPerDispatch)
                            mergedActiveBits[activeWord] = mergedActiveBits[activeWord] or activeBit
                            activeCount++
                            mergedCounts[countBase] = 0L
                            mergedCounts[countBase + 1] = 0L
                            mergedSums[sumBase] = 0.0
                            mergedSums[sumBase + 1] = 0.0
                            mergedSums[sumBase + 2] = 0.0
                            mergedSums[sumBase + 3] = 0.0
                        }
                        mergedCounts[countBase] += count
                        mergedCounts[countBase + 1] += polaritySums[seedTile]
                        mergedSums[sumBase] += centroidXContribution
                        mergedSums[sumBase + 1] += centroidYContribution
                        mergedSums[sumBase + 2] += (activeX - seedX).toDouble() * count
                        mergedSums[sumBase + 3] += (activeY - seedY).toDouble() * count
                    }
                }
            }

            check(activeCount <= selectedSeeds.size * SslaLiteConfig.MAX_ACTIVE_TILES_PER_SEED)
            val sortStartedNanos = if (phaseTiming) nanoTime() else 0L
            if (phaseTiming) totalExpandNanos += sortStartedNanos - expandStartedNanos
            // Words ascending, bits ascending within a word: the emit is already sorted,
            // so the descriptor's strictly-increasing contract holds without a sort.
            val activeTiles = IntArray(activeCount)
            var emitted = 0
            for (word in mergedActiveBits.indices) {
                var bits = mergedActiveBits[word]
                if (bits == 0L) continue
                val base = word shl 6
                while (bits != 0L) {
                    activeTiles[emitted++] = base + java.lang.Long.numberOfTrailingZeros(bits)
                    bits = bits and (bits - 1L)
                }
            }
            check(emitted == activeCount)
            val featureStartedNanos = if (phaseTiming) nanoTime() else 0L
            if (phaseTiming) totalSortNanos += featureStartedNanos - sortStartedNanos
            val features = FloatArray(activeCount * SslaLiteDispatchDescriptor.FEATURE_COUNT)
            val sourceEventCounts = LongArray(activeCount)
            val featureLoopStartedNanos = if (phaseTiming) nanoTime() else 0L
            if (phaseTiming) totalFeatureAllocNanos += featureLoopStartedNanos - featureStartedNanos
            for (activeIndex in activeTiles.indices) {
                val activeTile = activeTiles[activeIndex]
                val countBase = activeTile * COUNT_STRIDE
                val sumBase = activeTile * SUM_STRIDE
                val mergedCount = mergedCounts[countBase]
                check(mergedCount > 0L)
                sourceEventCounts[activeIndex] = mergedCount
                val base = activeIndex * SslaLiteDispatchDescriptor.FEATURE_COUNT
                features[base] = if (mergedCount < LN_TABLE_SIZE) {
                    lnPlusOneTable[mergedCount.toInt()]
                } else {
                    ln(1.0 + mergedCount.toDouble()).toFloat()
                }
                features[base + 1] =
                    (mergedCounts[countBase + 1].toDouble() / mergedCount).toFloat()
                features[base + 2] = (mergedSums[sumBase] / mergedCount).toFloat()
                features[base + 3] = (mergedSums[sumBase + 1] / mergedCount).toFloat()
                features[base + 4] = (mergedSums[sumBase + 2] / mergedCount).toFloat()
                features[base + 5] = (mergedSums[sumBase + 3] / mergedCount).toFloat()
            }

            if (phaseTiming) {
                val featureEndedNanos = nanoTime()
                totalFeatureLoopNanos += featureEndedNanos - featureLoopStartedNanos
                totalFeatureNanos += featureEndedNanos - featureStartedNanos
            }
            val windowStart = openWindowStartUs
            check(windowStart != NO_WINDOW)
            return SslaLiteDispatchDescriptor(
                sequence = nextSequence,
                windowStartUs = windowStart,
                windowEndUs = windowEndUs,
                seedTileIndices = selectedSeeds,
                activeTileIndices = activeTiles,
                features = features,
                sourceEventCounts = sourceEventCounts
            )
        } finally {
            // One fill instead of one store per active tile, and correct even when the
            // expand loop threw partway: there is no partial touched-list to walk.
            mergedActiveBits.fill(0L)
        }
    }

    private fun clearFeatureScratch() {
        mergedActiveBits.fill(0L)
    }

    private fun normalizedCentroid(sum: Long, count: Long, extent: Int): Double {
        check(extent > 0)
        return ((sum.toDouble() / count) + 0.5) / extent
    }

    private fun clearSeed(tileIndex: Int) {
        check(dirty[tileIndex])
        val position = dirtyTilePositions[tileIndex]
        check(position in 0 until dirtyTileCount)
        val lastPosition = dirtyTileCount - 1
        val movedTile = dirtyTileIndices[lastPosition]
        if (position != lastPosition) {
            dirtyTileIndices[position] = movedTile
            dirtyTilePositions[movedTile] = position
        }
        dirtyTilePositions[tileIndex] = NO_DIRTY_POSITION
        dirtyEventCount -= eventCounts[tileIndex]
        eventCounts[tileIndex] = 0L
        polaritySums[tileIndex] = 0L
        localXSums[tileIndex] = 0L
        localYSums[tileIndex] = 0L
        oldestEventTimestampsUs[tileIndex] = NO_WINDOW
        dirty[tileIndex] = false
        dirtyTileCount--
    }

    private fun updateBacklogAge(deadlineTimestampUs: Long) {
        var oldest = Long.MAX_VALUE
        for (dirtyIndex in 0 until dirtyTileCount) {
            val tileIndex = dirtyTileIndices[dirtyIndex]
            check(dirty[tileIndex])
            oldest = minOf(oldest, oldestEventTimestampsUs[tileIndex])
        }
        if (oldest != Long.MAX_VALUE) {
            maxBacklogAgeUs = maxOf(maxBacklogAgeUs, (deadlineTimestampUs - oldest).coerceAtLeast(0L))
        }
    }

    private fun alignWindowStart(timestampUs: Long): Long =
        (timestampUs / config.microBatchUs) * config.microBatchUs

    private fun recordLatency(hostNanos: Long) {
        val micros = hostNanos / NANOS_PER_MICROSECOND
        val bucket = micros.coerceAtMost(config.latencyHistogramMaxUs.toLong() + 1L).toInt()
        latencyHistogram[bucket]++
        latencyObservations++
    }

    private fun latencyPercentiles(): HostLatencyPercentiles {
        if (latencyObservations == 0L) return HostLatencyPercentiles()
        val p50Rank = ceil(latencyObservations.toDouble() * 0.50).toLong().coerceAtLeast(1L)
        val p95Rank = ceil(latencyObservations.toDouble() * 0.95).toLong().coerceAtLeast(1L)
        val p99Rank = ceil(latencyObservations.toDouble() * 0.99).toLong().coerceAtLeast(1L)
        var p50Nanos = -1L
        var p95Nanos = -1L
        var cumulative = 0L
        for (bucket in latencyHistogram.indices) {
            cumulative += latencyHistogram[bucket]
            val upperBoundNanos = bucket.toLong() * NANOS_PER_MICROSECOND
            if (p50Nanos < 0L && cumulative >= p50Rank) p50Nanos = upperBoundNanos
            if (p95Nanos < 0L && cumulative >= p95Rank) p95Nanos = upperBoundNanos
            if (cumulative >= p99Rank) {
                return HostLatencyPercentiles(
                    p50Nanos = p50Nanos,
                    p95Nanos = p95Nanos,
                    p99Nanos = upperBoundNanos
                )
            }
        }
        error("Latency histogram count does not match observations")
    }

    private data class HostLatencyPercentiles(
        val p50Nanos: Long = 0L,
        val p95Nanos: Long = 0L,
        val p99Nanos: Long = 0L
    )

    private fun shapePercentile(histogram: LongArray, fraction: Double): Int {
        if (dispatches == 0L) return 0
        val rank = ceil(dispatches.toDouble() * fraction).toLong().coerceAtLeast(1L)
        var cumulative = 0L
        for (count in histogram.indices) {
            cumulative += histogram[count]
            if (cumulative >= rank) return count
        }
        error("Dispatch-shape histogram count does not match dispatches")
    }

    private fun shapeMaximum(histogram: LongArray): Int {
        for (count in histogram.lastIndex downTo 0) {
            if (histogram[count] > 0L) return count
        }
        return 0
    }

    private class IntTimestampUnwrapper {
        private var hasTimestamp = false
        private var lastRawUnsigned = 0L
        private var epoch = 0L

        fun unwrap(rawTimestampUs: Int): Long {
            val rawUnsigned = rawTimestampUs.toLong() and UINT_MASK
            if (hasTimestamp) {
                if (rawUnsigned < lastRawUnsigned) {
                    val backward = lastRawUnsigned - rawUnsigned
                    if (backward > HALF_UINT_RANGE) {
                        epoch += UINT_MODULUS
                    } else {
                        throw IllegalArgumentException(
                            "Non-wrap timestamp regression: $lastRawUnsigned -> $rawUnsigned"
                        )
                    }
                } else if (rawUnsigned - lastRawUnsigned > HALF_UINT_RANGE) {
                    throw IllegalArgumentException(
                        "Out-of-order timestamp from an earlier wrap epoch: " +
                            "$lastRawUnsigned -> $rawUnsigned"
                    )
                }
            }
            hasTimestamp = true
            lastRawUnsigned = rawUnsigned
            return epoch + rawUnsigned
        }

        fun reset() {
            hasTimestamp = false
            lastRawUnsigned = 0L
            epoch = 0L
        }
    }

    companion object {
        private const val NO_WINDOW = -1L
        private const val NO_DIRTY_POSITION = -1
        private const val COUNT_STRIDE = 2
        private const val SUM_STRIDE = 4
        private const val LN_TABLE_SIZE = 4_096
        private const val NANOS_PER_MICROSECOND = 1_000L
        private const val UINT_MASK = 0xFFFF_FFFFL
        private const val UINT_MODULUS = 1L shl 32
        private const val HALF_UINT_RANGE = 1L shl 31
    }
}
