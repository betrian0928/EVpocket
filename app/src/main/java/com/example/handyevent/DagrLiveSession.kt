package com.example.handyevent

import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * Segmented input-path counters, all monotonic since session creation. They attribute lost
 * windows to a stage (producer copy, bounded queue, window build, pairing, inference slot,
 * admission) so a congestion report names the stage instead of "no result".
 * Configuration flags and the explicitly named RGB buffer gauges are not cumulative counters.
 */
internal data class DagrLiveInputStats(
    val batchesOffered: Long, val batchesAccepted: Long, val batchesRejected: Long,
    /** Queued batches discarded because the bounded queue was full, by limit. */
    val batchesDroppedByCount: Long, val batchesDroppedByEvents: Long, val eventsDropped: Long,
    val queuedBatchesHighWater: Int, val queuedEventsHighWater: Int, val maxBatchEvents: Int,
    /** Producer side: time inside offerEvents() under the session lock, including copies. */
    val offerNs: Long, val offerCopyNs: Long,
    /** Input worker: batch processing time and queue residence (arrival -> dequeue). */
    val workerBusyNs: Long, val queueLatencyMaxNs: Long, val queueLatencySumNs: Long,
    val windowsCompleted: Long, val windowsNoImage: Long, val windowsReplaced: Long,
    val windowsStale: Long, val windowsProcessed: Long,
    /** RGB-stage outputs discarded because a newer one arrived before the event stage took them. */
    val stagedReplaced: Long,
    val builder: DagrLiveWindowBuilderStats,
    /** Successful RGB prepares, including stages later invalidated or replaced. */
    val rgbStagesPrepared: Long = 0,
    val rgbBackpressureEnabled: Boolean = false,
    val overflowMappingEnabled: Boolean = false,
    /** Current pairing-history gauges, excluding frames owned by in-flight inference. */
    val rgbFramesBuffered: Int = 0,
    val rgbBytesBuffered: Long = 0,
    val rgbFramesComputed: Long = 0, val rgbFramesReplaced: Long = 0, val rgbOnlyPublished: Long = 0,
) {
    fun toJson(): String = "{" + listOf(
        "batchesOffered" to batchesOffered, "batchesAccepted" to batchesAccepted, "batchesRejected" to batchesRejected,
        "batchesDroppedByCount" to batchesDroppedByCount, "batchesDroppedByEvents" to batchesDroppedByEvents,
        "eventsDropped" to eventsDropped, "queuedBatchesHighWater" to queuedBatchesHighWater,
        "queuedEventsHighWater" to queuedEventsHighWater, "maxBatchEvents" to maxBatchEvents,
        "offerNs" to offerNs, "offerCopyNs" to offerCopyNs, "workerBusyNs" to workerBusyNs,
        "queueLatencyMaxNs" to queueLatencyMaxNs, "queueLatencySumNs" to queueLatencySumNs,
        "windowsCompleted" to windowsCompleted, "windowsNoImage" to windowsNoImage,
        "windowsReplaced" to windowsReplaced, "windowsStale" to windowsStale, "windowsProcessed" to windowsProcessed,
        "stagedReplaced" to stagedReplaced,
        "rgbStagesPrepared" to rgbStagesPrepared, "rgbBackpressureEnabled" to rgbBackpressureEnabled,
        "overflowMappingEnabled" to overflowMappingEnabled,
        "rgbFramesBuffered" to rgbFramesBuffered, "rgbBytesBuffered" to rgbBytesBuffered,
        "rgbFramesComputed" to rgbFramesComputed, "rgbFramesReplaced" to rgbFramesReplaced,
        "rgbOnlyPublished" to rgbOnlyPublished,
        "eventsOffered" to builder.eventsOffered, "eventsInRoi" to builder.eventsInRoi,
        "eventsOutsideRoi" to builder.eventsOutsideRoi, "eventsOverflowed" to builder.eventsOverflowed,
        "invalidTimestamps" to builder.invalidTimestamps, "windowsEmitted" to builder.windowsEmitted,
        "windowsRejected" to builder.windowsRejected, "buildOfferNs" to builder.offerNs,
        "buildCopyNs" to builder.copyNs, "buildEmitNs" to builder.emitNs,
        "maxWindowNodes" to builder.maxWindowNodes, "lastWindowNodes" to builder.lastWindowNodes,
    ).joinToString(",") { (k, v) -> "\"$k\":$v" } + "}"
}

/** Bounded live adapter. Arrival pairing is explicitly approximate, never a clock relation. */
internal class DagrLiveSession(
    private val factory: () -> DagrLiveInference,
    private val eventSource: () -> EventSourceState,
    private val rgbSource: () -> RgbSourceState,
    private val canProcess: () -> Boolean = { true },
    private val nanoTime: () -> Long = System::nanoTime,
    private val cooldownNs: (Long) -> Long = { 0L },
    private val captureHostNs: (OwnedRgbFrame,Long) -> Long? = { _,_ -> null },
    /** Receives one DAGR_LIVE_INPUT_JSON line per [statsLogIntervalNs] of input activity. */
    private val logger: (String) -> Unit = {},
    private val statsLogIntervalNs: Long = 2_000_000_000L,
    /** Production keeps Kotlin after device ABBA; JNI remains an optional candidate. */
    nativeInput: Boolean = false,
    /** Owned by this session; injectable to verify delayed-wakeup races without wall-clock sleeps. */
    private val rgbWorker: ScheduledExecutorService = Executors.newSingleThreadScheduledExecutor {
        Thread(it, "dagr-live-rgb")
    },
    /** Candidate: wait for the prepared-stage slot; may trade newer staged results for less work. */
    private val rgbBackpressure: Boolean = false,
    skipOverflowMapping: Boolean = false,
    roiLookup: Boolean = false,
    /** Diagnostic accounting only; never read the CPU clock or publish extra logs when off. */
    private val detailedProfiling: Boolean = false,
    private val profileCpuTimeNs: () -> Long = { android.os.Debug.threadCpuTimeNanos() },
    private val interframePeriodUs: Long = DagrLiveWindowBuilder.WINDOW_US,
    private val prefetchRgb: Boolean = false,
    /** Optional established event-to-host clock; null retains declared approximate pairing. */
    private val eventStartHostNs: (DagrLiveWindow) -> Long? = { null },
    /** Lightweight publication observers; defaults perform no extra work. */
    private val onEventPublished: (DagrLiveResult,Long) -> Unit = { _,_ -> },
    private val onRgbPublished: (RgbDetectionObservation,Long) -> Unit = { _,_ -> },
    /** Experimental: ready features can serve events while a newer CNN is running. */
    private val readyRgbEvents: Boolean = false,
    private val deferredWindows: Boolean = false,
) : AutoCloseable {
    private val lock = Any()
    private val inputWorker = Executors.newSingleThreadExecutor { Thread(it, "dagr-live-input") }
    // Two inference stages on two workers: RGB (preprocess + ORT) of window k+1 overlaps the
    // event branch + fusion of window k. A non-staged DagrLiveInference runs whole on the RGB
    // worker and the event worker only publishes.
    private val eventWorker = Executors.newSingleThreadExecutor { Thread(it, "dagr-live-event") }
    private val ended = CountDownLatch(3)
    // USB completion bursts contain several small batches (16 KiB decode chunks, ~8 per
    // 128 KiB transfer). Two latest-only slots were repeatedly breaking otherwise valid 50 ms
    // windows, and a 64-batch limit discarded one burst whenever the worker fell behind by
    // a single transfer. The ring keeps the 600,000-event budget, bounds descriptors at
    // 1,024, and copies each batch once into reused storage.
    private val ring = DagrLiveBatchRing()
    private val overflowMappingEnabled = skipOverflowMapping && !nativeInput
    private val builder = DagrLiveWindowBuilder(prefixPeriodUs = interframePeriodUs, native = nativeInput, skipOverflowMapping = overflowMappingEnabled,
        roiLookup = roiLookup && !nativeInput,deferredWindows=deferredWindows)
    internal fun deferredWindowStats()=builder.deferredStats()
    private data class Image(val frame: OwnedRgbFrame, val arrival: Long, val capture: Long?) {
        val pairingTime: Long get() = capture ?: arrival
    }
    private val images = ArrayDeque<Image>()
    private var pairedPrefixEpoch: Pair<Long,Long>? = null
    private var pairedPrefixImage: Image? = null // At most one frozen frame per event epoch.
    private var imageBytes = 0L
    private var sources: Pair<Long, Long>? = null
    private var roi: DagrLiveRoi? = null
    private var revision = 0L
    private var closed = false
    private var inputScheduled = false
    private var rgbScheduled = false
    private var eventScheduled = false
    private var staged: Pair<Long, Any>? = null   // RGB-stage output awaiting the event stage
    private var stagedReplaced = 0L
    private var rgbStagesPrepared = 0L
    private var gapVersion = 0L
    private var pending: Pair<Long, DagrLiveWork>? = null
    private var metadata: IndependentCameraView? = null
    private var result: DagrLiveResult? = null
    private var completedNs = 0L
    private var error: String? = null
    private var droppedWindows = 0L
    private var rejectedBatches = 0L
    private var droppedBatches = 0L
    private var completedWindows = 0L
    private var batchesOffered = 0L
    private var batchesAccepted = 0L
    private var dropsByCount = 0L
    private var dropsByEvents = 0L
    private var eventsDropped = 0L
    private var queuedBatchesHighWater = 0
    private var queuedEventsHighWater = 0
    private var maxBatchEvents = 0
    private var offerNs = 0L
    private var offerCopyNs = 0L
    private var workerBusyNs = 0L
    private var queueLatencyMaxNs = 0L
    private var queueLatencySumNs = 0L
    private var windowsNoImage = 0L
    private var windowsReplaced = 0L
    private var windowsStale = 0L
    private var windowsProcessed = 0L
    private var lastStatsLogNs = 0L
    private var processor: DagrLiveInference? = null // created on the RGB worker, closed on the event worker
    private var workerRevision = -1L // input worker only
    private var workerGap = -1L
    private var paused = false
    private var nextInferenceNs = 0L
    // Recent, revision-scoped evidence for display only; never changes admission or counters.
    private enum class InputIssue(val message: String) {
        OVERFLOW("近期超量窗口已整窗拒绝"),
        GAP("事件输入有缺口，正在重新组窗"),
        NO_IMAGE("完整窗口缺少匹配的 RGB 帧"),
    }
    private var lastInputIssue: InputIssue? = null
    private var lastInputIssueNs = 0L
    private var hasEventInput = false
    private var lastEventArrivalNs = 0L

    // Cumulative since this session's construction. Written under lock by the input worker.
    private var profileDequeuedBatches = 0L
    private var profileBuilderCalls = 0L
    private var profileBuilderWallNs = 0L
    private var profileBuilderCpuNs = 0L
    private var profileBuilderCpuSamples = 0L
    private var profileEmitCallbacks = 0L
    private var profileEmitWallNs = 0L
    private var profileEmitCpuNs = 0L
    private var profileEmitCpuSamples = 0L
    private var profileBuilderExclusiveCpuNs = 0L
    private var profileBuilderExclusiveCpuSamples = 0L

    private fun profileCpu(): Long? = if (!detailedProfiling) null else
        runCatching { profileCpuTimeNs() }.getOrNull()?.takeIf { it >= 0L }

    private fun profileDuration(start: Long?, end: Long?): Long? =
        if (start != null && end != null && start >= 0L && end >= start) end - start else null

    /** Flat primitive JSON also works in local JVM tests, where org.json is an Android stub. */
    private fun profileLog(phase: String, windowStartUs: Long?, fields: List<Pair<String, Any?>>) {
        if (!detailedProfiling) return
        val values = listOf("phase" to phase, "windowStartUs" to windowStartUs,
            "clock" to "host_monotonic", "cpuClock" to "current_thread_cpu",
            "profileLogSelfExcluded" to true, "notSensorExposureLatency" to true) + fields
        val json = values.joinToString(",", "{", "}") { (key, value) ->
            val encoded = if (value is String) "\"${value.replace("\\", "\\\\").replace("\"", "\\\"")}\"" else value.toString()
            "\"$key\":$encoded"
        }
        // A diagnostics sink must not poison a source generation or change admission.
        runCatching { logger("DAGR_SESSION_PROFILE_JSON $json") }
    }

    private inline fun <T> profileCall(phase: String, windowStartUs: Long, block: () -> T): T {
        if (!detailedProfiling) return block()
        val start = nanoTime(); val cpuStart = profileCpu()
        var succeeded = false
        try { return block().also { succeeded = true } }
        finally {
            val cpuEnd = profileCpu(); val end = nanoTime()
            profileLog(phase, windowStartUs, listOf("hostStartNs" to start, "hostEndNs" to end,
                "wallNs" to profileDuration(start, end), "threadCpuNs" to profileDuration(cpuStart, cpuEnd),
                "succeeded" to succeeded, "overlapsOtherWorkers" to true,
                "includesProcessorLogging" to (phase == "event_call")))
        }
    }

    private fun recordInputIssueLocked(issue: InputIssue, arrivalNs: Long) {
        if (lastInputIssue == null || arrivalNs >= lastInputIssueNs) {
            lastInputIssue = issue; lastInputIssueNs = arrivalNs
        }
    }

    fun setRoi(value: DagrLiveRoi?) = synchronized(lock) {
        refreshLocked()
        val accepted = value?.takeIf { it.regions.matches(rgbSource(), eventSource()) }
        if (roi != accepted) { invalidateLocked(); roi = accepted }
    }

    fun rgbDemand(): DagrRgbDemand = synchronized(lock) {
        when {
            refreshLocked() != null || error != null -> DagrRgbDemand.NONE
            roi == null -> DagrRgbDemand.METADATA
            else -> DagrRgbDemand.COLOR
        }
    }

    /** Geometry-only waiting path. Ignore late metadata callbacks once pixels are required:
     * the analyzer emits metadata before color for the same timestamp. */
    fun offerRgbMetadata(observation: RgbDetectionObservation): Boolean = synchronized(lock) {
        refreshLocked()
        val src = rgbSource()
        if (closed || paused || sources == null || roi != null || observation.streamGeneration != src.generation ||
            observation.timestampSource != src.timestampSource) return@synchronized false
        if (metadata?.rgb?.timestampNs?.let { observation.timestampNs <= it } == true) return@synchronized false
        updateMetadataLocked(observation.copy(detections = emptyList(), processingNs = 0))
        true
    }

    private fun updateMetadataLocked(observation: RgbDetectionObservation) {
        val event = eventSource()
        metadata = IndependentCameraView(AlgorithmPhase.LOADING, "DAGr 等待粗 ROI", observation,
            AlgorithmFrame("dagr_waiting_for_roi", event.generation, 0, 0, event.geometry!!, emptyList(), 0))
    }

    fun offerRgb(frame: OwnedRgbFrame): Boolean = synchronized(lock) {
        refreshLocked()
        val src = rgbSource()
        if (closed || paused || sources == null || frame.streamGeneration != src.generation ||
            frame.timestampSource != src.timestampSource || frame.width.toLong() * frame.height * 3 > MAX_IMAGE_BYTES)
            return@synchronized false
        // Metadata retains the admission watermark even when there is no pixel history.
        if (metadata?.rgb?.timestampNs?.let { frame.timestampNs <= it } == true) return@synchronized false
        val existing = roi
        if (existing != null && existing.regions.rgbGeometry != SensorGeometry(frame.sourceWidth, frame.sourceHeight)) {
            invalidateLocked(); roi = null
        }
        // Applying/changing an ROI invalidates this history anyway. Before an ROI exists,
        // retain only metadata for alignment; no old pixels can participate in inference.
        if (roi != null) {
            val now = nanoTime()
            images.addLast(Image(frame, now, captureHostNs(frame,now))); imageBytes += frame.width.toLong() * frame.height * 3
            if(prefetchRgb) {
                if(pendingRgbFrame!=null)rgbFramesReplaced++
                val image=images.last()
                pendingRgbFrame=RgbFrameRequest(revision,frame,roi!!,now,image.capture)
                scheduleRgbLocked()
            }
            fun retainedPrefixBytes(): Long = pairedPrefixImage?.let { held ->
                if(images.any { it === held })0L else held.frame.width.toLong()*held.frame.height*3
            } ?: 0L
            while (images.isNotEmpty() && (images.size > 8 || imageBytes + retainedPrefixBytes() > MAX_IMAGE_BYTES)) {
                val old = images.removeFirst().frame; imageBytes -= old.width.toLong() * old.height * 3
            }
        }
        updateMetadataLocked(RgbDetectionObservation(frame.streamGeneration, frame.timestampNs, frame.timestampSource,
            SensorGeometry(frame.sourceWidth, frame.sourceHeight), emptyList(), 0, frame.previewTransform))
        true
    }

    fun offerEvents(xyp: IntArray, ts: IntArray, count: Int, source: EventSourceState): Boolean = synchronized(lock) {
        val begun = nanoTime()
        batchesOffered++
        refreshLocked()
        if (closed || paused || sources == null || roi == null || error != null || source != eventSource()) return@synchronized false
        if (count <= 0 || count > minOf(xyp.size, ts.size, 300_000)) {
            rejectedBatches++; gapVersion++
            recordInputIssueLocked(InputIssue.GAP, begun)
            return@synchronized false
        }
        val copyBegun = nanoTime()
        var stored = ring.offer(xyp, ts, count, revision, roi!!, copyBegun, gapVersion)
        if (!stored) {
            // Bounded queue exhausted (descriptor count, or the contiguous event budget):
            // discard everything queued and restart accumulation, exactly as before.
            if (ring.full) dropsByCount++ else dropsByEvents++
            droppedBatches += ring.queuedBatches; eventsDropped += ring.queuedEvents
            ring.dropQueued(); gapVersion++
            recordInputIssueLocked(InputIssue.GAP, copyBegun)
            stored = ring.offer(xyp, ts, count, revision, roi!!, copyBegun, gapVersion)
            if (!stored) { droppedBatches++; eventsDropped += count }  // in-flight batch leaves no contiguous room
        }
        offerCopyNs += nanoTime() - copyBegun
        if (!stored) return@synchronized false
        batchesAccepted++
        hasEventInput = true; lastEventArrivalNs = copyBegun
        if (count > maxBatchEvents) maxBatchEvents = count
        if (ring.queuedBatches > queuedBatchesHighWater) queuedBatchesHighWater = ring.queuedBatches
        if (ring.queuedEvents > queuedEventsHighWater) queuedEventsHighWater = ring.queuedEvents
        scheduleInputLocked()
        offerNs += nanoTime() - begun
        true
    }

    fun inputStats(): DagrLiveInputStats = synchronized(lock) { inputStatsLocked() }
    private fun inputStatsLocked() = DagrLiveInputStats(batchesOffered, batchesAccepted, rejectedBatches,
        dropsByCount, dropsByEvents, eventsDropped, queuedBatchesHighWater, queuedEventsHighWater, maxBatchEvents,
        offerNs, offerCopyNs, workerBusyNs, queueLatencyMaxNs, queueLatencySumNs, completedWindows, windowsNoImage,
        windowsReplaced, windowsStale, windowsProcessed, stagedReplaced, builder.stats(),
        rgbStagesPrepared, rgbBackpressure, overflowMappingEnabled, images.size, imageBytes,
        rgbFramesComputed,rgbFramesReplaced,rgbOnlyPublished)
    private fun maybeLogStatsLocked(now: Long) {
        if (now - lastStatsLogNs < statsLogIntervalNs) return
        lastStatsLogNs = now
        logger("DAGR_LIVE_INPUT_JSON " + inputStatsLocked().toJson())
        if (detailedProfiling) profileLog("input_cumulative", null, listOf(
            "hostEndNs" to now, "revision" to revision, "sinceSessionCreation" to true,
            "dequeuedBatches" to profileDequeuedBatches, "queueAgeSumNs" to queueLatencySumNs,
            "queueAgeMaxNs" to queueLatencyMaxNs, "queueAgeIncludesProducerCopy" to true,
            "queuedBatches" to ring.queuedBatches, "queuedEvents" to ring.queuedEvents,
            "builderCalls" to profileBuilderCalls, "builderCallWallNs" to profileBuilderWallNs,
            "builderCallCpuNs" to profileBuilderCpuNs, "builderCallCpuSamples" to profileBuilderCpuSamples,
            "emitCallbacks" to profileEmitCallbacks, "emitCallbackWallNs" to profileEmitWallNs,
            "emitCallbackCpuNs" to profileEmitCpuNs, "emitCallbackCpuSamples" to profileEmitCpuSamples,
            "builderExclusiveCpuNs" to profileBuilderExclusiveCpuNs,
            "builderExclusiveCpuSamples" to profileBuilderExclusiveCpuSamples,
            "emitIsNestedInBuilder" to true, "overlapsOtherWorkers" to true))
    }

    private fun scheduleInputLocked() {
        if (closed || inputScheduled || ring.queuedBatches == 0) return
        inputScheduled = true
        val scheduledRevision = revision
        inputWorker.execute {
            var failureRevision = scheduledRevision
            try {
                while (true) {
                    val task = synchronized(lock) {
                        failureRevision = revision
                        refreshLocked()
                        failureRevision = revision
                        if (closed || paused || roi == null) null
                        else ring.take()?.also {
                            failureRevision = it.revision
                            val waited = nanoTime() - it.arrival
                            queueLatencySumNs += waited
                            if (waited > queueLatencyMaxNs) queueLatencyMaxNs = waited
                            if (detailedProfiling) profileDequeuedBatches++
                        }
                    } ?: break
                    val busyBegun = nanoTime()
                    val rejectedBefore = builder.rejectedWindows
                    val invalidBefore = builder.invalidTimestamps
                    var buildProfileStart: Long? = null
                    var buildProfileCpu: Long? = null
                    var emitProfileWall = 0L; var emitProfileCpu = 0L
                    var emitProfileCalls = 0L; var emitProfileCpuCalls = 0L
                    try {
                        if (workerRevision != task.revision) {
                            builder.reset(task.roi.regions.eventGeneration)
                            workerRevision = task.revision
                            workerGap = task.gap
                        }
                        if (workerGap != task.gap) { builder.discardPartial(); workerGap = task.gap }
                        if (detailedProfiling) { buildProfileStart = nanoTime(); buildProfileCpu = profileCpu() }
                        builder.offer(ring.xyp, ring.ts, task.offset, task.count, task.roi, task.arrival) { window ->
                            val emitStart = if (detailedProfiling) nanoTime() else null
                            val emitCpuStart = profileCpu()
                            try { synchronized(lock) {
                                refreshLocked()
                                if (!closed && revision == task.revision && roi == task.roi) {
                                    completedWindows++
                                    // Estimate event-window start from USB arrival; remove RGB delivery
                                    // delay when the actual camera declares a REALTIME clock.
                                    val durationNs=(window.endUs-window.startUs)*1000L
                                    val target = eventStartHostNs(window) ?: (window.receivedNs - durationNs)
                                    val epoch=window.generation to window.startUs
                                    val image = if(prefetchRgb && readyRgbEvents) {
                                        // A newer captured image is not usable until its CNN finishes.
                                        // Re-evaluate each prefix; changing the frame invalidates the
                                        // processor's event prefix cache via its existing identity check.
                                        val causal=images.filter { it.pairingTime<=target }
                                        val ready=causal.filter { preparedRgbFrames[it.frame]?.roi==task.roi }
                                        pairedPrefixEpoch=epoch
                                        pairedPrefixImage=(ready.maxByOrNull { it.pairingTime }
                                            ?: causal.maxByOrNull { it.pairingTime })
                                        pairedPrefixImage
                                    } else if(interframePeriodUs < DagrLiveWindowBuilder.WINDOW_US) {
                                        if(pairedPrefixEpoch != epoch) {
                                            pairedPrefixEpoch=epoch
                                            // Causal under the declared approximate host mapping:
                                            // never choose a later frame for an earlier prefix.
                                            pairedPrefixImage=images.filter { it.pairingTime<=target }.maxByOrNull { it.pairingTime }
                                        }
                                        pairedPrefixImage
                                    } else images.minByOrNull { abs(it.pairingTime - target) }
                                    if (image == null || abs(image.pairingTime - target) > 150_000_000L) {
                                        droppedWindows++; windowsNoImage++
                                        recordInputIssueLocked(InputIssue.NO_IMAGE, task.arrival)
                                    }
                                    else {
                                        if (pending != null) { droppedWindows++; windowsReplaced++ }
                                        pending = revision to DagrLiveWork(window, image.frame, task.roi, image.arrival,image.capture)
                                        scheduleRgbLocked()
                                    }
                                }
                            } } finally {
                                if (detailedProfiling) {
                                    val cpuEnd = profileCpu(); val end = nanoTime()
                                    emitProfileCalls++
                                    profileDuration(emitStart, end)?.let { emitProfileWall += it }
                                    profileDuration(emitCpuStart, cpuEnd)?.let { emitProfileCpu += it; emitProfileCpuCalls++ }
                                }
                            }
                        }
                    } finally {
                        val buildCpuEnd = profileCpu()
                        val buildProfileEnd = if (detailedProfiling) nanoTime() else null
                        synchronized(lock) {
                            ring.release(task)
                            val now = nanoTime()
                            // Old in-flight batches may finish after pause/ROI/source invalidation.
                            if (!closed && revision == task.revision && roi == task.roi) {
                                if (builder.rejectedWindows > rejectedBefore)
                                    recordInputIssueLocked(InputIssue.OVERFLOW, task.arrival)
                                if (builder.invalidTimestamps > invalidBefore)
                                    recordInputIssueLocked(InputIssue.GAP, task.arrival)
                            }
                            workerBusyNs += now - busyBegun
                            if (detailedProfiling && buildProfileStart != null) {
                                profileBuilderCalls++
                                profileDuration(buildProfileStart, buildProfileEnd)?.let { profileBuilderWallNs += it }
                                profileDuration(buildProfileCpu, buildCpuEnd)?.let { cpu ->
                                    profileBuilderCpuNs += cpu; profileBuilderCpuSamples++
                                    if (emitProfileCalls == emitProfileCpuCalls && cpu >= emitProfileCpu) {
                                        profileBuilderExclusiveCpuNs += cpu - emitProfileCpu
                                        profileBuilderExclusiveCpuSamples++
                                    }
                                }
                                profileEmitCallbacks += emitProfileCalls; profileEmitWallNs += emitProfileWall
                                profileEmitCpuNs += emitProfileCpu; profileEmitCpuSamples += emitProfileCpuCalls
                            }
                            maybeLogStatsLocked(now)
                        }
                    }
                }
            } catch (t: Throwable) { synchronized(lock) {
                // Match RGB/event failure publication: an old batch (including its metrics
                // callback) must not poison a new ROI/source or a resumed session.
                if (!closed && revision == failureRevision) error = "事件组窗失败：${t.message}"
            } }
            finally { synchronized(lock) { inputScheduled = false; scheduleInputLocked() } }
        }
    }
    private fun admissibleLocked(revisionOf: Long, work: DagrLiveWork): Boolean {
        refreshLocked()
        return !closed && !paused && revisionOf == revision && nanoTime() - work.window.receivedNs <= 500_000_000L
    }

    /** RGB stage (or the whole inference when the processor is not staged). */
    private fun rgbStageSlotFullLocked() = rgbBackpressure && staged?.second is DagrLiveRgbStage

    private data class RgbFrameRequest(val revision: Long, val frame: OwnedRgbFrame,
        val roi: DagrLiveRoi, val receivedNs: Long, val captureNs: Long?)
    private data class RgbPrefetchJob(val request: RgbFrameRequest, val work: DagrLiveWork?,
        val ready: DagrLiveRgbFrameStage?)
    private var pendingRgbFrame: RgbFrameRequest? = null
    private val preparedRgbFrames=java.util.IdentityHashMap<OwnedRgbFrame,DagrLiveRgbFrameStage>()
    private var latestPreparedRgbFrame: OwnedRgbFrame? = null
    private var rgbOnlyResult: RgbDetectionObservation? = null
    private var rgbOnlyCompletedNs=0L
    private var nextRgbFrameNs=0L
    private var prefetchTimer: java.util.concurrent.ScheduledFuture<*>? = null
    private var prefetchTicket=0L
    private var prefetchRunning=false
    private var rgbFramesComputed=0L
    private var rgbFramesReplaced=0L
    private var rgbOnlyPublished=0L

    private fun clearRgbPrefetchLocked() {
        pendingRgbFrame=null;preparedRgbFrames.clear();latestPreparedRgbFrame=null
        rgbOnlyResult=null;rgbOnlyCompletedNs=0L;nextRgbFrameNs=0L
        if(!prefetchRunning) {
            prefetchTicket++;prefetchTimer?.cancel(false);prefetchTimer=null
            if(prefetchRgb)rgbScheduled=false
        }
    }

    private fun trimPreparedRgbLocked() {
        val keepFrame=pairedPrefixImage?.frame
        val pendingFrame=pending?.second?.frame
        val it=preparedRgbFrames.keys.iterator()
        while(it.hasNext()) {
            val f=it.next()
            if(f !== latestPreparedRgbFrame && f !== keepFrame && f !== pendingFrame)it.remove()
        }
    }

    private fun frameAdmissibleLocked(r:RgbFrameRequest):Boolean {
        refreshLocked()
        return !closed && !paused && error==null && r.revision==revision &&
            r.roi==roi && nanoTime()-r.receivedNs in 0L..500_000_000L
    }

    /** One replaceable RGB request, one event-prefix request, and the existing single
     * RGB worker. A waiting frame-rate timer never delays an already-ready event prefix. */
    private fun scheduleInterframeRgbLocked() {
        if(closed || paused || error!=null)return
        // No model operation occurs here. Immutable, completed RGB arrays can be
        // handed to the independent event worker even while the CNN worker is busy.
        if(readyRgbEvents && nextInferenceNs<=nanoTime()) {
            val candidate=pending?.takeUnless { rgbStageSlotFullLocked() }
            val ready=candidate?.second?.let { w -> preparedRgbFrames[w.frame]?.takeIf { it.roi==w.roi } }
            if(candidate!=null && ready!=null && admissibleLocked(candidate.first,candidate.second)) {
                pending=null
                val now=nanoTime()
                val output=DagrLiveRgbStage(candidate.second,ready.input,ready.image,
                    now,now,now,ready.qnnPostRunMode,true,ready.readyNs)
                rgbStagesPrepared++
                if(staged!=null) { droppedWindows++;windowsReplaced++;stagedReplaced++ }
                staged=candidate.first to output
                scheduleEventLocked();trimPreparedRgbLocked()
            }
        }
        if(prefetchRunning)return
        val work=pending?.second?.takeUnless { rgbStageSlotFullLocked() }
        val frame=pendingRgbFrame
        if(work==null && frame==null)return
        val ready=work?.let { w -> preparedRgbFrames[w.frame]?.takeIf { it.roi==w.roi } }
        val workAt=if(work==null)Long.MAX_VALUE else if(ready!=null)nextInferenceNs
            else maxOf(nextInferenceNs,nextRgbFrameNs)
        val frameAt=if(frame==null)Long.MAX_VALUE else maxOf(nextInferenceNs,nextRgbFrameNs)
        val delay=(minOf(workAt,frameAt)-nanoTime()).coerceAtLeast(0L)
        // A queued callback may have started waiting for this lock. Its ticket prevents
        // it from consuming a request after cancellation/replacement.
        prefetchTicket++;val ticket=prefetchTicket
        prefetchTimer?.cancel(false)
        rgbScheduled=true
        prefetchTimer=rgbWorker.schedule({
            val job=synchronized(lock) {
                if(ticket!=prefetchTicket)return@schedule
                prefetchTimer=null;refreshLocked()
                if(closed || paused || error!=null || nextInferenceNs>nanoTime()) {
                    rgbScheduled=false;scheduleRgbLocked();return@schedule
                }
                val candidate=pending?.takeUnless { rgbStageSlotFullLocked() }
                val cached=candidate?.second?.let { w -> preparedRgbFrames[w.frame]?.takeIf { it.roi==w.roi } }
                val canPrepare=nanoTime()>=nextRgbFrameNs
                val chosen=if(candidate!=null && (cached!=null || canPrepare)) {
                    pending=null
                    val w=candidate.second
                    RgbPrefetchJob(RgbFrameRequest(candidate.first,w.frame,w.roi,w.rgbReceivedNs,w.rgbCaptureHostNs),w,cached)
                } else if(canPrepare && pendingRgbFrame!=null) {
                    RgbPrefetchJob(pendingRgbFrame!!.also { pendingRgbFrame=null },null,null)
                } else null
                if(chosen==null) {
                    rgbScheduled=false;scheduleRgbLocked();return@schedule
                }
                prefetchRunning=true;chosen
            }
            try {
                val valid=synchronized(lock) { frameAdmissibleLocked(job.request) &&
                    (job.work==null || admissibleLocked(job.request.revision,job.work)) }
                if(valid) {
                    if(processor==null)processor=factory()
                    // Loading the model does not make an old request fresh again.
                    if(synchronized(lock) { frameAdmissibleLocked(job.request) &&
                            (job.work==null || admissibleLocked(job.request.revision,job.work)) }) {
                        val p=processor as? DagrLiveRgbPrefetchInference
                            ?: error("Independent RGB mode requires a prefetch-capable processor")
                        var computed=false
                        val readyFrame=job.ready ?: run {
                            val start=nanoTime()
                            synchronized(lock) { nextRgbFrameNs=start+50_000_000L }
                            val r=p.prepareRgbFrame(job.request.frame,job.request.roi)
                            computed=true
                            synchronized(lock) {
                                nextInferenceNs=maxOf(nextInferenceNs,nanoTime()+cooldownNs(nanoTime()-start).coerceIn(0L,1_000_000_000L))
                            }
                            r
                        }
                        check(readyFrame.frame === job.request.frame && readyFrame.roi==job.request.roi)
                        synchronized(lock) {
                            refreshLocked()
                            if(!closed && !paused && job.request.revision==revision) {
                                if(computed) {
                                    rgbFramesComputed++
                                    preparedRgbFrames[readyFrame.frame]=readyFrame
                                    if(latestPreparedRgbFrame?.timestampNs?.let { it<=readyFrame.frame.timestampNs } != false)
                                        latestPreparedRgbFrame=readyFrame.frame
                                    if(rgbOnlyResult?.timestampNs?.let { it<=readyFrame.observation.timestampNs } != false) {
                                        rgbOnlyResult=readyFrame.observation;rgbOnlyCompletedNs=nanoTime();rgbOnlyPublished++
                                        runCatching { onRgbPublished(readyFrame.observation,rgbOnlyCompletedNs) }
                                    }
                                    if(pendingRgbFrame?.frame === readyFrame.frame)pendingRgbFrame=null
                                }
                                if(job.work!=null) {
                                    val now=nanoTime()
                                    val output=DagrLiveRgbStage(job.work,readyFrame.input,readyFrame.image,
                                        now,now,now,readyFrame.qnnPostRunMode,true,readyFrame.readyNs)
                                    rgbStagesPrepared++
                                    if(staged!=null) { droppedWindows++;windowsReplaced++;stagedReplaced++ }
                                    staged=job.request.revision to output
                                    scheduleEventLocked()
                                }
                                trimPreparedRgbLocked()
                            }
                        }
                    } else synchronized(lock) { if(job.work!=null) {droppedWindows++;windowsStale++} }
                } else synchronized(lock) { if(job.work!=null) {droppedWindows++;windowsStale++} }
            } catch(t:Throwable) {
                synchronized(lock) { if(!closed && job.request.revision==revision) {error="DAGr：${t.message}";result=null} }
            } finally {
                synchronized(lock) {prefetchRunning=false;rgbScheduled=false;scheduleRgbLocked()}
            }
        },delay,TimeUnit.NANOSECONDS)
    }

    private fun scheduleRgbLocked() {
        if(prefetchRgb) {scheduleInterframeRgbLocked();return}
        if (closed || paused || rgbScheduled || pending == null || error != null || rgbStageSlotFullLocked()) return
        rgbScheduled = true
        val delayNs = (nextInferenceNs - nanoTime()).coerceAtLeast(0L)
        rgbWorker.schedule({
            val task = synchronized(lock) {
                refreshLocked()
                // The event worker may extend the rest deadline AFTER this timer was queued.
                // Keep the latest pending window replaceable while waiting for that deadline.
                if (closed || paused || error != null || nextInferenceNs > nanoTime() || rgbStageSlotFullLocked()) {
                    rgbScheduled = false
                    scheduleRgbLocked()
                    return@schedule
                }
                pending.also { pending = null }
            }
            if (task != null) {
                try {
                    if (synchronized(lock) { admissibleLocked(task.first, task.second) }) {
                        if (processor == null) processor = factory()
                        // Model loading may take seconds. Do not run the old window after it completes.
                        if (synchronized(lock) { admissibleLocked(task.first, task.second) }) {
                            val p = processor!!
                            val startedNs = nanoTime()
                            val output: Any = profileCall(if (p is DagrLiveStagedInference) "rgb_call" else "combined_call",
                                task.second.window.startUs) {
                                if (p is DagrLiveStagedInference) p.prepareRgb(task.second) else p.process(task.second)
                            }
                            synchronized(lock) {
                                if (p is DagrLiveStagedInference) rgbStagesPrepared++
                                refreshLocked()
                                if (!closed && task.first == revision) {
                                    if (staged != null) { droppedWindows++; windowsReplaced++; stagedReplaced++ }
                                    staged = task.first to output
                                    if (p !is DagrLiveStagedInference)
                                        nextInferenceNs = nanoTime() + cooldownNs(nanoTime()-startedNs).coerceIn(0L,1_000_000_000L)
                                    scheduleEventLocked()
                                }
                            }
                        } else synchronized(lock) { droppedWindows++; windowsStale++ }
                    } else synchronized(lock) { droppedWindows++; windowsStale++ }
                } catch (t: Throwable) {
                    synchronized(lock) { if (!closed && task.first == revision) { error = "DAGr：${t.message}"; result = null } }
                }
            }
            synchronized(lock) { rgbScheduled = false; scheduleRgbLocked() }
        }, delayNs, TimeUnit.NANOSECONDS)
    }

    /** Event stage: event branch + fusion + decode of the staged window, then publication. */
    private fun scheduleEventLocked() {
        if (closed || eventScheduled || staged == null || error != null) return
        eventScheduled = true
        eventWorker.execute {
            val task = synchronized(lock) {
                staged.also {
                    staged = null
                    // Freeing the single slot must immediately permit RGB/event overlap.
                    if (rgbBackpressure && it?.second is DagrLiveRgbStage) scheduleRgbLocked()
                }
            }
            if (task != null) {
                try {
                    val p = processor
                    val stage = task.second
                    val output: DagrLiveResult? = when {
                        stage is DagrLiveResult -> stage
                        p is DagrLiveStagedInference && stage is DagrLiveRgbStage -> {
                            if (synchronized(lock) { admissibleLocked(task.first, stage.work) }) {
                                val startedNs = nanoTime()
                                val r = profileCall("event_call", stage.work.window.startUs) { p.processEvents(stage) }
                                synchronized(lock) {
                                    // Rest according to the whole window's work: RGB stage plus event stage.
                                    val processed = (stage.imageDoneNs - stage.beginNs) + (nanoTime() - startedNs)
                                    nextInferenceNs = nanoTime() + cooldownNs(processed).coerceIn(0L,1_000_000_000L)
                                }
                                r
                            } else { synchronized(lock) { droppedWindows++; windowsStale++ }; null }
                        }
                        else -> error("Staged output does not match the processor")
                    }
                    if (output != null) {
                        val publishStart = if (detailedProfiling) nanoTime() else null
                        val publishCpuStart = profileCpu()
                        var lockAcquired: Long? = null
                        var published: Long? = null
                        synchronized(lock) {
                            if (detailedProfiling) lockAcquired = nanoTime()
                            refreshLocked()
                            windowsProcessed++
                            if (!closed && task.first == revision) {
                                result = output; completedNs = nanoTime()
                                runCatching { onEventPublished(output,completedNs) }
                                if (detailedProfiling) published = completedNs
                            }
                        }
                        if (detailedProfiling) {
                            val cpuEnd = profileCpu(); val end = nanoTime()
                            profileLog("result_publish", output.event.windowStartTimestampUs, listOf(
                                "hostStartNs" to publishStart, "hostEndNs" to end, "publishedNs" to published,
                                "wallNs" to profileDuration(publishStart, end),
                                "lockWaitNs" to profileDuration(publishStart, lockAcquired),
                                "threadCpuNs" to profileDuration(publishCpuStart, cpuEnd),
                                "published" to (published != null), "overlapsOtherWorkers" to true,
                                "includesOverlayOrDisplay" to false))
                        }
                    }
                } catch (t: Throwable) {
                    synchronized(lock) { if (!closed && task.first == revision) { error = "DAGr：${t.message}"; result = null } }
                }
            }
            synchronized(lock) { eventScheduled = false; scheduleEventLocked(); scheduleRgbLocked() }
        }
    }

    fun snapshot(): IndependentCameraView = synchronized(lock) {
        val waiting = refreshLocked()
        if (waiting != null) return@synchronized IndependentCameraView(
            if (closed) AlgorithmPhase.OFF else AlgorithmPhase.LOADING, waiting)
        val meta = metadata ?: IndependentCameraView(AlgorithmPhase.LOADING, "等待 RGB 分析帧")
        if (roi == null) return@synchronized meta.copy(message = "DAGr 未推理 · 请设置两路共同 ROI")
        if (error != null) return@synchronized meta.copy(phase = AlgorithmPhase.ERROR, message = error!!)
        val now = nanoTime()
        val r = result?.takeIf { now - completedNs in 0..DISPLAY_AGE_NS }
        val rgbFresh=rgbOnlyResult?.takeIf { now-rgbOnlyCompletedNs in 0..DISPLAY_AGE_NS }
        if(r==null && rgbFresh!=null) return@synchronized IndependentCameraView(AlgorithmPhase.RUNNING,
            "DAGr RGB ${rgbFresh.detections.size}框 · 等待事件更新",rgbFresh,null)
        val skips = droppedWindows + builder.rejectedWindows
        val counters = "跳窗 $skips · 丢批 ${droppedBatches + rejectedBatches}"
        if (r == null) {
            val recentIssue = lastInputIssue?.takeIf { now - lastInputIssueNs in 0..DISPLAY_AGE_NS }
            val reason = when {
                recentIssue != null -> recentIssue.message
                rgbScheduled || eventScheduled -> "正在加载/推理，尚无新结果"
                ring.queuedBatches > 0 -> "正在组窗"
                !hasEventInput || now - lastEventArrivalNs !in 0..DISPLAY_AGE_NS -> "等待新事件数据"
                else -> "等待完整窗口"
            }
            val expired = if (result != null) "上次结果已过期 · " else ""
            return@synchronized meta.copy(message = "DAGr $expired$reason · $counters · 累计超量 ${builder.rejectedWindows}")
        }
        val empty = if (r.event.detections.isEmpty()) "（本窗未检测到目标）" else ""
        IndependentCameraView(AlgorithmPhase.RUNNING,
            "DAGr 融合 ${r.event.detections.size}框$empty · ${r.processingNs / 1_000_000}ms\n$counters",
            if(rgbFresh!=null && rgbFresh.timestampNs>r.rgb.timestampNs)rgbFresh else r.rgb, r.event)
    }

    private fun refreshLocked(): String? {
        if (closed) return "DAGr 已关闭"
        val event = eventSource(); val rgb = rgbSource()
        val waiting = when {
            !event.active -> "DAGr 等待事件相机"
            !rgb.active -> "DAGr 等待 RGB 相机"
            event.geometry != SensorGeometry(1280, 720) -> "DAGr 当前仅支持 1280×720 事件来源"
            event.generation <= 0 || rgb.generation <= 0 -> "等待来源信息"
            else -> null
        }
        val next = if (waiting == null) event.generation to rgb.generation else null
        if (next != sources) { invalidateLocked(); roi = null; sources = next }
        val nowPaused = !canProcess()
        if (nowPaused != paused) {
            // Pause invalidates work, not a manual ROI belonging to unchanged sensors.
            invalidateLocked(); paused = nowPaused
        }
        return if (paused) "DAGr 已暂停 · 降温或解除暂停后自动恢复" else waiting
    }
    private fun invalidateLocked() {
        revision++; ring.dropQueued(); pending = null; staged = null; result = null; error = null
        clearRgbPrefetchLocked()
        images.clear(); imageBytes = 0; metadata = null; pairedPrefixEpoch=null; pairedPrefixImage=null
        lastInputIssue = null; hasEventInput = false
    }
    override fun close() = synchronized(lock) {
        if (closed) return@synchronized
        closed = true; invalidateLocked(); roi = null
        inputWorker.execute { ended.countDown() }
        // The RGB worker drains first (it may still be creating or using the processor), then
        // the event worker, which may still be using the Vulkan side, closes it.
        rgbWorker.execute {
            try { eventWorker.execute { try { processor?.close(); processor = null } finally { ended.countDown() } }; eventWorker.shutdown() }
            finally { ended.countDown() }
        }
        inputWorker.shutdown(); rgbWorker.shutdown()
    }
    fun awaitClosed(timeout: Long, unit: TimeUnit): Boolean = ended.await(timeout, unit)
    companion object {
        private const val MAX_IMAGE_BYTES = 16L * 1024 * 1024
        private const val DISPLAY_AGE_NS = 1_000_000_000L
    }
}
