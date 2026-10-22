package com.example.handyevent

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

internal data class RgbDetectionObservation(
    val streamGeneration: Long,
    val timestampNs: Long,
    val timestampSource: RgbTimestampSource,
    val geometry: SensorGeometry,
    val detections: List<AlgorithmDetection>,
    val processingNs: Long,
    val previewTransform: RgbPreviewTransform? = null,
)

internal interface RgbObservationProcessor : AutoCloseable {
    fun process(frame: OwnedRgbFrame): RgbDetectionObservation
}

/** Independent observations, deliberately without cross-camera IDs or implicit spatial fusion. */
internal data class IndependentCameraState(
    val revision: Long = 0,
    val eventGeneration: Long = 0,
    val rgbGeneration: Long = 0,
    val eventPhase: AlgorithmPhase = AlgorithmPhase.OFF,
    val rgbPhase: AlgorithmPhase = AlgorithmPhase.OFF,
    val event: AlgorithmFrame? = null,
    val rgb: RgbDetectionObservation? = null,
    val eventError: String? = null,
    val rgbError: String? = null,
    val rgbReplaced: Long = 0,
    val eventReplaced: Long = 0,
    val eventBatchesProcessed: Long = 0,
    /** Host completion times, for display expiry only; never substitutes for sensor timestamps. */
    val rgbCompletedNs: Long = 0,
    val eventCompletedNs: Long = 0,
)

/**
 * Two independent inference branches. Input callbacks copy/retain bounded data and return;
 * model loading and computation stay on owned workers. A source owner must call resetStreams
 * on reconnect/re-init and supply the correct source generation with each batch/frame.
 * This class neither opens sensors nor estimates synchronization or instance association.
 * A latest-only event mailbox may drop whole pending batches; replacement counts are exposed.
 * Detector accuracy under those drops is not established by this lifecycle contract.
 */
internal class IndependentCameraSession(
    private val rgbFactory: () -> RgbObservationProcessor,
    private val eventFactory: ((AlgorithmFrame) -> Unit, (Long, Throwable) -> Unit) -> EventAlgorithmProcessor,
    private val eventCapacity: Int = LatestEventBatchMailbox.DEFAULT_CAPACITY,
    private val maxRgbBytes: Long = 16L * 1024 * 1024,
    private val nanoTime: () -> Long = System::nanoTime,
) : AutoCloseable {
    private val lock = Any()
    private val rgbWorker = Executors.newSingleThreadExecutor { Thread(it, "independent-rgb") }
    private val eventWorker = Executors.newSingleThreadExecutor { Thread(it, "independent-event") }
    private val eventMailbox = LatestEventBatchMailbox(eventCapacity)
    private val closedWorkers = CountDownLatch(2)
    private val mutableState = MutableStateFlow(IndependentCameraState())
    val state: StateFlow<IndependentCameraState> = mutableState.asStateFlow()
    private var closed = false
    private var pendingRgb: OwnedRgbFrame? = null
    private var newestRgbTimestamp: Long? = null
    private var rgbScheduled = false
    private var eventScheduled = false
    // Each processor is used/closed only on its own worker (event callbacks have their own thread).
    private var rgbProcessor: RgbObservationProcessor? = null
    private var eventProcessor: EventAlgorithmProcessor? = null

    init { require(maxRgbBytes > 0L) }

    /** Invalidate observations immediately on source loss; models can be reused after rebind. */
    fun stopStreams() = synchronized(lock) {
        if (closed) return@synchronized
        pendingRgb = null
        newestRgbTimestamp = null
        eventMailbox.clear()
        mutableState.value = IndependentCameraState(revision = mutableState.value.revision + 1)
    }

    fun resetStreams(eventGeneration: Long, rgbGeneration: Long) {
        require(eventGeneration > 0L && rgbGeneration > 0L)
        synchronized(lock) {
            check(!closed)
            val revision = mutableState.value.revision + 1
            pendingRgb = null
            newestRgbTimestamp = null
            eventMailbox.clear()
            mutableState.value = IndependentCameraState(revision, eventGeneration, rgbGeneration,
                AlgorithmPhase.LOADING, AlgorithmPhase.LOADING)
            rgbWorker.execute {
                if (!current(revision)) return@execute
                try {
                    if (rgbProcessor == null) rgbProcessor = rgbFactory()
                    synchronized(lock) {
                        if (current(revision)) {
                            mutableState.value = mutableState.value.copy(rgbPhase = AlgorithmPhase.RUNNING)
                            scheduleRgbLocked()
                        }
                    }
                } catch (t: Throwable) { failRgb(revision, t) }
            }
            eventWorker.execute {
                if (!current(revision)) return@execute
                try {
                    if (eventProcessor == null) eventProcessor = eventFactory(::publishEvent, ::failEvent)
                    eventProcessor!!.reset()
                    synchronized(lock) {
                        if (current(revision)) {
                            mutableState.value = mutableState.value.copy(eventPhase = AlgorithmPhase.RUNNING)
                            scheduleEventLocked()
                        }
                    }
                } catch (t: Throwable) { failEvent(revision, t) }
            }
        }
    }

    fun offerRgb(frame: OwnedRgbFrame): Boolean = synchronized(lock) {
        val s = mutableState.value
        if (closed || s.rgbPhase !in setOf(AlgorithmPhase.LOADING, AlgorithmPhase.RUNNING) ||
            frame.streamGeneration != s.rgbGeneration || frame.width.toLong() * frame.height * 3 > maxRgbBytes)
            return@synchronized false
        // Includes the in-flight frame: an empty pending slot does not make an older frame new.
        if (newestRgbTimestamp?.let { frame.timestampNs <= it } == true) return@synchronized false
        if (pendingRgb != null) mutableState.value = s.copy(rgbReplaced = s.rgbReplaced + 1)
        newestRgbTimestamp = frame.timestampNs
        pendingRgb = frame
        scheduleRgbLocked()
        true
    }

    fun offerEvents(xyp: IntArray, timestamps: IntArray, count: Int, sourceGeneration: Long): Boolean = synchronized(lock) {
        val s = mutableState.value
        if (closed || s.eventPhase !in setOf(AlgorithmPhase.LOADING, AlgorithmPhase.RUNNING) ||
            sourceGeneration != s.eventGeneration || count <= 0 || count > eventCapacity ||
            count > xyp.size || count > timestamps.size) return@synchronized false
        if (eventMailbox.hasPending()) mutableState.value = s.copy(eventReplaced = s.eventReplaced + 1)
        eventMailbox.offer(xyp, timestamps, count, s.revision)
        scheduleEventLocked()
        true
    }

    private fun scheduleRgbLocked() {
        if (closed || rgbScheduled || pendingRgb == null || mutableState.value.rgbPhase != AlgorithmPhase.RUNNING) return
        rgbScheduled = true
        val revision = mutableState.value.revision
        rgbWorker.execute {
            val work = synchronized(lock) {
                if (!current(revision) || mutableState.value.rgbPhase != AlgorithmPhase.RUNNING) null
                else pendingRgb?.also { pendingRgb = null }?.let { revision to it }
            }
            if (work != null) {
                try {
                    val result = rgbProcessor!!.process(work.second)
                    require(result.streamGeneration == work.second.streamGeneration &&
                        result.timestampNs == work.second.timestampNs && result.timestampSource == work.second.timestampSource)
                    require(result.geometry == SensorGeometry(work.second.sourceWidth, work.second.sourceHeight))
                    synchronized(lock) {
                        if (current(work.first)) mutableState.value = mutableState.value.copy(
                            rgb = result.copy(detections = result.detections.toList()), rgbCompletedNs = nanoTime())
                    }
                } catch (t: Throwable) { failRgb(work.first, t) }
            }
            synchronized(lock) { rgbScheduled = false; scheduleRgbLocked() }
        }
    }

    private fun scheduleEventLocked() {
        if (closed || eventScheduled || !eventMailbox.hasPending() || mutableState.value.eventPhase != AlgorithmPhase.RUNNING) return
        eventScheduled = true
        val revision = mutableState.value.revision
        eventWorker.execute {
            val batch = synchronized(lock) {
                // A drain queued before reset must not consume new input before processor.reset().
                if (current(revision) && mutableState.value.eventPhase == AlgorithmPhase.RUNNING)
                    eventMailbox.poll() else null
            }
            if (batch != null) {
                try {
                    if (current(batch.generation)) {
                        eventProcessor!!.processEvents(batch.xyp, batch.ts, batch.count, batch.generation)
                        synchronized(lock) {
                            if (current(batch.generation)) mutableState.value = mutableState.value.copy(
                                eventBatchesProcessed = mutableState.value.eventBatchesProcessed + 1)
                        }
                    }
                } catch (t: Throwable) { failEvent(batch.generation, t) }
                finally { eventMailbox.release(batch) }
            }
            synchronized(lock) { eventScheduled = false; scheduleEventLocked() }
        }
    }

    private fun publishEvent(frame: AlgorithmFrame) = synchronized(lock) {
        if (current(frame.streamGeneration) && mutableState.value.eventPhase == AlgorithmPhase.RUNNING) {
            mutableState.value = mutableState.value.copy(event = frame.copy(
                streamGeneration = mutableState.value.eventGeneration, detections = frame.detections.toList()),
                eventCompletedNs = nanoTime())
        }
    }
    private fun failRgb(revision: Long, t: Throwable) = synchronized(lock) {
        if (current(revision)) {
            pendingRgb = null
            mutableState.value = mutableState.value.copy(rgbPhase = AlgorithmPhase.ERROR, rgb = null,
                rgbError = "${t.javaClass.simpleName}: ${t.message}")
        }
    }
    private fun failEvent(revision: Long, t: Throwable) = synchronized(lock) {
        if (current(revision)) {
            eventMailbox.clear()
            mutableState.value = mutableState.value.copy(eventPhase = AlgorithmPhase.ERROR, event = null,
                eventError = "${t.javaClass.simpleName}: ${t.message}")
        }
    }
    private fun current(revision: Long): Boolean = synchronized(lock) { !closed && mutableState.value.revision == revision }

    override fun close() = synchronized(lock) {
        if (closed) return@synchronized
        closed = true
        pendingRgb = null
        eventMailbox.clear()
        mutableState.value = IndependentCameraState(revision = mutableState.value.revision + 1)
        rgbWorker.execute {
            try { rgbProcessor?.close(); rgbProcessor = null } finally { closedWorkers.countDown() }
        }
        eventWorker.execute {
            try { eventProcessor?.close(); eventProcessor = null } finally { closedWorkers.countDown() }
        }
        rgbWorker.shutdown()
        eventWorker.shutdown()
    }

    /** For teardown off the UI/worker threads; timeout does not force-release a native session. */
    fun awaitClosed(timeout: Long, unit: TimeUnit): Boolean = closedWorkers.await(timeout, unit)
}
