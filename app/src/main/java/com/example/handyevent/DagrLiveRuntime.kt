package com.example.handyevent

import android.content.Context
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.StateFlow
import java.util.concurrent.TimeUnit

/** Production subscriptions for the FULL DAGr model selected on the main screen. */
internal class DagrLiveRuntime(context: Context, private val suspended: StateFlow<Boolean>,
    skipOverflowMapping: Boolean = false, rgbBackpressure: Boolean = false) : AutoCloseable {
    private val events = EventStreamRepository.get()
    private val images = RgbCameraRepository.get()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val lock = Any()
    private var closed = false
    private val session = DagrLiveSession({ DagrLiveProcessor(context.applicationContext, interframe=true) },
        { events.sourceState.value }, { images.analysisSource.value }, { !suspended.value },
        cooldownNs = { DagrThermalPolicy.restNs(it) },
        captureHostNs = { frame,arrival -> DagrRgbCaptureClock.toHostNs(frame.timestampSource,
            frame.timestampNs,arrival,android.os.SystemClock.elapsedRealtimeNanos()) },
        logger = { android.util.Log.i("DagrLive", it) },
        // 2026-09-07 actual recording: ROI lookup preserves every complete-window hash
        // and counter; 40 paired runs cut builder time 222.3 -> 105.1 ms over 4.7M events.
        // Keep the Kotlin window semantics and the independent arithmetic reference.
        nativeInput = false, roiLookup = true, skipOverflowMapping = skipOverflowMapping, rgbBackpressure = rgbBackpressure,
        detailedProfiling = DagrDiagnostics.enabled(context), interframePeriodUs=10_000L,prefetchRgb=true,readyRgbEvents=true)
    private val colorListener: RgbCameraRepository.ColorFrameListener = RgbCameraRepository.ColorFrameListener {
        session.offerRgb(it)
        refresh() // A changed image geometry can invalidate the ROI inside offerRgb().
    }
    private val metadataListener: RgbCameraRepository.RoiMetadataListener = RgbCameraRepository.RoiMetadataListener {
        session.offerRgbMetadata(it.observation())
        refresh()
    }
    private val rgbSubscriptions: DagrRgbSubscriptions = DagrRgbSubscriptions(
        metadata = { enabled -> if (enabled) images.addRoiMetadataListener(metadataListener)
            else images.removeRoiMetadataListener(metadataListener) },
        color = { enabled -> if (enabled) images.addColorFrameListener(colorListener)
            else images.removeColorFrameListener(colorListener) },
    )
    private val eventListener = EventStreamRepository.SourceEventListener { xyp, ts, count, source ->
        session.offerEvents(xyp, ts, count, source)
    }
    init {
        events.addSourceEventListener(eventListener)
        scope.launch { events.sourceState.collect { refresh() } }
        scope.launch { images.analysisSource.collect { refresh() } }
        scope.launch { suspended.collect { refresh() } }
        refresh()
    }
    private fun refresh(): Unit = synchronized(lock) {
        if (closed) return@synchronized
        rgbSubscriptions.update(session.rgbDemand())
    }
    fun snapshot(): IndependentCameraView {
        refresh()
        return session.snapshot().let { it.copy(message=it.message+" · "+DagrThermalPolicy.label()) }
    }
    fun setRoi(roi: DagrLiveRoi?) { session.setRoi(roi); refresh() }
    fun inputStats() = session.inputStats()
    override fun close() = synchronized(lock) {
        if (closed) return@synchronized
        closed = true; session.close()
        rgbSubscriptions.close()
        events.removeSourceEventListener(eventListener)
        scope.cancel()
    }
    fun awaitClosed(timeout: Long, unit: TimeUnit) = session.awaitClosed(timeout, unit)
}
