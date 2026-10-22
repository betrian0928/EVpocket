package com.example.handyevent

import android.content.Context
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.StateFlow
import java.io.File
import java.util.concurrent.TimeUnit

/** Owns the real repository subscriptions for the selected dual detection mode. */
internal class IndependentCameraRuntime(context: Context, private val suspended: StateFlow<Boolean>) : AutoCloseable {
    private val events = EventStreamRepository.get()
    private val images = RgbCameraRepository.get()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val subscriptionLock = Any()
    private var closed = false
    private val session: IndependentCameraSession
    private val binding: IndependentCameraBinding
    private val colorListener: RgbCameraRepository.ColorFrameListener
    private val eventListener: EventStreamRepository.SourceEventListener

    init {
        val appContext = context.applicationContext
        val model = File(appContext.filesDir, "dagr-rgb/dagr_rgb.onnx")
        require(model.isFile) { "尚未安装 RGB 检测模型" }
        session = IndependentCameraSession(
            { DagrRgbObservationProcessor(model, DagrImageRoi::fullFrame) },
            { sink, failure -> EventDetector(appContext, sink, failure) })
        binding = IndependentCameraBinding(session, { events.sourceState.value }, { images.analysisSource.value },
            canProcess = { !suspended.value })
        colorListener = RgbCameraRepository.ColorFrameListener { binding.offerRgb(it) }
        eventListener = EventStreamRepository.SourceEventListener { xyp, ts, count, source ->
            binding.offerEvents(xyp, ts, count, source)
        }
        events.addSourceEventListener(eventListener)
        scope.launch { events.sourceState.collect { refreshSubscriptions() } }
        scope.launch { images.analysisSource.collect { refreshSubscriptions() } }
        scope.launch { suspended.collect { refreshSubscriptions() } }
        refreshSubscriptions()
    }

    private fun refreshSubscriptions() = synchronized(subscriptionLock) {
        if (closed) return@synchronized
        val source = events.sourceState.value
        if (!suspended.value && source.active && source.geometry == SensorGeometry(1280, 720) && images.analysisSource.value.active)
            images.addColorFrameListener(colorListener)
        else images.removeColorFrameListener(colorListener)
        binding.snapshot()
    }

    fun snapshot(): IndependentCameraView = binding.snapshot()

    override fun close() = synchronized(subscriptionLock) {
        if (closed) return@synchronized
        closed = true
        // Stop admission first, then detach listeners; callbacks already entered see a closed binding.
        binding.close()
        images.removeColorFrameListener(colorListener)
        events.removeSourceEventListener(eventListener)
        scope.cancel()
    }

    fun awaitClosed(timeout: Long, unit: TimeUnit): Boolean = session.awaitClosed(timeout, unit)
}
