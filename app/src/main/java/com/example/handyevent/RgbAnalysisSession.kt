package com.example.handyevent

import android.hardware.camera2.CameraCharacteristics
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraInfo
import androidx.camera.core.ImageAnalysis
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/** One preview binding, one bounded CameraX analyzer, and one owned executor. */
internal class RgbAnalysisSession : AutoCloseable {
    val streamGeneration: Long = nextGeneration.incrementAndGet()
    val analysis: ImageAnalysis = ImageAnalysis.Builder()
        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
        .build()
    private val active = AtomicBoolean(true)
    private val executor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "rgb-analysis-$streamGeneration")
    }
    private var attached = false

    /** Call on the main thread after binding, so the clock belongs to the actual camera. */
    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    fun attach(cameraInfo: CameraInfo, sharedPreviewViewPort: Boolean = false) {
        check(active.get() && !attached)
        val source = runCatching {
            Camera2CameraInfo.from(cameraInfo).getCameraCharacteristic(
                CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE
            )
        }.getOrNull()
        val timestampSource = if (source == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME)
            RgbTimestampSource.REALTIME else RgbTimestampSource.UNKNOWN
        val repository = RgbCameraRepository.get()
        val cameraId = runCatching { Camera2CameraInfo.from(cameraInfo).cameraId }.getOrDefault("")
        check(repository.analysisStarted(streamGeneration, timestampSource)) { "A newer RGB binding is active" }
        try {
            analysis.setAnalyzer(executor, repository.createAnalyzer(
                timestampSource, streamGeneration, retainLatestGrayFrame = false,
                sharedPreviewViewPort = sharedPreviewViewPort,
                cameraId = cameraId,
                isActive = { active.get() }
            ))
        } catch (t: Throwable) {
            repository.analysisStopped(streamGeneration)
            throw t
        }
        attached = true
    }

    /** Pending work closes its ImageProxy and stops publishing; no UI-thread join. */
    override fun close() {
        if (!active.getAndSet(false)) return
        RgbCameraRepository.get().analysisStopped(streamGeneration)
        analysis.clearAnalyzer()
        executor.shutdown()
    }

    private companion object { val nextGeneration = AtomicLong() }
}
