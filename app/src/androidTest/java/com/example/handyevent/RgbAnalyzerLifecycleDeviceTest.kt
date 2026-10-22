package com.example.handyevent

import androidx.camera.core.ImageProxy
import androidx.camera.core.ImageInfo
import android.graphics.Rect
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.lang.reflect.Proxy

/** The idle/cancelled path must release CameraX buffers without even reading a plane. */
@RunWith(AndroidJUnit4::class)
class RgbAnalyzerLifecycleDeviceTest {
    private class UnreadImage {
        var closes = 0
        var accesses = 0
        val proxy = Proxy.newProxyInstance(ImageProxy::class.java.classLoader,
            arrayOf(ImageProxy::class.java)) { _, method, _ ->
            if (method.name == "close") { closes++; null }
            else { accesses++; throw AssertionError("Unexpected image access: ${method.name}") }
        } as ImageProxy
    }

    @Test
    fun previewWithNoConsumersClosesWithoutCopyingPixels() {
        val image = UnreadImage()
        val repo = RgbCameraRepository.get()
        assertFalse(repo.hasColorFrameListeners)
        repo.createAnalyzer(retainLatestGrayFrame = false).analyze(image.proxy)
        assertEquals(1, image.closes)
        assertEquals(0, image.accesses)
    }

    @Test
    fun cancelledSessionClosesEvenWithAColorSubscriber() {
        val image = UnreadImage()
        val repo = RgbCameraRepository.get()
        var delivered = false
        val listener = RgbCameraRepository.ColorFrameListener { delivered = true }
        repo.addColorFrameListener(listener)
        try {
            repo.createAnalyzer(streamGeneration = 12L, retainLatestGrayFrame = false,
                isActive = { false }).analyze(image.proxy)
        } finally { repo.removeColorFrameListener(listener) }
        assertFalse(delivered)
        assertEquals(1, image.closes)
        assertEquals(0, image.accesses)
    }

    @Test fun sharedViewportMetadataDoesNotReadPixelPlanes() {
        val repo = RgbCameraRepository.get()
        assertFalse(repo.hasColorFrameListeners)
        var planesRead = 0
        var closes = 0
        var delivered: RgbRoiMetadata? = null
        val info = Proxy.newProxyInstance(ImageInfo::class.java.classLoader, arrayOf(ImageInfo::class.java)) { _, method, _ ->
            when (method.name) {
                "getTimestamp" -> 123L
                "getRotationDegrees" -> 90
                else -> throw AssertionError("Unexpected metadata read: ${method.name}")
            }
        } as ImageInfo
        val image = Proxy.newProxyInstance(ImageProxy::class.java.classLoader, arrayOf(ImageProxy::class.java)) { _, method, _ ->
            when (method.name) {
                "getWidth" -> 640
                "getHeight" -> 480
                "getCropRect" -> Rect(80, 40, 560, 440)
                "getImageInfo" -> info
                "close" -> { closes++; null }
                "getPlanes" -> { planesRead++; throw AssertionError("Metadata must not read image planes") }
                else -> throw AssertionError("Unexpected image read: ${method.name}")
            }
        } as ImageProxy
        val listener = RgbCameraRepository.RoiMetadataListener { delivered = it }
        repo.addRoiMetadataListener(listener)
        try {
            repo.createAnalyzer(timestampSource = RgbTimestampSource.REALTIME, streamGeneration = 12,
                retainLatestGrayFrame = false, sharedPreviewViewPort = true, cameraId = "camera-test").analyze(image)
        } finally { repo.removeRoiMetadataListener(listener) }
        val metadata = requireNotNull(delivered) { "Actual metadata callback must run" }
        assertEquals(12L, metadata.streamGeneration); assertEquals(123L, metadata.timestampNs)
        assertEquals(RgbTimestampSource.REALTIME, metadata.timestampSource)
        assertEquals(RgbRoiGeometry(SensorGeometry(640, 480), 80, 40, 480, 400, 90, "camera-test"), metadata.geometry)
        assertNotNull(metadata.previewTransform)
        assertEquals(0, planesRead); assertEquals(1, closes)
    }
}
