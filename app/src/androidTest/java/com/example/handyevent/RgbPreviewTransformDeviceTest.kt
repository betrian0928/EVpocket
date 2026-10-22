package com.example.handyevent

import android.graphics.Matrix
import android.graphics.Rect
import android.util.Size
import androidx.camera.core.ImageProxy
import androidx.camera.view.transform.OutputTransform
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.lang.reflect.Proxy

/** Synthetic coordinate landmarks, independent of detector output or captured camera pixels. */
@RunWith(AndroidJUnit4::class)
class RgbPreviewTransformDeviceTest {
    private fun source(crop: Rect = Rect(80, 40, 560, 440)): RgbPreviewTransform {
        val image = Proxy.newProxyInstance(ImageProxy::class.java.classLoader,
            arrayOf(ImageProxy::class.java)) { _, method, _ ->
            when (method.name) {
                "getWidth" -> 640
                "getHeight" -> 480
                "getCropRect" -> crop
                else -> throw AssertionError("Transform read unexpected image data: ${method.name}")
            }
        } as ImageProxy
        return RgbPreviewTransform.capture(image)
    }

    private fun target(values: FloatArray) = OutputTransform(
        Matrix().also { it.setValues(values) }, Size(480, 400))

    private fun observation(transform: RgbPreviewTransform? = source(),
        box: AlgorithmBox = AlgorithmBox(128f, 120f, 224f, 240f)) = RgbDetectionObservation(
        7L, 100L, RgbTimestampSource.REALTIME, SensorGeometry(640, 480),
        listOf(AlgorithmDetection(1, "pedestrian", 0.8f, box)), 20L, transform)

    private fun assertBox(expected: FloatArray, actual: AlgorithmBox) {
        assertArrayEquals(expected, floatArrayOf(actual.x1, actual.y1, actual.x2, actual.y2), 0.002f)
    }

    @Test fun cropOffsetAndQuarterTurnsMapAsymmetricLandmarkCorrectly() {
        // Canonical [-1,1] ViewPort to display matrices, with independently hand-computed boxes.
        val matrices = listOf(
            floatArrayOf(240f, 0f, 240f, 0f, 200f, 200f, 0f, 0f, 1f),
            floatArrayOf(0f, -200f, 200f, 240f, 0f, 240f, 0f, 0f, 1f),
            floatArrayOf(-240f, 0f, 240f, 0f, -200f, 200f, 0f, 0f, 1f),
            floatArrayOf(0f, 200f, 200f, -240f, 0f, 240f, 0f, 0f, 1f))
        val boxes = listOf(floatArrayOf(48f, 80f, 144f, 200f),
            floatArrayOf(200f, 48f, 320f, 144f), floatArrayOf(336f, 200f, 432f, 320f),
            floatArrayOf(80f, 336f, 200f, 432f))
        for (turn in 0..3) {
            val width = if (turn % 2 == 0) 480 else 400
            val height = if (turn % 2 == 0) 400 else 480
            val mapped = RgbPreviewMapper.map(observation(), target(matrices[turn]), 7, width, height)
            assertEquals(1, mapped.size)
            assertEquals("pedestrian", mapped.single().label)
            assertBox(boxes[turn], mapped.single().box)
        }
    }

    @Test fun centerCropClipsAndRejectsMissingOrOldSourceMetadata() {
        // The upright 480x400 crop fills 240x240: scale .6 with 24 px cropped on each side.
        val view = target(floatArrayOf(144f, 0f, 120f, 0f, 120f, 120f, 0f, 0f, 1f))
        val frame = observation(box = AlgorithmBox(80f, 40f, 560f, 440f))
        assertBox(floatArrayOf(0f, 0f, 240f, 240f),
            RgbPreviewMapper.map(frame, view, 7, 240, 240).single().box)
        assertTrue(RgbPreviewMapper.map(frame, view, 8, 240, 240).isEmpty())
        assertTrue(RgbPreviewMapper.map(frame, view, 0, 240, 240).isEmpty())
        assertTrue(RgbPreviewMapper.map(frame, null, 7, 240, 240).isEmpty())
        assertTrue(RgbPreviewMapper.map(observation(null), view, 7, 240, 240).isEmpty())
        assertTrue(RgbPreviewMapper.map(observation(box = AlgorithmBox(0f, 0f, 1f, 1f)),
            view, 7, 240, 240).isEmpty())
        assertTrue(RgbPreviewMapper.map(observation(box = AlgorithmBox(Float.NaN, 1f, 5f, 8f)),
            view, 7, 240, 240).isEmpty())
    }

    @Test fun capturedTransformDoesNotRetainMutableCameraOrConsumerMatrices() {
        val crop = Rect(80, 40, 560, 440)
        val transform = source(crop)
        crop.offset(100, 100)
        transform.toOutputTransform().matrix.reset()
        val view = target(floatArrayOf(240f, 0f, 240f, 0f, 200f, 200f, 0f, 0f, 1f))
        assertBox(floatArrayOf(48f, 80f, 144f, 200f),
            RgbPreviewMapper.map(observation(transform), view, 7, 480, 400).single().box)
    }
}
