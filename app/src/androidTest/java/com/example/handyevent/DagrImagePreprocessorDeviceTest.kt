package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Small native OpenCV fixtures: no model, camera, calibration file or network is required. */
@RunWith(AndroidJUnit4::class)
class DagrImagePreprocessorDeviceTest {
    @Test
    fun bgrPlanesFollowThePinnedCheckpointInputOrder() {
        val frame = frame(2, 1, intArrayOf(255, 0, 0, 0, 0, 255))
        val result = DagrImagePreprocessor.prepare(frame, DagrImageRoi.fullFrame(frame), 2, 1)
        assertArrayEquals(floatArrayOf(0f, 1f, 0f, 0f, 1f, 0f), result.bgrChw, 0f)
        assertArrayEquals(byteArrayOf(-1, 0, 0, 0, 0, -1), frame.copyRgbBytes())
        assertEquals(123_456L, result.timestampNs)
        assertEquals(RgbTimestampSource.UNKNOWN, result.timestampSource)
    }

    @Test
    fun cropAndRotationPreservePixelIdentityAndSourceCoordinates() {
        // After selecting columns 1..2: [red blue] becomes [red; blue] at 90 degrees CW.
        val frame = frame(3, 1, intArrayOf(0, 255, 0, 255, 0, 0, 0, 0, 255), rotation = 90)
        val result = DagrImagePreprocessor.prepare(frame, DagrImageRoi(1, 0, 2, 1), 1, 2)
        assertArrayEquals(floatArrayOf(0f, 1f, 0f, 0f, 1f, 0f), result.bgrChw, 0f)
        val source = result.transform.modelToSource(AlgorithmBox(0f, 0f, 1f, 1f))
        assertEquals(1f, source.x1, 0f)
        assertEquals(0f, source.y1, 0f)
        assertEquals(2f, source.x2, 0f)
        assertEquals(1f, source.y2, 0f)
    }

    @Test
    fun cubicResizeKeepsConstantColorAndNormalizesUint8Exactly() {
        val rgb = intArrayOf(17, 83, 201, 17, 83, 201, 17, 83, 201, 17, 83, 201)
        val frame = frame(2, 2, rgb)
        val result = DagrImagePreprocessor.prepare(frame, DagrImageRoi.fullFrame(frame))
        val pixels = DagrRgbRunner.MODEL_WIDTH * DagrRgbRunner.MODEL_HEIGHT
        assertEquals(pixels * 3, result.bgrChw.size)
        assertTrue(result.bgrChw.take(pixels).all { it == 201 / 255f })
        assertTrue(result.bgrChw.slice(pixels until 2 * pixels).all { it == 83 / 255f })
        assertTrue(result.bgrChw.drop(2 * pixels).all { it == 17 / 255f })
    }

    private fun frame(width: Int, height: Int, rgb: IntArray, rotation: Int = 0) =
        OwnedRgbFrame.takeOwnership(ByteArray(rgb.size) { rgb[it].toByte() }, width, height,
            width, height, 0, 0, rotation, 123_456L, RgbTimestampSource.UNKNOWN)
}
