package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

class DagrImageTransformTest {
    @Test
    fun `explicit top430 DSEC crop maps back to the original source`() {
        val frame = frame(640, 480)
        val transform = DagrImageTransform.fromFrame(frame, DagrImageRoi(0, 0, 640, 430), 320, 215)
        assertBox(AlgorithmBox(100f, 40f, 300f, 200f),
            transform.modelToSource(AlgorithmBox(50f, 20f, 150f, 100f)))
        assertBox(AlgorithmBox(0f, 0f, 640f, 430f),
            transform.modelToSource(AlgorithmBox(0f, 0f, 320f, 215f)))
    }

    @Test
    fun `full phone frame has no implicit DSEC crop`() {
        val frame = frame(640, 480)
        val transform = DagrImageTransform.fromFrame(frame, DagrImageRoi.fullFrame(frame), 320, 215)
        assertBox(AlgorithmBox(0f, 0f, 640f, 480f),
            transform.modelToSource(AlgorithmBox(0f, 0f, 320f, 215f)))
    }

    @Test
    fun `frame crop and preprocessing ROI offsets both survive ninety degree rotation`() {
        val frame = frame(8, 6, rotation = 90, sourceWidth = 20, sourceHeight = 16,
            cropLeft = 5, cropTop = 7)
        val transform = DagrImageTransform.fromFrame(frame, DagrImageRoi(2, 1, 4, 2), 20, 40)
        assertEquals(DagrImageRoi(7, 8, 4, 2), transform.sourceRoi)
        assertEquals(2, transform.rotatedWidth)
        assertEquals(4, transform.rotatedHeight)
        assertPoint(20f, 0f, transform.sourceToModel(DagrImageTransform.Point(7f, 8f)))
        assertPoint(0f, 40f, transform.sourceToModel(DagrImageTransform.Point(11f, 10f)))
        assertBox(AlgorithmBox(7f, 8f, 8f, 9f),
            transform.modelToSource(AlgorithmBox(10f, 0f, 20f, 10f)))
    }

    @Test
    fun `all quarter rotations preserve boxes through round trip`() {
        val box = AlgorithmBox(11.25f, 7.5f, 40.5f, 30.25f)
        for (rotation in listOf(0, 90, 180, 270)) {
            val frame = frame(64, 48, rotation)
            val transform = DagrImageTransform.fromFrame(frame, DagrImageRoi(5, 3, 50, 40), 320, 215)
            assertBox(box, transform.modelToSource(transform.sourceToModel(box)))
            assertBox(AlgorithmBox(0f, 0f, 320f, 215f),
                transform.sourceToModel(AlgorithmBox(5f, 3f, 55f, 43f)))
        }
    }

    @Test
    fun `rotation directions are explicit and clipping is opt in`() {
        val frame180 = frame(8, 6, 180)
        val t180 = DagrImageTransform.fromFrame(frame180, DagrImageRoi.fullFrame(frame180), 80, 60)
        assertPoint(70f, 40f, t180.sourceToModel(DagrImageTransform.Point(1f, 2f)))
        val frame270 = frame(8, 6, 270)
        val t270 = DagrImageTransform.fromFrame(frame270, DagrImageRoi.fullFrame(frame270), 60, 80)
        assertPoint(20f, 70f, t270.sourceToModel(DagrImageTransform.Point(1f, 2f)))
        val outside = AlgorithmBox(-1f, -2f, 10f, 9f)
        assertBox(outside, t270.modelToSource(t270.sourceToModel(outside)))
        assertBox(AlgorithmBox(0f, 0f, 8f, 6f), t270.clipToSourceRoi(outside)!!)
        assertNull(t270.clipToSourceRoi(AlgorithmBox(9f, 9f, 10f, 10f)))
    }

    @Test
    fun `invalid ROI and nonfinite geometry fail before preprocessing`() {
        val frame = frame(4, 4)
        assertThrows(IllegalArgumentException::class.java) {
            DagrImageTransform.fromFrame(frame, DagrImageRoi(1, 0, 4, 4), 320, 215)
        }
        val transform = DagrImageTransform.fromFrame(frame, DagrImageRoi.fullFrame(frame), 320, 215)
        assertThrows(IllegalArgumentException::class.java) {
            transform.modelToSource(DagrImageTransform.Point(Float.NaN, 0f))
        }
    }

    private fun frame(width: Int, height: Int, rotation: Int = 0,
        sourceWidth: Int = width, sourceHeight: Int = height, cropLeft: Int = 0, cropTop: Int = 0
    ) = OwnedRgbFrame.takeOwnership(ByteArray(width * height * 3), width, height,
        sourceWidth, sourceHeight, cropLeft, cropTop, rotation, 123L, RgbTimestampSource.UNKNOWN)

    private fun assertPoint(x: Float, y: Float, point: DagrImageTransform.Point) {
        assertEquals(x, point.x, 1e-4f)
        assertEquals(y, point.y, 1e-4f)
    }

    private fun assertBox(expected: AlgorithmBox, actual: AlgorithmBox) {
        assertEquals(expected.x1, actual.x1, 1e-4f)
        assertEquals(expected.y1, actual.y1, 1e-4f)
        assertEquals(expected.x2, actual.x2, 1e-4f)
        assertEquals(expected.y2, actual.y2, 1e-4f)
    }
}
