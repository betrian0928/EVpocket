package com.example.handyevent

import java.nio.ReadOnlyBufferException
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class OwnedRgbFrameTest {
    @Test
    fun `readers get independent read only views and mutable copies cannot alter the frame`() {
        val frame = frame()
        val first = frame.rgbBuffer()
        first.get()
        assertEquals(0, frame.rgbBuffer().position())
        assertThrows(ReadOnlyBufferException::class.java) { first.put(0, 99.toByte()) }
        val copy = frame.copyRgbBytes()
        copy[0] = 99
        assertArrayEquals(byteArrayOf(1, 2, 3), frame.copyRgbBytes())
    }

    @Test
    fun `capture geometry rotation and timestamp domain remain explicit`() {
        val frame = frame()
        assertEquals(1, frame.width)
        assertEquals(1, frame.height)
        assertEquals(640, frame.sourceWidth)
        assertEquals(480, frame.sourceHeight)
        assertEquals(10, frame.cropLeft)
        assertEquals(20, frame.cropTop)
        assertEquals(90, frame.rotationDegrees)
        assertEquals(123_456_789L, frame.timestampNs)
        assertEquals(RgbTimestampSource.UNKNOWN, frame.timestampSource)
    }

    private fun frame() = OwnedRgbFrame.takeOwnership(
        rgb = byteArrayOf(1, 2, 3), width = 1, height = 1,
        sourceWidth = 640, sourceHeight = 480, cropLeft = 10, cropTop = 20,
        rotationDegrees = 90, timestampNs = 123_456_789L,
        timestampSource = RgbTimestampSource.UNKNOWN
    )
}
