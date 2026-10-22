package com.example.handyevent

import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class Yuv420RgbConverterTest {
    @Test
    fun `limited range neutral chroma maps black and white without swapping channels`() {
        val rgb = convert(2, 1, bytes(16, 235), bytes(128), bytes(128))
        assertArrayEquals(bytes(0, 0, 0, 255, 255, 255), rgb)
    }

    @Test
    fun `primary colors retain RGB order`() {
        assertArrayEquals(bytes(255, 0, 0), convert(1, 1, bytes(81), bytes(90), bytes(240)))
        assertArrayEquals(bytes(0, 255, 1), convert(1, 1, bytes(145), bytes(54), bytes(34)))
        assertArrayEquals(bytes(0, 0, 255), convert(1, 1, bytes(41), bytes(240), bytes(110)))
    }

    @Test
    fun `padded rows semiplanar chroma and nonzero buffer positions are respected`() {
        val y = ByteBuffer.wrap(bytes(99, 99, 99, 16, 235, 81, 81, 99, 99, 16, 235, 81, 81))
            .apply { position(3) }
        val chroma = bytes(99, 128, 128, 90, 240)
        val u = ByteBuffer.wrap(chroma).apply { position(1); limit(4) }
        val v = ByteBuffer.wrap(chroma).apply { position(2) }
        val rgb = Yuv420RgbConverter.convert(
            4, 2, plane(y, 6), plane(u, 6, 2), plane(v, 6, 2)
        )
        val row = bytes(0, 0, 0, 255, 255, 255, 255, 0, 0, 255, 0, 0)
        assertArrayEquals(row + row, rgb)
        assertEquals(3, y.position())
        assertEquals(1, u.position())
        assertEquals(4, u.limit())
        assertEquals(2, v.position())
    }

    @Test
    fun `odd crop origin samples chroma in source coordinates`() {
        val rgb = Yuv420RgbConverter.convert(
            4, 4,
            plane(ByteBuffer.wrap(bytes(
                81, 81, 81, 81,
                81, 81, 81, 81,
                41, 41, 145, 145,
                41, 41, 145, 145
            )), 4),
            plane(ByteBuffer.wrap(bytes(128, 90, 240, 54)), 2),
            plane(ByteBuffer.wrap(bytes(128, 240, 110, 34)), 2),
            cropLeft = 1, cropTop = 1, cropWidth = 2, cropHeight = 2
        )
        assertArrayEquals(bytes(76, 76, 76, 255, 0, 0, 0, 0, 255, 0, 255, 1), rgb)
    }

    @Test
    fun `odd source dimensions include the last chroma sample`() {
        val rgb = Yuv420RgbConverter.convert(
            5, 3, plane(ByteBuffer.wrap(ByteArray(15) { 235.toByte() }), 5),
            plane(ByteBuffer.wrap(ByteArray(6) { 128.toByte() }), 3),
            plane(ByteBuffer.wrap(ByteArray(6) { 128.toByte() }), 3),
            cropLeft = 4, cropTop = 2, cropWidth = 1, cropHeight = 1
        )
        assertArrayEquals(bytes(255, 255, 255), rgb)
    }

    @Test
    fun `converted RGB owns storage after source plane is reused`() {
        val y = bytes(81)
        val u = bytes(90)
        val v = bytes(240)
        val rgb = convert(1, 1, y, u, v)
        y[0] = 16
        u[0] = 128.toByte()
        v[0] = 128.toByte()
        assertArrayEquals(bytes(255, 0, 0), rgb)
    }

    @Test
    fun `malformed crop strides and truncated planes are rejected`() {
        assertThrows(IllegalArgumentException::class.java) {
            Yuv420RgbConverter.convert(
                2, 2, plane(ByteBuffer.wrap(bytes(16, 16, 16)), 2),
                plane(ByteBuffer.wrap(bytes(128)), 1), plane(ByteBuffer.wrap(bytes(128)), 1)
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            Yuv420RgbConverter.convert(
                2, 2, plane(ByteBuffer.wrap(ByteArray(4)), 1),
                plane(ByteBuffer.wrap(bytes(128)), 1), plane(ByteBuffer.wrap(bytes(128)), 1)
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            Yuv420RgbConverter.convert(
                2, 2, plane(ByteBuffer.wrap(ByteArray(4)), 2),
                plane(ByteBuffer.wrap(bytes(128)), 1), plane(ByteBuffer.wrap(bytes(128)), 1),
                cropLeft = 1, cropWidth = 2
            )
        }
        assertThrows(IllegalArgumentException::class.java) {
            Yuv420RgbConverter.convert(
                Int.MAX_VALUE, Int.MAX_VALUE, plane(ByteBuffer.wrap(bytes(16)), 1),
                plane(ByteBuffer.wrap(bytes(128)), 1), plane(ByteBuffer.wrap(bytes(128)), 1)
            )
        }
    }

    private fun convert(w: Int, h: Int, y: ByteArray, u: ByteArray, v: ByteArray): ByteArray =
        Yuv420RgbConverter.convert(
            w, h, plane(ByteBuffer.wrap(y), w),
            plane(ByteBuffer.wrap(u), (w + 1) / 2), plane(ByteBuffer.wrap(v), (w + 1) / 2)
        )

    private fun plane(bytes: ByteBuffer, stride: Int, pixelStride: Int = 1) =
        Yuv420RgbConverter.Plane(bytes, stride, pixelStride)

    private fun bytes(vararg values: Int) = ByteArray(values.size) { values[it].toByte() }
}
