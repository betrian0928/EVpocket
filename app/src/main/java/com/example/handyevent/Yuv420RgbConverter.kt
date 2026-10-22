package com.example.handyevent

import java.nio.ByteBuffer

/**
 * Android YUV_420_888 plane addressing, including padded rows and interleaved chroma.
 * Converts with the conventional BT.601 limited-range YUV-to-RGB8 matrix. This is a declared
 * conversion, not a claim to preserve arbitrary HDR/wide-gamut camera color spaces.
 * Neither the plane buffers' contents nor their positions/limits are changed.
 */
internal object Yuv420RgbConverter {
    class Plane(buffer: ByteBuffer, val rowStride: Int, val pixelStride: Int) {
        internal val bytes = buffer.asReadOnlyBuffer()
        internal val offset = bytes.position()

        init {
            require(rowStride > 0 && pixelStride > 0)
        }

        fun requireAccessible(left: Int, top: Int, right: Int, bottom: Int) {
            require(left >= 0 && top >= 0 && right > left && bottom > top)
            require((right - 1).toLong() * pixelStride < rowStride.toLong()) {
                "Plane rowStride does not cover the requested pixels"
            }
            val last = offset.toLong() + (bottom - 1).toLong() * rowStride +
                (right - 1).toLong() * pixelStride
            require(last < bytes.limit()) { "Plane buffer is too short for the requested crop" }
        }

        fun sample(x: Int, y: Int): Int =
            bytes.get(offset + y * rowStride + x * pixelStride).toInt() and 0xff
    }

    fun convert(
        sourceWidth: Int,
        sourceHeight: Int,
        yPlane: Plane,
        uPlane: Plane,
        vPlane: Plane,
        cropLeft: Int = 0,
        cropTop: Int = 0,
        cropWidth: Int = sourceWidth,
        cropHeight: Int = sourceHeight,
        useNative: Boolean = false,
    ): ByteArray {
        require(sourceWidth > 0 && sourceHeight > 0)
        require(cropLeft >= 0 && cropTop >= 0 && cropWidth > 0 && cropHeight > 0)
        val right = cropLeft.toLong() + cropWidth
        val bottom = cropTop.toLong() + cropHeight
        require(right <= sourceWidth && bottom <= sourceHeight)
        val pixelCount = cropWidth.toLong() * cropHeight
        require(pixelCount <= Int.MAX_VALUE / 3)
        val outputSize = pixelCount.toInt() * 3
        yPlane.requireAccessible(cropLeft, cropTop, right.toInt(), bottom.toInt())
        val chromaRight = ((right + 1) / 2).toInt()
        val chromaBottom = ((bottom + 1) / 2).toInt()
        uPlane.requireAccessible(cropLeft / 2, cropTop / 2, chromaRight, chromaBottom)
        vPlane.requireAccessible(cropLeft / 2, cropTop / 2, chromaRight, chromaBottom)

        if (useNative && yPlane.bytes.isDirect && uPlane.bytes.isDirect && vPlane.bytes.isDirect) {
            val metadata = intArrayOf(cropLeft,cropTop,cropWidth,cropHeight) +
                listOf(yPlane,uPlane,vPlane).flatMap { listOf(it.offset,it.rowStride,it.pixelStride,it.bytes.limit()) }.toIntArray()
            return DagrImageNative.yuv420Rgb(yPlane.bytes,uPlane.bytes,vPlane.bytes,metadata)
        }

        val rgb = ByteArray(outputSize)
        var destination = 0
        for (y in cropTop until bottom.toInt()) {
            for (x in cropLeft until right.toInt()) {
                val luma = (yPlane.sample(x, y) - 16).coerceAtLeast(0)
                val u = uPlane.sample(x / 2, y / 2) - 128
                val v = vPlane.sample(x / 2, y / 2) - 128
                rgb[destination++] = ((298 * luma + 409 * v + 128) shr 8)
                    .coerceIn(0, 255).toByte()
                rgb[destination++] = ((298 * luma - 100 * u - 208 * v + 128) shr 8)
                    .coerceIn(0, 255).toByte()
                rgb[destination++] = ((298 * luma + 516 * u + 128) shr 8)
                    .coerceIn(0, 255).toByte()
            }
        }
        return rgb
    }
}
