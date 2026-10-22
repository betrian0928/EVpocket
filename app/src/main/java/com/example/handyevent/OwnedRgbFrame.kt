package com.example.handyevent

import java.nio.ByteBuffer

/** Only REALTIME is directly comparable with SystemClock.elapsedRealtimeNanos(). */
enum class RgbTimestampSource { UNKNOWN, REALTIME }

/**
 * A tightly packed, interleaved RGB8 crop in the camera buffer's unrotated coordinates.
 *
 * Storage belongs to this frame: closing the ImageProxy or processing later frames cannot
 * overwrite it. Readers may keep the frame for asynchronous work, but must bound their queue.
 * Each [rgbBuffer] call returns an independent, read-only view. No camera-to-event spatial
 * mapping is implied by the crop or rotation metadata.
 */
class OwnedRgbFrame private constructor(
    private val rgb: ByteArray,
    val width: Int,
    val height: Int,
    val sourceWidth: Int,
    val sourceHeight: Int,
    val cropLeft: Int,
    val cropTop: Int,
    /** Clockwise rotation to display this crop upright; pixels are not already rotated. */
    val rotationDegrees: Int,
    val timestampNs: Long,
    val timestampSource: RgbTimestampSource,
    /** Unique live camera binding; zero means an unspecified/replay source. */
    val streamGeneration: Long,
    /** Present only when the analyzer and PreviewView share a CameraX ViewPort. */
    val previewTransform: RgbPreviewTransform?,
) {
    /** A fresh view with its own position and limit, without copying the pixel storage. */
    fun rgbBuffer(): ByteBuffer = ByteBuffer.wrap(rgb).asReadOnlyBuffer()

    /** A separate mutable copy for an API that cannot consume a read-only buffer. */
    fun copyRgbBytes(): ByteArray = rgb.copyOf()

    internal companion object {
        /** Caller transfers exclusive ownership of [rgb] and must never mutate it afterward. */
        fun takeOwnership(
            rgb: ByteArray,
            width: Int,
            height: Int,
            sourceWidth: Int,
            sourceHeight: Int,
            cropLeft: Int,
            cropTop: Int,
            rotationDegrees: Int,
            timestampNs: Long,
            timestampSource: RgbTimestampSource,
            streamGeneration: Long = 0L,
            previewTransform: RgbPreviewTransform? = null,
        ): OwnedRgbFrame {
            require(width > 0 && height > 0)
            val pixelCount = width.toLong() * height
            require(pixelCount <= Int.MAX_VALUE / 3)
            require(rgb.size.toLong() == pixelCount * 3)
            require(cropLeft >= 0 && cropTop >= 0)
            require(cropLeft.toLong() + width <= sourceWidth)
            require(cropTop.toLong() + height <= sourceHeight)
            require(rotationDegrees in setOf(0, 90, 180, 270))
            require(streamGeneration >= 0L)
            return OwnedRgbFrame(
                rgb, width, height, sourceWidth, sourceHeight, cropLeft, cropTop,
                rotationDegrees, timestampNs, timestampSource, streamGeneration, previewTransform
            )
        }
    }
}
