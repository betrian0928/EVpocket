package com.example.handyevent

import android.annotation.SuppressLint
import android.graphics.Matrix
import android.graphics.RectF
import android.util.Size
import androidx.annotation.OptIn
import androidx.camera.core.ImageProxy
import androidx.camera.view.TransformExperimental
import androidx.camera.view.transform.CoordinateTransform
import androidx.camera.view.transform.ImageProxyTransformFactory
import androidx.camera.view.transform.OutputTransform

/** Owned transform metadata for a frame bound to the same ViewPort as its RGB preview. */
// The OutputTransform constructor and matrix are library-restricted in CameraX; this class
// only rebuilds a transform CameraX itself produced for the same frame.
@OptIn(markerClass = [TransformExperimental::class])
@SuppressLint("RestrictedApi")
class RgbPreviewTransform private constructor(
    private val values: FloatArray,
    private val cropWidth: Int,
    private val cropHeight: Int,
) {
    internal fun toOutputTransform(): OutputTransform = OutputTransform(
        Matrix().also { it.setValues(values) }, Size(cropWidth, cropHeight))

    internal companion object {
        fun capture(image: ImageProxy): RgbPreviewTransform {
            // Model boxes have already been mapped back into the full, unrotated buffer.
            // Using crop/rotation here would instead describe crop-local/rotated coordinates.
            val factory = ImageProxyTransformFactory().apply {
                isUsingCropRect = false
                isUsingRotationDegrees = false
            }
            val values = FloatArray(9)
            factory.getOutputTransform(image).matrix.getValues(values)
            val crop = image.cropRect
            require(crop.width() > 0 && crop.height() > 0 && values.all { it.isFinite() })
            return RgbPreviewTransform(values, crop.width(), crop.height())
        }
    }
}

/** Maps only within the RGB camera. The caller supplies the current PreviewView transform. */
@OptIn(markerClass = [TransformExperimental::class])
internal object RgbPreviewMapper {
    fun map(
        observation: RgbDetectionObservation?,
        target: OutputTransform?,
        activeGeneration: Long,
        width: Int,
        height: Int,
    ): List<AlgorithmDetection> {
        if (observation == null || target == null || activeGeneration <= 0L ||
            observation.streamGeneration != activeGeneration || width <= 0 || height <= 0) return emptyList()
        val source = observation.previewTransform ?: return emptyList()
        val transform = CoordinateTransform(source.toOutputTransform(), target)
        return observation.detections.mapNotNull { detection ->
            val box = detection.box
            if (!listOf(box.x1, box.y1, box.x2, box.y2).all { it.isFinite() } ||
                box.x1 >= box.x2 || box.y1 >= box.y2) return@mapNotNull null
            val rect = RectF(box.x1, box.y1, box.x2, box.y2)
            transform.mapRect(rect)
            if (!listOf(rect.left, rect.top, rect.right, rect.bottom).all { it.isFinite() } ||
                !rect.intersect(0f, 0f, width.toFloat(), height.toFloat())) return@mapNotNull null
            detection.copy(box = AlgorithmBox(rect.left, rect.top, rect.right, rect.bottom))
        }
    }
}
