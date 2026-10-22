package com.example.handyevent

import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

internal data class DagrImageInput(
    /** Official checkpoint order: B, G, R planes in [0,1], shape [1,3,H,W]. */
    val bgrChw: FloatArray,
    val transform: DagrImageTransform,
    val timestampNs: Long,
    val timestampSource: RgbTimestampSource,
    val preprocessNs: Long,
    val streamGeneration: Long = 0L
)

/**
 * Reference preprocessing for the pinned DAGr DSEC checkpoint: INTER_CUBIC resize of uint8
 * color pixels, then BGR planar float/255, without ImageNet normalization.
 *
 * [prepare] requires an explicit ROI in the frame's unrotated crop. It rotates that ROI
 * clockwise by the frame metadata before resizing. DSEC's top 430 rows are a dataset crop,
 * not a phone-camera default. No camera calibration or cross-camera warp occurs here.
 */
internal object DagrImagePreprocessor {
    private val openCvReady: Boolean by lazy { OpenCVLoader.initLocal() }

    fun prepare(
        frame: OwnedRgbFrame,
        roi: DagrImageRoi,
        modelWidth: Int = DagrRgbRunner.MODEL_WIDTH,
        modelHeight: Int = DagrRgbRunner.MODEL_HEIGHT
    ): DagrImageInput {
        val started = System.nanoTime()
        val transform = DagrImageTransform.fromFrame(frame, roi, modelWidth, modelHeight)
        val pixels = Math.multiplyExact(modelWidth, modelHeight)
        val elements = Math.multiplyExact(pixels, 3)
        check(openCvReady) { "OpenCV could not be initialized for DAGr image preprocessing" }
        val source = Mat(frame.height, frame.width, CvType.CV_8UC3)
        try {
            val sourceBytes = frame.copyRgbBytes()
            check(source.put(0, 0, sourceBytes) == sourceBytes.size)
            val cropped = source.submat(Rect(roi.left, roi.top, roi.width, roi.height))
            try {
                val rotated = Mat()
                val resized = Mat()
                try {
                    val rotationCode = when (frame.rotationDegrees) {
                        90 -> Core.ROTATE_90_CLOCKWISE
                        180 -> Core.ROTATE_180
                        270 -> Core.ROTATE_90_COUNTERCLOCKWISE
                        else -> null
                    }
                    val upright = if (rotationCode == null) cropped else {
                        Core.rotate(cropped, rotated, rotationCode)
                        rotated
                    }
                    Imgproc.resize(
                        upright, resized, Size(modelWidth.toDouble(), modelHeight.toDouble()),
                        0.0, 0.0, Imgproc.INTER_CUBIC
                    )
                    val packedRgb = ByteArray(elements)
                    check(resized.get(0, 0, packedRgb) == packedRgb.size)
                    val bgrChw = FloatArray(elements)
                    for (pixel in 0 until pixels) {
                        bgrChw[pixel] = (packedRgb[3 * pixel + 2].toInt() and 0xff) / 255f
                        bgrChw[pixels + pixel] = (packedRgb[3 * pixel + 1].toInt() and 0xff) / 255f
                        bgrChw[2 * pixels + pixel] = (packedRgb[3 * pixel].toInt() and 0xff) / 255f
                    }
                    return DagrImageInput(
                        bgrChw, transform, frame.timestampNs, frame.timestampSource,
                        System.nanoTime() - started, frame.streamGeneration
                    )
                } finally {
                    resized.release()
                    rotated.release()
                }
            } finally {
                cropped.release()
            }
        } finally {
            source.release()
        }
    }
}
