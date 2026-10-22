package com.example.handyevent

import kotlin.math.max
import kotlin.math.min

/** Pixel ROI relative to the unrotated [OwnedRgbFrame] crop, with exclusive right/bottom. */
internal data class DagrImageRoi(val left: Int, val top: Int, val width: Int, val height: Int) {
    companion object {
        fun fullFrame(frame: OwnedRgbFrame) = DagrImageRoi(0, 0, frame.width, frame.height)
    }
}

/**
 * Reversible crop -> clockwise rotation -> resize geometry for ONE camera.
 *
 * Boxes use continuous pixel-edge coordinates (0..width, 0..height), not pixel-center
 * indices. Mapping neither clips boxes nor maps them into another camera's coordinate plane.
 * Resize interpolation uses pixel centers internally; box boundaries scale by width/height.
 */
internal class DagrImageTransform private constructor(
    val sourceWidth: Int,
    val sourceHeight: Int,
    val sourceRoi: DagrImageRoi,
    val frameRoi: DagrImageRoi,
    val rotationDegrees: Int,
    val modelWidth: Int,
    val modelHeight: Int
) {
    data class Point(val x: Float, val y: Float)

    val rotatedWidth = if (rotationDegrees == 90 || rotationDegrees == 270)
        sourceRoi.height else sourceRoi.width
    val rotatedHeight = if (rotationDegrees == 90 || rotationDegrees == 270)
        sourceRoi.width else sourceRoi.height

    fun sourceToModel(point: Point): Point {
        require(point.x.isFinite() && point.y.isFinite())
        val x = point.x - sourceRoi.left
        val y = point.y - sourceRoi.top
        val rotated = when (rotationDegrees) {
            0 -> Point(x, y)
            90 -> Point(sourceRoi.height - y, x)
            180 -> Point(sourceRoi.width - x, sourceRoi.height - y)
            else -> Point(y, sourceRoi.width - x) // 270 degrees
        }
        return Point(rotated.x * modelWidth / rotatedWidth, rotated.y * modelHeight / rotatedHeight)
    }

    fun modelToSource(point: Point): Point {
        require(point.x.isFinite() && point.y.isFinite())
        val x = point.x * rotatedWidth / modelWidth
        val y = point.y * rotatedHeight / modelHeight
        val unrotated = when (rotationDegrees) {
            0 -> Point(x, y)
            90 -> Point(y, sourceRoi.height - x)
            180 -> Point(sourceRoi.width - x, sourceRoi.height - y)
            else -> Point(sourceRoi.width - y, x)
        }
        return Point(unrotated.x + sourceRoi.left, unrotated.y + sourceRoi.top)
    }

    fun sourceToModel(box: AlgorithmBox): AlgorithmBox = mapBox(box, ::sourceToModel)
    fun modelToSource(box: AlgorithmBox): AlgorithmBox = mapBox(box, ::modelToSource)

    private fun mapBox(box: AlgorithmBox, map: (Point) -> Point): AlgorithmBox {
        require(box.x1 <= box.x2 && box.y1 <= box.y2)
        val corners = listOf(
            map(Point(box.x1, box.y1)), map(Point(box.x2, box.y1)),
            map(Point(box.x1, box.y2)), map(Point(box.x2, box.y2))
        )
        return AlgorithmBox(
            corners.minOf { it.x }, corners.minOf { it.y },
            corners.maxOf { it.x }, corners.maxOf { it.y }
        )
    }

    /** Explicit optional clipping after mapping; an empty intersection has no drawable box. */
    fun clipToSourceRoi(box: AlgorithmBox): AlgorithmBox? {
        require(listOf(box.x1, box.y1, box.x2, box.y2).all { it.isFinite() })
        require(box.x1 <= box.x2 && box.y1 <= box.y2)
        val left = max(box.x1, sourceRoi.left.toFloat())
        val top = max(box.y1, sourceRoi.top.toFloat())
        val right = min(box.x2, (sourceRoi.left + sourceRoi.width).toFloat())
        val bottom = min(box.y2, (sourceRoi.top + sourceRoi.height).toFloat())
        return if (right > left && bottom > top) AlgorithmBox(left, top, right, bottom) else null
    }

    companion object {
        fun fromFrame(
            frame: OwnedRgbFrame,
            roi: DagrImageRoi,
            modelWidth: Int,
            modelHeight: Int
        ): DagrImageTransform {
            require(modelWidth > 0 && modelHeight > 0)
            require(roi.left >= 0 && roi.top >= 0 && roi.width > 0 && roi.height > 0)
            require(roi.left.toLong() + roi.width <= frame.width)
            require(roi.top.toLong() + roi.height <= frame.height)
            return DagrImageTransform(
                frame.sourceWidth, frame.sourceHeight,
                DagrImageRoi(frame.cropLeft + roi.left, frame.cropTop + roi.top, roi.width, roi.height),
                roi, frame.rotationDegrees, modelWidth, modelHeight
            )
        }
    }
}
