package com.example.handyevent

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View
import androidx.annotation.OptIn
import androidx.camera.view.PreviewView
import androidx.camera.view.TransformExperimental

/** Sibling of PreviewView with the same bounds; receives source-coordinate RGB boxes. */
@OptIn(markerClass = [TransformExperimental::class])
class RgbDetectionOverlay @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null,
) : View(context, attrs) {
    private var observation: RgbDetectionObservation? = null
    private var preview: PreviewView? = null
    private var generation = 0L
    private val density = resources.displayMetrics.density
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 200, 70)
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = boxPaint.color
        textSize = 12f * density
    }
    private val backgroundPaint = Paint().apply { color = 0xB0000000.toInt() }
    private val rect = RectF()

    internal fun updateObservation(value: RgbDetectionObservation?, view: PreviewView, activeGeneration: Long) {
        observation = value
        preview = view
        generation = activeGeneration
        invalidate()
    }

    internal fun clear() {
        observation = null
        generation = 0L
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val view = preview ?: return
        if (view.width != width || view.height != height ||
            view.previewStreamState.value != PreviewView.StreamState.STREAMING) return
        // Read at draw time: layout and display rotation may change after inference completes.
        val detections = RgbPreviewMapper.map(observation, view.outputTransform, generation, width, height)
        for (detection in detections) {
            val box = detection.box
            rect.set(box.x1, box.y1, box.x2, box.y2)
            canvas.drawRoundRect(rect, 3f * density, 3f * density, boxPaint)
            val label = "RGB %s %d%%".format(detection.label, (detection.score * 100).toInt())
            val labelHeight = 17f * density
            val top = (box.y1 - labelHeight).coerceAtLeast(0f)
            val right = (box.x1 + textPaint.measureText(label) + 4f * density).coerceAtMost(width.toFloat())
            canvas.drawRect(box.x1, top, right, top + labelHeight, backgroundPaint)
            canvas.drawText(label, box.x1 + 2f * density, top + 13f * density, textPaint)
        }
    }
}
