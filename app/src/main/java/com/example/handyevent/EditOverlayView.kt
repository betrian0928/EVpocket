package com.example.handyevent

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Editor overlay above the playback surface: draws layer-rule boxes in sensor space, the
 * pending selection, and turns taps / drags into sensor coordinates for the fragment.
 *
 * Geometry follows [PreviewGeometryMapper] exactly as [DetectionOverlay] does, so boxes land on
 * the same pixels the renderer drew, whatever the rotation. When not [interactive] the view is
 * transparent to touch.
 */
class EditOverlayView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null
) : View(context, attrs) {

    /** One rule box in sensor coordinates (half-open), already resolved against its layer. */
    data class Box(
        val id: Int,
        val x0: Int,
        val y0: Int,
        val x1: Int,
        val y1: Int,
        val color: Int,
        val label: String,
        /** The rule's time window contains the current position. */
        val active: Boolean,
        /** The rule's layer is hidden, i.e. these events are removed from the presented stream. */
        val hidden: Boolean,
        val selected: Boolean,
        /** The shape inside the box (a track keyframe's), stretched onto it like the rule does. */
        val mask: PixelMask? = null
    )

    /**
     * One detector or identity box for the A/B overlay, in sensor pixels. [held] marks an
     * identity the association engine still remembers but did not observe in this window: it is
     * drawn faint, so the memory that bridges a cut is visible as a ghost until it expires.
     */
    data class Det(
        val x1: Float,
        val y1: Float,
        val x2: Float,
        val y2: Float,
        val label: String,
        val held: Boolean = false
    )

    interface Callback {
        fun onTap(sensorX: Int, sensorY: Int)
        fun onMarquee(x0: Int, y0: Int, x1: Int, y1: Int)
    }

    var callback: Callback? = null

    companion object {
        const val DET_A_COLOR = 0xFFFFD166.toInt()   // amber, dashed: original stream
        const val DET_B_COLOR = 0xFF38E69A.toInt()   // green, solid: layered stream
        private const val MAX_MASK_BITMAPS = 48
        private const val MASK_ALPHA_ACTIVE = 0x78
        private const val MASK_ALPHA_IDLE = 0x3C
        private const val MASK_ALPHA_PENDING = 0x66
    }

    var rotationDegrees: Int = 90
        set(value) {
            val normalized = ((value % 360) + 360) % 360
            if (field != normalized) { field = normalized; invalidate() }
        }

    var interactive: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                if (!value) { dragging = false; marquee = null }
                invalidate()
            }
        }

    /** Short instruction drawn in the lower-left corner while interactive. */
    var hint: String? = null
        set(value) { field = value; invalidate() }

    private var boxes: List<Box> = emptyList()
    private var pending: Rect? = null
    private var pendingLabel: String = ""
    private var pendingMask: PixelMask? = null
    private var detectionsA: List<Det>? = null
    private var detectionsB: List<Det>? = null

    /** ALPHA_8 bitmaps of the shapes on screen, by identity; the keyframes' masks are long-lived objects. */
    private val maskBitmaps = java.util.IdentityHashMap<PixelMask, android.graphics.Bitmap>()
    private val maskPaint = Paint().apply { isFilterBitmap = false; isAntiAlias = false }
    private val maskMatrix = android.graphics.Matrix()
    private val maskSrc = FloatArray(6)
    private val maskDst = FloatArray(6)
    private val maskRect = RectF()

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop

    private var downX = 0f
    private var downY = 0f
    private var dragging = false
    private var marquee: RectF? = null

    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val hatchPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
    }
    private val fillPaint = Paint().apply { style = Paint.Style.FILL }
    private val pendingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF2ADDF5.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 2.5f * density
        pathEffect = DashPathEffect(floatArrayOf(10f * density, 6f * density), 0f)
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF2ADDF5.toInt() }
    private val marqueePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        pathEffect = DashPathEffect(floatArrayOf(6f * density, 4f * density), 0f)
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 12f * density
        typeface = android.graphics.Typeface.MONOSPACE
        isFakeBoldText = true
    }
    private val labelBgPaint = Paint().apply { color = 0xB3060914.toInt() }
    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 12f * density
    }
    private val detAPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = DET_A_COLOR
        style = Paint.Style.STROKE
        strokeWidth = 2.5f * density
        pathEffect = DashPathEffect(floatArrayOf(8f * density, 5f * density), 0f)
    }
    private val detBPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = DET_B_COLOR
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
    }
    private val heldAPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = DET_A_COLOR
        alpha = 110
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        pathEffect = DashPathEffect(floatArrayOf(3f * density, 4f * density), 0f)
    }
    private val heldBPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = DET_B_COLOR
        alpha = 110
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
        pathEffect = DashPathEffect(floatArrayOf(3f * density, 4f * density), 0f)
    }
    private val tmpRectF = RectF()

    /** Boxes for the original (A) and layered (B) stream; either may be null. */
    fun setDetections(a: List<Det>?, b: List<Det>?) {
        detectionsA = a
        detectionsB = b
        invalidate()
    }

    fun setBoxes(value: List<Box>) {
        boxes = value
        invalidate()
    }

    fun setPending(rect: Rect?, label: String, mask: PixelMask? = null) {
        pending = rect?.let { Rect(it) }
        pendingLabel = label
        pendingMask = mask
        invalidate()
    }

    private fun bitmapFor(mask: PixelMask): android.graphics.Bitmap {
        maskBitmaps[mask]?.let { return it }
        if (maskBitmaps.size >= MAX_MASK_BITMAPS) {
            for (b in maskBitmaps.values) b.recycle()
            maskBitmaps.clear()
        }
        val bitmap = android.graphics.Bitmap.createBitmap(mask.width, mask.height, android.graphics.Bitmap.Config.ALPHA_8)
        val stride = bitmap.rowBytes
        val bytes = java.nio.ByteBuffer.allocate(bitmap.byteCount)
        mask.forEachPixel { mx, my -> bytes.put(my * stride + mx, 0xFF.toByte()) }
        bitmap.copyPixelsFromBuffer(bytes)
        maskBitmaps[mask] = bitmap
        return bitmap
    }

    /** Draws [mask] stretched over the sensor box, through the same rotation the rects go through. */
    private fun drawMask(
        canvas: Canvas,
        t: PreviewGeometryMapper.Transform,
        mask: PixelMask,
        x0: Int, y0: Int, x1: Int, y1: Int,
        color: Int,
        alpha: Int
    ) {
        if (x1 <= x0 || y1 <= y0) return
        val p1 = t.mapPoint(x0.toFloat(), y0.toFloat())
        val p2 = t.mapPoint(x1.toFloat(), y0.toFloat())
        val p3 = t.mapPoint(x1.toFloat(), y1.toFloat())
        maskSrc[0] = x0.toFloat(); maskSrc[1] = y0.toFloat()
        maskSrc[2] = x1.toFloat(); maskSrc[3] = y0.toFloat()
        maskSrc[4] = x1.toFloat(); maskSrc[5] = y1.toFloat()
        maskDst[0] = p1.x; maskDst[1] = p1.y
        maskDst[2] = p2.x; maskDst[3] = p2.y
        maskDst[4] = p3.x; maskDst[5] = p3.y
        if (!maskMatrix.setPolyToPoly(maskSrc, 0, maskDst, 0, 3)) return
        maskPaint.color = color
        maskPaint.alpha = alpha
        maskRect.set(x0.toFloat(), y0.toFloat(), x1.toFloat(), y1.toFloat())
        canvas.save()
        canvas.concat(maskMatrix)
        canvas.drawBitmap(bitmapFor(mask), null, maskRect, maskPaint)
        canvas.restore()
    }

    /** Sensor size the overlay maps to and from: the recording's geometry (the renderer's source size). */
    var sourceWidth: Int = EventRenderer.CAM_W
        set(value) { field = value; invalidate() }
    var sourceHeight: Int = EventRenderer.CAM_H
        set(value) { field = value; invalidate() }

    private fun transform() = PreviewGeometryMapper.centerCrop(
        sourceWidth = sourceWidth,
        sourceHeight = sourceHeight,
        viewportWidth = width,
        viewportHeight = height,
        rotationDegrees = rotationDegrees
    )

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!interactive || width <= 0 || height <= 0) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                dragging = false
                marquee = null
                parent?.requestDisallowInterceptTouchEvent(true)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (!dragging && (abs(event.x - downX) > touchSlop || abs(event.y - downY) > touchSlop)) {
                    dragging = true
                }
                if (dragging) {
                    marquee = RectF(
                        min(downX, event.x), min(downY, event.y),
                        max(downX, event.x), max(downY, event.y)
                    )
                    invalidate()
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                val t = transform()
                if (dragging) {
                    val a = t.unmapPoint(downX, downY)
                    val b = t.unmapPoint(event.x, event.y)
                    val x0 = min(a.x, b.x).toInt().coerceIn(0, sourceWidth - 1)
                    val y0 = min(a.y, b.y).toInt().coerceIn(0, sourceHeight - 1)
                    val x1 = (max(a.x, b.x).toInt() + 1).coerceIn(x0 + 1, sourceWidth)
                    val y1 = (max(a.y, b.y).toInt() + 1).coerceIn(y0 + 1, sourceHeight)
                    callback?.onMarquee(x0, y0, x1, y1)
                } else {
                    val p = t.unmapPoint(event.x, event.y)
                    callback?.onTap(
                        p.x.toInt().coerceIn(0, sourceWidth - 1),
                        p.y.toInt().coerceIn(0, sourceHeight - 1)
                    )
                }
                dragging = false
                marquee = null
                invalidate()
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                dragging = false
                marquee = null
                invalidate()
                return true
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        if (width <= 0 || height <= 0) return
        val t = transform()

        for (box in boxes) {
            val mapped = t.mapRect(
                PreviewGeometryMapper.Rect(box.x0.toFloat(), box.y0.toFloat(), box.x1.toFloat(), box.y1.toFloat())
            )
            val visible = t.clipToViewport(mapped) ?: continue
            tmpRectF.set(visible.left, visible.top, visible.right, visible.bottom)
            val alpha = if (box.active) 255 else 70
            if (box.active) {
                fillPaint.color = (box.color and 0x00FFFFFF) or (if (box.hidden) 0x30000000 else 0x18000000)
                canvas.drawRect(tmpRectF, fillPaint)
                if (box.hidden) {
                    hatchPaint.color = (box.color and 0x00FFFFFF) or 0x90000000.toInt()
                    drawHatch(canvas, tmpRectF)
                }
            }
            val mask = box.mask
            if (mask != null && (box.active || box.selected)) {
                drawMask(canvas, t, mask, box.x0, box.y0, box.x1, box.y1, box.color, if (box.active) MASK_ALPHA_ACTIVE else MASK_ALPHA_IDLE)
            }
            boxPaint.color = box.color
            boxPaint.alpha = alpha
            boxPaint.strokeWidth = (if (box.selected) 4f else 2f) * density
            canvas.drawRect(tmpRectF, boxPaint)
            if ((box.active || box.selected) && box.label.isNotEmpty()) {
                val text = if (box.hidden) "${box.label} ✂" else box.label
                drawLabel(canvas, text, tmpRectF.left, tmpRectF.top, box.color)
            }
        }

        pending?.let { p ->
            val mapped = t.mapRect(
                PreviewGeometryMapper.Rect(p.left.toFloat(), p.top.toFloat(), p.right.toFloat(), p.bottom.toFloat())
            )
            val visible = t.clipToViewport(mapped)
            if (visible != null) {
                pendingMask?.let { m ->
                    if (m.width == p.width() && m.height == p.height()) {
                        drawMask(canvas, t, m, p.left, p.top, p.right, p.bottom, 0xFF2ADDF5.toInt(), MASK_ALPHA_PENDING)
                    }
                }
                tmpRectF.set(visible.left, visible.top, visible.right, visible.bottom)
                canvas.drawRect(tmpRectF, pendingPaint)
                val r = 5f * density
                canvas.drawCircle(tmpRectF.left, tmpRectF.top, r, handlePaint)
                canvas.drawCircle(tmpRectF.right, tmpRectF.top, r, handlePaint)
                canvas.drawCircle(tmpRectF.left, tmpRectF.bottom, r, handlePaint)
                canvas.drawCircle(tmpRectF.right, tmpRectF.bottom, r, handlePaint)
                if (pendingLabel.isNotEmpty()) {
                    drawLabel(canvas, pendingLabel, tmpRectF.left, tmpRectF.bottom + 4f * density + 18f * density, 0xFF2ADDF5.toInt())
                }
            }
        }

        marquee?.let { canvas.drawRect(it, marqueePaint) }

        detectionsA?.let { drawDetections(canvas, t, it, detAPaint, heldAPaint, DET_A_COLOR, 0f) }
        detectionsB?.let { drawDetections(canvas, t, it, detBPaint, heldBPaint, DET_B_COLOR, 16f * density) }
        if (detectionsA != null || detectionsB != null) {
            val legend = "A 原始 - - -   B 分层 ───   淡色 = 记忆中"
            val w = hintPaint.measureText(legend)
            val pad = 6f * density
            val x = width - w - 12f * density
            val y = height - 14f * density
            canvas.drawRect(x - pad, y - 12f * density - pad, x + w + pad, y + pad, labelBgPaint)
            canvas.drawText(legend, x, y, hintPaint)
        }

        if (interactive) {
            hint?.let { text ->
                val pad = 6f * density
                val w = hintPaint.measureText(text)
                val x = 12f * density
                val y = height - 14f * density
                canvas.drawRect(x - pad, y - 12f * density - pad, x + w + pad, y + pad, labelBgPaint)
                canvas.drawText(text, x, y, hintPaint)
            }
        }
    }

    private fun drawDetections(
        canvas: Canvas,
        t: PreviewGeometryMapper.Transform,
        dets: List<Det>,
        paint: Paint,
        heldPaint: Paint,
        color: Int,
        labelOffsetY: Float
    ) {
        for (det in dets) {
            val mapped = t.mapRect(PreviewGeometryMapper.Rect(det.x1, det.y1, det.x2, det.y2))
            val visible = t.clipToViewport(mapped) ?: continue
            tmpRectF.set(visible.left, visible.top, visible.right, visible.bottom)
            canvas.drawRoundRect(tmpRectF, 6f * density, 6f * density, if (det.held) heldPaint else paint)
            drawLabel(
                canvas,
                det.label,
                tmpRectF.left,
                tmpRectF.bottom + 18f * density + labelOffsetY,
                if (det.held) (color and 0x00FFFFFF) or 0x99000000.toInt() else color
            )
        }
    }

    private fun drawHatch(canvas: Canvas, r: RectF) {
        canvas.save()
        canvas.clipRect(r)
        val spacing = 12f * density
        val h = r.height()
        var x = r.left - h
        while (x < r.right) {
            canvas.drawLine(x, r.bottom, x + h, r.top, hatchPaint)
            x += spacing
        }
        canvas.restore()
    }

    private fun drawLabel(canvas: Canvas, text: String, left: Float, top: Float, color: Int) {
        val pad = 4f * density
        val textW = labelPaint.measureText(text)
        val textH = 14f * density
        val x = left.coerceAtLeast(0f)
        val y = (top - pad).coerceAtLeast(textH + pad)
        canvas.drawRect(x, y - textH - pad, (x + textW + 2 * pad).coerceAtMost(width.toFloat()), y + pad / 2, labelBgPaint)
        labelPaint.color = color
        canvas.drawText(text, x + pad, y - pad / 2, labelPaint)
    }
}
