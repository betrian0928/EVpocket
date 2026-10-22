package com.example.handyevent

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.hypot

/** A rectangular selection in view coordinates; the controller owns its source mapping. */
class CommonRoiOverlay @JvmOverloads constructor(context: Context, attrs: AttributeSet? = null) :
    View(context, attrs) {
    private val density = resources.displayMetrics.density
    private val line = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF70D6FF.toInt(); style = Paint.Style.STROKE; strokeWidth = 2f * density
    }
    private val shade = Paint().apply { color = 0x66000000 }
    private val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = line.color; textSize = 12f * density
    }
    private var region: RectF? = null
    private var editable = false
    private var label = ""
    private var handle = -1
    private var lastX = 0f
    private var lastY = 0f

    internal fun show(rect: RectF?, editing: Boolean, title: String) {
        region = rect?.let(::RectF)
        editable = editing
        label = title
        // Keep measured bounds available before the first selection.
        visibility = if (rect != null) VISIBLE else INVISIBLE
        contentDescription = title
        invalidate()
    }

    internal fun selectedRect(): RectF? = region?.let(::RectF)

    override fun onDraw(canvas: Canvas) {
        val r = region ?: return
        canvas.drawRect(0f, 0f, width.toFloat(), r.top.coerceAtLeast(0f), shade)
        canvas.drawRect(0f, r.bottom.coerceAtMost(height.toFloat()), width.toFloat(), height.toFloat(), shade)
        canvas.drawRect(0f, r.top, r.left.coerceAtLeast(0f), r.bottom, shade)
        canvas.drawRect(r.right.coerceAtMost(width.toFloat()), r.top, width.toFloat(), r.bottom, shade)
        canvas.drawRect(r, line)
        canvas.drawText(label, 10f * density, 20f * density, text)
        if (editable) for ((x, y) in corners(r)) canvas.drawCircle(x, y, 6f * density, line)
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        val r = region ?: return false
        if (!editable) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val nearest = corners(r).mapIndexed { i, (x, y) -> i to hypot(event.x - x, event.y - y) }
                    .minByOrNull { it.second }!!
                handle = if (nearest.second <= 28f * density) nearest.first else if (r.contains(event.x, event.y)) 4 else -1
                if (handle < 0) return false
                lastX = event.x; lastY = event.y
                parent.requestDisallowInterceptTouchEvent(true)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (handle < 0) return false
                val gap = minOf(32f * density, width / 5f, height / 5f)
                val x = event.x.coerceIn(0f, width.toFloat())
                val y = event.y.coerceIn(0f, height.toFloat())
                when (handle) {
                    0 -> { r.left = x.coerceAtMost(r.right - gap); r.top = y.coerceAtMost(r.bottom - gap) }
                    1 -> { r.right = x.coerceAtLeast(r.left + gap); r.top = y.coerceAtMost(r.bottom - gap) }
                    2 -> { r.right = x.coerceAtLeast(r.left + gap); r.bottom = y.coerceAtLeast(r.top + gap) }
                    3 -> { r.left = x.coerceAtMost(r.right - gap); r.bottom = y.coerceAtLeast(r.top + gap) }
                    4 -> r.offset((event.x - lastX).coerceIn(-r.left, width - r.right),
                        (event.y - lastY).coerceIn(-r.top, height - r.bottom))
                }
                lastX = event.x; lastY = event.y
                invalidate()
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (handle < 0) return false
                handle = -1
                parent.requestDisallowInterceptTouchEvent(false)
                if (event.actionMasked == MotionEvent.ACTION_UP) performClick()
                return true
            }
        }
        return false
    }

    override fun performClick(): Boolean { super.performClick(); return true }
    private fun corners(r: RectF) = listOf(r.left to r.top, r.right to r.top, r.right to r.bottom, r.left to r.bottom)
}
