package com.example.handyevent

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import androidx.core.content.ContextCompat

/**
 * A viewfinder overlay for the tech theme: corner brackets, edge ticks and a centre crosshair,
 * drawn with thin lines over a camera or event canvas. It never takes touches (clicks fall through
 * to the views below) and is hidden from accessibility.
 */
class HudFrameView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    private val density = resources.displayMetrics.density
    private var frameColor = ContextCompat.getColor(context, R.color.brand_cyan)
    private var frameInset = 6f * density
    private var bracketLength = 18f * density
    private var showCrosshair = true
    private var showTicks = true

    private val bracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.SQUARE
    }
    private val tickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val crossPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }

    init {
        isClickable = false
        isFocusable = false
        importantForAccessibility = IMPORTANT_FOR_ACCESSIBILITY_NO
        if (attrs != null) {
            val a = context.obtainStyledAttributes(attrs, R.styleable.HudFrameView, defStyleAttr, 0)
            try {
                frameColor = a.getColor(R.styleable.HudFrameView_hudFrameColor, frameColor)
                frameInset = a.getDimension(R.styleable.HudFrameView_hudFrameInset, frameInset)
                bracketLength = a.getDimension(R.styleable.HudFrameView_hudFrameBracket, bracketLength)
                showCrosshair = a.getBoolean(R.styleable.HudFrameView_hudFrameCrosshair, showCrosshair)
                showTicks = a.getBoolean(R.styleable.HudFrameView_hudFrameTicks, showTicks)
            } finally {
                a.recycle()
            }
        }
        applyColor()
    }

    fun setFrameColor(color: Int) {
        frameColor = color
        applyColor()
        invalidate()
    }

    private fun applyColor() {
        bracketPaint.color = withAlpha(frameColor, 0.85f)
        bracketPaint.strokeWidth = 1.5f * density
        tickPaint.color = withAlpha(frameColor, 0.35f)
        tickPaint.strokeWidth = 1f * density
        crossPaint.color = withAlpha(frameColor, 0.45f)
        crossPaint.strokeWidth = 1f * density
    }

    private fun withAlpha(color: Int, fraction: Float): Int =
        (color and 0x00FFFFFF) or ((Color.alpha(color) * fraction).toInt() shl 24)

    override fun onDraw(canvas: Canvas) {
        val l = frameInset
        val t = frameInset
        val r = width - frameInset
        val b = height - frameInset
        if (r - l < 4 * bracketLength || b - t < 4 * bracketLength) return
        val k = bracketLength
        // Corner brackets.
        canvas.drawLine(l, t + k, l, t, bracketPaint); canvas.drawLine(l, t, l + k, t, bracketPaint)
        canvas.drawLine(r - k, t, r, t, bracketPaint); canvas.drawLine(r, t, r, t + k, bracketPaint)
        canvas.drawLine(r, b - k, r, b, bracketPaint); canvas.drawLine(r, b, r - k, b, bracketPaint)
        canvas.drawLine(l + k, b, l, b, bracketPaint); canvas.drawLine(l, b, l, b - k, bracketPaint)

        if (showTicks) {
            // Twelve divisions along the width, eight along the height; quarters get a longer tick.
            val short = 4f * density
            val long = 8f * density
            val w = r - l
            val h = b - t
            for (i in 1 until 12) {
                if (i == 1 || i == 11) continue          // keep clear of the brackets
                val x = l + w * i / 12f
                val len = if (i % 3 == 0) long else short
                canvas.drawLine(x, t, x, t + len, tickPaint)
                canvas.drawLine(x, b, x, b - len, tickPaint)
            }
            for (i in 1 until 8) {
                if (i == 1 || i == 7) continue
                val y = t + h * i / 8f
                val len = if (i % 2 == 0) long else short
                canvas.drawLine(l, y, l + len, y, tickPaint)
                canvas.drawLine(r, y, r - len, y, tickPaint)
            }
        }

        if (showCrosshair) {
            val cx = (l + r) / 2f
            val cy = (t + b) / 2f
            val arm = 9f * density
            val gap = 3f * density
            canvas.drawLine(cx - gap - arm, cy, cx - gap, cy, crossPaint)
            canvas.drawLine(cx + gap, cy, cx + gap + arm, cy, crossPaint)
            canvas.drawLine(cx, cy - gap - arm, cx, cy - gap, crossPaint)
            canvas.drawLine(cx, cy + gap, cx, cy + gap + arm, crossPaint)
        }
    }
}
