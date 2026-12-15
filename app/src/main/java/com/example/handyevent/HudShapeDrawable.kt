package com.example.handyevent

import android.content.res.ColorStateList
import android.content.res.Resources
import android.content.res.TypedArray
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Outline
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.drawable.Drawable
import android.os.Build
import android.util.AttributeSet
import org.xmlpull.v1.XmlPullParser

/**
 * The tech theme's panel shape: a rectangle with chamfered (cut) corners, a 1 px line, an optional
 * soft glow, cut edges drawn in an accent colour and corner brackets.
 *
 * Inflatable from XML (API 24+), so it nests in selectors and ripples like a `<shape>`:
 * ```
 * <com.example.handyevent.HudShapeDrawable xmlns:app="http://schemas.android.com/apk/res-auto"
 *     app:hudFillColor="@color/surface_2" app:hudStrokeColor="@color/outline_subtle"
 *     app:hudCut="6dp" app:hudCutCorners="topLeft|bottomRight" />
 * ```
 * A ripple without a mask is clipped to this drawable's alpha, so its press highlight keeps the
 * chamfer; [getOutline] reports the same convex path for elevation and outline clipping.
 */
class HudShapeDrawable() : Drawable() {

    private var state = State()
    private var mutated = false

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val glowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val accentPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.SQUARE
    }
    private val path = Path()
    private val accentPath = Path()
    private val shapeRect = RectF()
    private var alphaValue = 255
    private var pathDirty = true

    private constructor(state: State) : this() {
        this.state = state
    }

    /** Everything a copy needs; shared between drawables until [mutate]. */
    private class State : ConstantState() {
        var fillColor = Color.TRANSPARENT
        var fillEndColor = Color.TRANSPARENT
        var hasFillEnd = false
        var gradientHorizontal = false
        var strokeColor = Color.TRANSPARENT
        var strokeWidth = 0f
        var cut = 0f
        var cutCorners = TOP_LEFT or BOTTOM_RIGHT
        var accentColor = Color.TRANSPARENT
        var accentWidth = 0f
        var accentCutCorners = 0
        var bracketLength = 0f
        var bracketCorners = 0
        var glowColor = Color.TRANSPARENT
        var glowWidth = 0f
        var inset = 0f

        fun copy() = State().also {
            it.fillColor = fillColor; it.fillEndColor = fillEndColor; it.hasFillEnd = hasFillEnd
            it.gradientHorizontal = gradientHorizontal
            it.strokeColor = strokeColor; it.strokeWidth = strokeWidth
            it.cut = cut; it.cutCorners = cutCorners
            it.accentColor = accentColor; it.accentWidth = accentWidth; it.accentCutCorners = accentCutCorners
            it.bracketLength = bracketLength; it.bracketCorners = bracketCorners
            it.glowColor = glowColor; it.glowWidth = glowWidth; it.inset = inset
        }

        override fun newDrawable(): Drawable = HudShapeDrawable(this)
        override fun getChangingConfigurations(): Int = 0
    }

    override fun inflate(r: Resources, parser: XmlPullParser, attrs: AttributeSet, theme: Resources.Theme?) {
        super.inflate(r, parser, attrs, theme)
        val a = theme?.obtainStyledAttributes(attrs, R.styleable.HudShapeDrawable, 0, 0)
            ?: r.obtainAttributes(attrs, R.styleable.HudShapeDrawable)
        try {
            readAttributes(a, r.displayMetrics.density)
        } finally {
            a.recycle()
        }
        pathDirty = true
    }

    private fun readAttributes(a: TypedArray, density: Float) {
        val s = state
        s.fillColor = a.getColor(R.styleable.HudShapeDrawable_hudFillColor, s.fillColor)
        if (a.hasValue(R.styleable.HudShapeDrawable_hudFillEndColor)) {
            s.fillEndColor = a.getColor(R.styleable.HudShapeDrawable_hudFillEndColor, s.fillColor)
            s.hasFillEnd = true
        }
        s.gradientHorizontal = a.getBoolean(R.styleable.HudShapeDrawable_hudGradientHorizontal, s.gradientHorizontal)
        s.strokeColor = a.getColor(R.styleable.HudShapeDrawable_hudStrokeColor, s.strokeColor)
        s.strokeWidth = a.getDimension(
            R.styleable.HudShapeDrawable_hudStrokeWidth,
            if (Color.alpha(s.strokeColor) > 0) density else 0f
        )
        s.cut = a.getDimension(R.styleable.HudShapeDrawable_hudCut, s.cut)
        s.cutCorners = a.getInt(R.styleable.HudShapeDrawable_hudCutCorners, s.cutCorners)
        s.accentColor = a.getColor(R.styleable.HudShapeDrawable_hudAccentColor, s.accentColor)
        s.accentWidth = a.getDimension(R.styleable.HudShapeDrawable_hudAccentWidth, 1.5f * density)
        s.accentCutCorners = a.getInt(R.styleable.HudShapeDrawable_hudAccentCutCorners, s.accentCutCorners)
        s.bracketLength = a.getDimension(R.styleable.HudShapeDrawable_hudBracketLength, s.bracketLength)
        s.bracketCorners = a.getInt(R.styleable.HudShapeDrawable_hudBracketCorners, s.bracketCorners)
        s.glowColor = a.getColor(R.styleable.HudShapeDrawable_hudGlowColor, s.glowColor)
        s.glowWidth = a.getDimension(R.styleable.HudShapeDrawable_hudGlowWidth, if (Color.alpha(s.glowColor) > 0) 3f * density else 0f)
        s.inset = a.getDimension(R.styleable.HudShapeDrawable_hudInset, s.inset)
    }

    override fun onBoundsChange(bounds: Rect) {
        super.onBoundsChange(bounds)
        pathDirty = true
    }

    private fun rebuild() {
        val s = state
        val b = bounds
        // Keep the line (and its glow) inside the bounds: offset the outline by half the widest stroke.
        val half = maxOf(s.strokeWidth, s.glowWidth, s.accentWidth) / 2f
        shapeRect.set(b.left + s.inset + half, b.top + s.inset + half, b.right - s.inset - half, b.bottom - s.inset - half)
        val r = shapeRect
        val c = minOf(s.cut, r.width() / 2f, r.height() / 2f).coerceAtLeast(0f)
        val tl = if (s.cutCorners and TOP_LEFT != 0) c else 0f
        val tr = if (s.cutCorners and TOP_RIGHT != 0) c else 0f
        val br = if (s.cutCorners and BOTTOM_RIGHT != 0) c else 0f
        val bl = if (s.cutCorners and BOTTOM_LEFT != 0) c else 0f
        path.reset()
        path.moveTo(r.left + tl, r.top)
        path.lineTo(r.right - tr, r.top)
        if (tr > 0f) path.lineTo(r.right, r.top + tr)
        path.lineTo(r.right, r.bottom - br)
        if (br > 0f) path.lineTo(r.right - br, r.bottom)
        path.lineTo(r.left + bl, r.bottom)
        if (bl > 0f) path.lineTo(r.left, r.bottom - bl)
        path.lineTo(r.left, r.top + tl)
        path.close()

        accentPath.reset()
        val l = s.bracketLength
        val accentCuts = s.accentCutCorners and s.cutCorners
        for (corner in CORNERS) {
            val cutHere = when (corner) { TOP_LEFT -> tl; TOP_RIGHT -> tr; BOTTOM_RIGHT -> br; else -> bl }
            val bracket = l > 0f && s.bracketCorners and corner != 0
            val accentCut = cutHere > 0f && accentCuts and corner != 0
            if (!bracket && !accentCut) continue
            // Corner point and the unit directions along its horizontal and vertical edges.
            val (cx, cy) = when (corner) {
                TOP_LEFT -> r.left to r.top; TOP_RIGHT -> r.right to r.top
                BOTTOM_RIGHT -> r.right to r.bottom; else -> r.left to r.bottom
            }
            val hx = if (corner == TOP_LEFT || corner == BOTTOM_LEFT) 1f else -1f
            val vy = if (corner == TOP_LEFT || corner == TOP_RIGHT) 1f else -1f
            val reach = if (bracket) maxOf(l, cutHere) else cutHere
            // Horizontal edge end -> (cut) -> vertical edge end.
            accentPath.moveTo(cx + hx * reach, cy)
            accentPath.lineTo(cx + hx * cutHere, cy)
            accentPath.lineTo(cx, cy + vy * cutHere)
            accentPath.lineTo(cx, cy + vy * reach)
        }

        fillPaint.shader = if (s.hasFillEnd) {
            if (s.gradientHorizontal) LinearGradient(r.left, 0f, r.right, 0f, s.fillColor, s.fillEndColor, Shader.TileMode.CLAMP)
            else LinearGradient(0f, r.top, 0f, r.bottom, s.fillColor, s.fillEndColor, Shader.TileMode.CLAMP)
        } else null
        pathDirty = false
    }

    override fun draw(canvas: Canvas) {
        if (bounds.isEmpty) return
        if (pathDirty) rebuild()
        val s = state
        if (s.hasFillEnd || Color.alpha(s.fillColor) > 0) {
            fillPaint.color = if (s.hasFillEnd) applyAlpha(Color.WHITE) else applyAlpha(s.fillColor)
            canvas.drawPath(path, fillPaint)
        }
        if (s.glowWidth > 0f && Color.alpha(s.glowColor) > 0) {
            glowPaint.strokeWidth = s.glowWidth
            glowPaint.color = applyAlpha(s.glowColor)
            canvas.drawPath(path, glowPaint)
        }
        if (s.strokeWidth > 0f && Color.alpha(s.strokeColor) > 0) {
            strokePaint.strokeWidth = s.strokeWidth
            strokePaint.color = applyAlpha(s.strokeColor)
            canvas.drawPath(path, strokePaint)
        }
        if (!accentPath.isEmpty && Color.alpha(s.accentColor) > 0 && s.accentWidth > 0f) {
            accentPaint.strokeWidth = s.accentWidth
            accentPaint.color = applyAlpha(s.accentColor)
            canvas.drawPath(accentPath, accentPaint)
        }
    }

    /** A gradient keeps its own colours; the paint colour only carries the drawable's alpha. */
    private fun applyAlpha(color: Int): Int {
        if (alphaValue == 255) return color
        return (color and 0x00FFFFFF) or ((Color.alpha(color) * alphaValue / 255) shl 24)
    }

    override fun getOutline(outline: Outline) {
        if (pathDirty) rebuild()
        if (Build.VERSION.SDK_INT >= 30) outline.setPath(path) else @Suppress("DEPRECATION") outline.setConvexPath(path)
        outline.alpha = alphaValue / 255f
    }

    override fun setAlpha(alpha: Int) {
        if (alpha != alphaValue) {
            alphaValue = alpha
            invalidateSelf()
        }
    }

    override fun getAlpha(): Int = alphaValue

    override fun setColorFilter(colorFilter: ColorFilter?) {
        fillPaint.colorFilter = colorFilter
        strokePaint.colorFilter = colorFilter
        glowPaint.colorFilter = colorFilter
        accentPaint.colorFilter = colorFilter
        invalidateSelf()
    }

    /** A tint replaces the fill colour (gradient included), as a `<shape>`'s solid would be tinted. */
    override fun setTintList(tint: ColorStateList?) {
        if (tint == null) return
        mutate()
        state.fillColor = tint.defaultColor
        state.hasFillEnd = false
        pathDirty = true
        invalidateSelf()
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT

    override fun getConstantState(): ConstantState = state

    override fun mutate(): Drawable {
        if (!mutated && super.mutate() === this) {
            state = state.copy()
            mutated = true
        }
        return this
    }

    companion object {
        const val TOP_LEFT = 1
        const val TOP_RIGHT = 2
        const val BOTTOM_RIGHT = 4
        const val BOTTOM_LEFT = 8
        private val CORNERS = intArrayOf(TOP_LEFT, TOP_RIGHT, BOTTOM_RIGHT, BOTTOM_LEFT)
    }
}
