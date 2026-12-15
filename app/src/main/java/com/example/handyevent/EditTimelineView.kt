package com.example.handyevent

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import kotlin.math.abs

/**
 * Scrubbable timeline for the event editor.
 *
 * Shows the recording's duration with second ticks, the playhead, every layer rule as a span
 * (hidden layers hatched), and the pending selection's time window. Dragging scrubs; a tap on a
 * span selects its layer. All times are µs relative to the recording's first event.
 */
class EditTimelineView @JvmOverloads constructor(
    context: Context, attrs: AttributeSet? = null
) : View(context, attrs) {

    data class Span(
        val layerId: Int,
        val t0Us: Long,
        val t1Us: Long,
        val color: Int,
        val hidden: Boolean,
        val selected: Boolean,
        /** A multi-keyframe track's keyframe times, drawn as ticks on its bar (2026-11-28); null for other rules. */
        val keyTimesUs: LongArray? = null,
        /** The rule this span draws; with [spanEditing] on, a selected span's ends can be dragged (0: they cannot). */
        val ruleId: Int = 0
    )

    interface Callback {
        /** [released] is true for the final position of a drag or a plain tap. */
        fun onScrub(timeUs: Long, released: Boolean)
        fun onSpanTap(layerId: Int)
        /** A press on an end grip of rule [ruleId]'s span moved: its drag begins, unless this returns false. */
        fun onSpanEdgeBegin(ruleId: Int, start: Boolean): Boolean = false
        /** The dragged end is at [timeUs] (snapped); [released] on the last call of the drag, also when it is cancelled. */
        fun onSpanEdge(ruleId: Int, start: Boolean, timeUs: Long, released: Boolean) {}
        /** A tap on an end grip (no drag): show that end's frame; the rule stays as it is. */
        fun onSpanEdgeTap(ruleId: Int, start: Boolean) {}
    }

    var callback: Callback? = null

    /**
     * Edit mode's grips (2026-11-28): the selected layer's spans get a grip at each end, and dragging one retimes that
     * rule ([Callback.onSpanEdge]); a plain tap on a span still selects its layer.
     */
    var spanEditing: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            invalidate()
        }

    var durationUs: Long = 0L
        set(value) { field = value.coerceAtLeast(0L); invalidate() }

    var positionUs: Long = 0L
        set(value) { field = value.coerceAtLeast(0L); invalidate() }

    /** False until the seek index exists; the view then only displays. */
    var scrubEnabled: Boolean = false
        set(value) { field = value; invalidate() }

    private var spans: List<Span> = emptyList()
    private var spanRows: IntArray = IntArray(0)
    private var pendingT0 = -1L
    private var pendingT1 = -1L

    private val density = resources.displayMetrics.density
    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop
    private var downX = 0f
    private var downY = 0f
    private var dragging = false
    /** The grip under the press, which becomes a drag of that end once the finger moves past the touch slop. */
    private var gripCandidate: TimelineGrips.Grip? = null
    /** The end being dragged, its distance from the finger at the press (µs), its snap targets and last time. */
    private var edgeDrag: TimelineGrips.Grip? = null
    private var edgeGrabUs = 0L
    private var edgeTargets = LongArray(0)
    private var edgeLastUs = 0L
    /** Where the dragged end snapped (µs), drawn as a guide; -1 for none. */
    private var edgeSnapUs = -1L
    /** The keyframe a scrub last snapped to (µs), -1 for none: a new one gives a haptic tick. */
    private var lastKeySnapUs = -1L

    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF1C2941.toInt() }
    private val progressPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF0B8198.toInt() }
    private val tickPaint = Paint().apply { color = 0xFF425978.toInt(); strokeWidth = 1f * density }
    private val tickTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF99A8BF.toInt()
        textSize = 9f * density
        typeface = android.graphics.Typeface.MONOSPACE
    }
    private val spanPaint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val keyTickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.WHITE; strokeWidth = 1f * density }
    private val spanStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * density
    }
    private val hatchPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1f * density
    }
    private val gripPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF2ADDF5.toInt() }
    private val gripEdgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1f * density
        color = 0xFF0B1220.toInt()
    }
    private val snapGuidePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF2ADDF5.toInt()
        strokeWidth = 1f * density
    }
    private val pendingPaint = Paint().apply { color = 0x552ADDF5 }
    private val pendingEdgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF2ADDF5.toInt()
        strokeWidth = 2f * density
    }
    private val playheadPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        strokeWidth = 2f * density
    }
    private val playheadTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFF2ADDF5.toInt()
        textSize = 10f * density
        typeface = android.graphics.Typeface.MONOSPACE
        isFakeBoldText = true
    }
    private val disabledTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = 0xFFC2CDE0.toInt()
        textSize = 11f * density
        textAlign = Paint.Align.CENTER
    }
    private val thumbPath = Path()
    private val tmpRect = RectF()

    private val sidePad get() = 10f * density
    private val labelBand get() = 14f * density          // playhead time label
    private val spanBandTop get() = labelBand + 2f * density
    private val spanRowHeight get() = 9f * density
    private val maxRows = 3
    private val trackHeight get() = 8f * density
    private val tickBand get() = 12f * density

    fun setSpans(value: List<Span>) {
        spans = value.sortedBy { it.t0Us }
        // Greedy row packing: a span takes the first row whose last span ended before it starts.
        val rowEnd = LongArray(maxRows) { Long.MIN_VALUE }
        spanRows = IntArray(spans.size) { i ->
            val s = spans[i]
            var row = -1
            for (r in 0 until maxRows) if (rowEnd[r] <= s.t0Us) { row = r; break }
            if (row < 0) row = maxRows - 1
            rowEnd[row] = s.t1Us
            row
        }
        invalidate()
    }

    fun setPending(t0Us: Long, t1Us: Long) {
        pendingT0 = t0Us
        pendingT1 = t1Us
        invalidate()
    }

    fun clearPending() {
        pendingT0 = -1L
        pendingT1 = -1L
        invalidate()
    }

    private fun trackLeft() = sidePad
    private fun trackRight() = width - sidePad
    private fun trackTop() = spanBandTop + maxRows * spanRowHeight + 4f * density
    private fun xOf(timeUs: Long): Float {
        val d = durationUs
        if (d <= 0L) return trackLeft()
        val frac = (timeUs.toDouble() / d).coerceIn(0.0, 1.0)
        return (trackLeft() + frac * (trackRight() - trackLeft())).toFloat()
    }
    private fun timeAt(x: Float): Long {
        val d = durationUs
        if (d <= 0L) return 0L
        val frac = ((x - trackLeft()) / (trackRight() - trackLeft())).coerceIn(0f, 1f)
        return (frac.toDouble() * d).toLong()
    }

    /**
     * The time at [x] for scrubbing, snapped to a keyframe tick within 8 dp (2026-11-28): the frame on screen is then
     * that keyframe's, where the overlay draws its shape and "－关键帧" or a new tap + "＋关键帧" act on exactly it.
     */
    private fun scrubTimeAt(x: Float): Long {
        val key = keyNear(x)
        // A light tick when the playhead lands on a keyframe (not again while it stays there).
        if (key != null && key != lastKeySnapUs) performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        lastKeySnapUs = key ?: -1L
        return key ?: timeAt(x)
    }

    /** The keyframe tick within 8 dp of [x] (the nearest), or null. */
    private fun keyNear(x: Float): Long? {
        var best: Long? = null
        var bestDx = 8f * density
        for (s in spans) {
            val keys = s.keyTimesUs ?: continue
            for (k in keys) {
                val dx = abs(xOf(k) - x)
                if (dx <= bestDx) {
                    bestDx = dx
                    best = k
                }
            }
        }
        return best
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val desired = (trackTop() + trackHeight + tickBand + 4f * density).toInt()
        setMeasuredDimension(
            getDefaultSize(suggestedMinimumWidth, widthMeasureSpec),
            resolveSize(desired, heightMeasureSpec)
        )
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!scrubEnabled || durationUs <= 0L) return false
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                downX = event.x
                downY = event.y
                dragging = false
                edgeDrag = null
                edgeSnapUs = -1L
                gripCandidate = if (spanEditing) gripAt(event.x, event.y) else null
                parent?.requestDisallowInterceptTouchEvent(true)
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (!dragging && abs(event.x - downX) > touchSlop) {
                    dragging = true
                    // A press on a grip that moves drags that end (when the owner takes it), never the playhead.
                    val g = gripCandidate
                    gripCandidate = null
                    if (g != null && callback?.onSpanEdgeBegin(g.ruleId, g.start) == true) {
                        edgeDrag = g
                        edgeGrabUs = g.edgeUs - timeAt(downX)
                        edgeTargets = TimelineGrips.targets(spans, g.ruleId, durationUs, longArrayOf(positionUs))
                    }
                }
                val g = edgeDrag
                if (g != null) {
                    edgeMoved(g, event.x, released = false)
                } else if (dragging) {
                    positionUs = scrubTimeAt(event.x)
                    callback?.onScrub(positionUs, released = false)
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                val g = edgeDrag
                if (g != null) {
                    edgeMoved(g, event.x, released = true)
                } else if (dragging) {
                    positionUs = scrubTimeAt(event.x)
                    callback?.onScrub(positionUs, released = true)
                } else if (gripCandidate != null) {
                    // A tap on a grip keeps the layer selected and goes to that end.
                    gripCandidate?.let { callback?.onSpanEdgeTap(it.ruleId, it.start) }
                } else {
                    val hit = spanAt(event.x, event.y)
                    if (hit != null) {
                        callback?.onSpanTap(hit.layerId)
                    } else {
                        positionUs = scrubTimeAt(event.x)
                        callback?.onScrub(positionUs, released = true)
                    }
                }
                endGesture()
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                // A cancelled drag keeps what it shows, as a release there would: an end drag its last time, a scrub
                // its position (otherwise the owner stays in "scrubbing" and the playhead stops following playback).
                val g = edgeDrag
                if (g != null) {
                    callback?.onSpanEdge(g.ruleId, g.start, edgeLastUs, released = true)
                } else if (dragging) {
                    callback?.onScrub(positionUs, released = true)
                }
                endGesture()
                return true
            }
        }
        return true
    }

    private fun endGesture() {
        dragging = false
        gripCandidate = null
        edgeDrag = null
        edgeSnapUs = -1L
        lastKeySnapUs = -1L
        invalidate()
    }

    /** The end grip under a press in the span band, or null (see [TimelineGrips.at]). */
    private fun gripAt(x: Float, y: Float): TimelineGrips.Grip? {
        if (y < spanBandTop - 6f * density || y > trackTop() + 2f * density) return null
        val row = ((y - spanBandTop) / spanRowHeight).toInt().coerceIn(0, maxRows - 1)
        return TimelineGrips.at(spans, spanRows, row, x, 12f * density, 6f * density, durationUs) { xOf(it) }
    }

    /** The dragged end follows the finger (keeping its distance from it at the press), snapped within 8 dp. */
    private fun edgeMoved(g: TimelineGrips.Grip, x: Float, released: Boolean) {
        val raw = (timeAt(x) + edgeGrabUs).coerceIn(0L, durationUs)
        val width = (trackRight() - trackLeft()).coerceAtLeast(1f)
        val reachUs = (8f * density / width * durationUs).toLong()
        val snap = TimelineGrips.nearest(raw, edgeTargets, reachUs)
        // A light tick when the end lands on a target (not again while it stays there).
        if (!released && snap != null && snap != edgeSnapUs) performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
        edgeSnapUs = if (released) -1L else snap ?: -1L
        edgeLastUs = snap ?: raw
        callback?.onSpanEdge(g.ruleId, g.start, edgeLastUs, released)
        invalidate()
    }

    private fun spanAt(x: Float, y: Float): Span? {
        if (y < spanBandTop || y > trackTop()) return null
        val row = ((y - spanBandTop) / spanRowHeight).toInt().coerceIn(0, maxRows - 1)
        val slack = 6f * density
        for (i in spans.indices) {
            if (spanRows[i] != row) continue
            val s = spans[i]
            if (x >= xOf(s.t0Us) - slack && x <= xOf(s.t1Us) + slack) return s
        }
        return null
    }

    override fun onDraw(canvas: Canvas) {
        if (width <= 0) return
        val left = trackLeft()
        val right = trackRight()
        val top = trackTop()

        // Track and progress.
        tmpRect.set(left, top, right, top + trackHeight)
        canvas.drawRoundRect(tmpRect, trackHeight / 2, trackHeight / 2, trackPaint)
        if (durationUs > 0L) {
            tmpRect.set(left, top, xOf(positionUs), top + trackHeight)
            canvas.drawRoundRect(tmpRect, trackHeight / 2, trackHeight / 2, progressPaint)
        }

        // Ticks.
        if (durationUs > 0L) {
            val tickUs = when {
                durationUs <= 10_000_000L -> 1_000_000L
                durationUs <= 60_000_000L -> 5_000_000L
                durationUs <= 600_000_000L -> 30_000_000L
                else -> 60_000_000L
            }
            var t = 0L
            while (t <= durationUs) {
                val x = xOf(t)
                canvas.drawLine(x, top + trackHeight, x, top + trackHeight + 4f * density, tickPaint)
                val label = if (tickUs >= 60_000_000L) "${t / 60_000_000L}m" else "${t / 1_000_000L}s"
                val w = tickTextPaint.measureText(label)
                val tx = (x - w / 2).coerceIn(left, right - w)
                canvas.drawText(label, tx, top + trackHeight + tickBand, tickTextPaint)
                t += tickUs
            }
        }

        // Spans.
        for (i in spans.indices) {
            val s = spans[i]
            val rowTop = spanBandTop + spanRows[i] * spanRowHeight
            val x0 = xOf(s.t0Us)
            val x1 = maxOf(xOf(s.t1Us), x0 + 2f * density)
            tmpRect.set(x0, rowTop + 1f * density, x1, rowTop + spanRowHeight - 1f * density)
            spanPaint.color = (s.color and 0x00FFFFFF) or (if (s.hidden) 0x40000000 else 0xA0000000.toInt())
            canvas.drawRoundRect(tmpRect, 2f * density, 2f * density, spanPaint)
            if (s.hidden) {
                hatchPaint.color = s.color
                canvas.save()
                canvas.clipRect(tmpRect)
                var hx = tmpRect.left - tmpRect.height()
                while (hx < tmpRect.right) {
                    canvas.drawLine(hx, tmpRect.bottom, hx + tmpRect.height(), tmpRect.top, hatchPaint)
                    hx += 5f * density
                }
                canvas.restore()
            }
            if (s.selected) {
                spanStrokePaint.color = Color.WHITE
                canvas.drawRoundRect(tmpRect, 2f * density, 2f * density, spanStrokePaint)
            }
            // Keyframes: a short white tick each, so a followed track shows where its shapes were measured.
            s.keyTimesUs?.let { keys ->
                keyTickPaint.alpha = if (s.selected) 255 else 170
                for (k in keys) {
                    val kx = xOf(k)
                    if (kx < tmpRect.left || kx > tmpRect.right) continue
                    canvas.drawLine(kx, tmpRect.top, kx, tmpRect.bottom, keyTickPaint)
                }
            }
        }

        // End grips of the selected layer's spans (edit mode): a short bar at each end, a little taller than the row.
        if (spanEditing && durationUs > 0L) {
            val half = 2f * density
            for (i in spans.indices) {
                val s = spans[i]
                if (!s.selected || s.ruleId == 0) continue
                val rowTop = spanBandTop + spanRows[i] * spanRowHeight
                for (edge in longArrayOf(s.t0Us.coerceIn(0L, durationUs), s.t1Us.coerceIn(0L, durationUs))) {
                    val gx = xOf(edge)
                    tmpRect.set(gx - half, rowTop - 1f * density, gx + half, rowTop + spanRowHeight + 1f * density)
                    canvas.drawRoundRect(tmpRect, half, half, gripPaint)
                    canvas.drawRoundRect(tmpRect, half, half, gripEdgePaint)
                }
            }
            if (edgeSnapUs >= 0L) {
                val sx = xOf(edgeSnapUs)
                canvas.drawLine(sx, spanBandTop - 2f * density, sx, top + trackHeight + 2f * density, snapGuidePaint)
            }
        }

        // Pending window.
        if (pendingT0 >= 0L && pendingT1 > pendingT0 && durationUs > 0L) {
            val x0 = xOf(pendingT0)
            val x1 = xOf(pendingT1)
            canvas.drawRect(x0, spanBandTop, x1, top + trackHeight, pendingPaint)
            canvas.drawLine(x0, spanBandTop, x0, top + trackHeight, pendingEdgePaint)
            canvas.drawLine(x1, spanBandTop, x1, top + trackHeight, pendingEdgePaint)
        }

        // Playhead with its time label.
        if (durationUs > 0L) {
            val x = xOf(positionUs)
            canvas.drawLine(x, spanBandTop - 2f * density, x, top + trackHeight + 2f * density, playheadPaint)
            thumbPath.reset()
            thumbPath.moveTo(x - 5f * density, top + trackHeight + 2f * density)
            thumbPath.lineTo(x + 5f * density, top + trackHeight + 2f * density)
            thumbPath.lineTo(x, top + trackHeight - 4f * density)
            thumbPath.close()
            canvas.drawPath(thumbPath, playheadPaint)
            val label = String.format("%.3fs", positionUs / 1_000_000.0)
            val w = playheadTextPaint.measureText(label)
            canvas.drawText(label, (x - w / 2).coerceIn(left, right - w), labelBand - 3f * density, playheadTextPaint)
        }

        if (!scrubEnabled) {
            canvas.drawText(
                if (durationUs > 0L) "建立时间索引中…" else "等待时间索引",
                width / 2f, spanBandTop + spanRowHeight * 2, disabledTextPaint
            )
        }
    }
}
