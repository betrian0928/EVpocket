package com.example.handyevent

import kotlin.math.abs

/**
 * The end grips of the phone timeline (2026-11-28). In edit mode the picked layer's spans get a grip at each end;
 * dragging one retimes that rule through the core's [LayerEdits.withStart] / [LayerEdits.withEnd], as the PC
 * timeline's grips do. Kept apart from [EditTimelineView] so the hit test and the snapping are plain functions.
 * Times are µs after the recording's first event, as everywhere on the timeline.
 */
internal object TimelineGrips {
    /** How much farther a press outside a span counts than one inside it, at the same distance from the end. */
    private const val SIDE_BIAS_PX = 0.5f

    /** One grip: the rule, which end, and where that end is drawn (clamped to the recording). */
    data class Grip(val ruleId: Int, val start: Boolean, val edgeUs: Long)

    /**
     * The grip a press at [x] in span row [row] takes, or null. Only spans that are selected and carry a rule id have
     * grips. A grip reaches [reachPx] outwards and, inside a narrow span, at most a third of its width inwards, so the
     * two ends of a short span stay apart; the nearest grip wins, and one in another row than [row] counts
     * [rowPenaltyPx] farther, so spans drawn on top of each other go by the row pressed.
     */
    fun at(
        spans: List<EditTimelineView.Span>,
        rows: IntArray,
        row: Int,
        x: Float,
        reachPx: Float,
        rowPenaltyPx: Float,
        durationUs: Long,
        xOf: (Long) -> Float
    ): Grip? {
        var best: Grip? = null
        var bestD = Float.MAX_VALUE
        for (i in spans.indices) {
            val s = spans[i]
            if (!s.selected || s.ruleId == 0) continue
            val a = s.t0Us.coerceIn(0L, durationUs)
            val b = s.t1Us.coerceIn(0L, durationUs)
            val x0 = xOf(a)
            val x1 = xOf(b)
            val inner = minOf(reachPx, (x1 - x0) / 3f)
            val penalty = if (rows.getOrNull(i) == row) 0f else rowPenaltyPx
            // A press outside its span counts a little farther: where one span ends and the next begins at the same
            // place (touching spans share a row), the side the finger is on picks the grip.
            if (x >= x0 - reachPx && x <= x0 + inner) {
                val d = abs(x - x0) + penalty + (if (x < x0) SIDE_BIAS_PX else 0f)
                if (d < bestD) {
                    bestD = d
                    best = Grip(s.ruleId, true, a)
                }
            }
            if (x >= x1 - inner && x <= x1 + reachPx) {
                val d = abs(x - x1) + penalty + (if (x > x1) SIDE_BIAS_PX else 0f)
                if (d < bestD) {
                    bestD = d
                    best = Grip(s.ruleId, false, b)
                }
            }
        }
        return best
    }

    /**
     * Where a dragged end can snap: the recording's two ends, [extra] (the playhead when the drag began; negative
     * values are skipped) and both ends of every span of another rule than [ruleId].
     */
    fun targets(spans: List<EditTimelineView.Span>, ruleId: Int, durationUs: Long, extra: LongArray): LongArray {
        val out = ArrayList<Long>(2 + extra.size + 2 * spans.size)
        out += 0L
        out += durationUs
        for (e in extra) if (e >= 0L) out += e
        for (s in spans) if (s.ruleId != ruleId) {
            out += s.t0Us.coerceIn(0L, durationUs)
            out += s.t1Us.coerceIn(0L, durationUs)
        }
        return out.toLongArray()
    }

    /** The target nearest [tUs] within [reachUs] (the earlier one on a tie), or null. */
    fun nearest(tUs: Long, targets: LongArray, reachUs: Long): Long? {
        var best = 0L
        var bestD = Long.MAX_VALUE
        for (c in targets) {
            val d = abs(c - tUs)
            if (d > reachUs) continue
            if (d < bestD || (d == bestD && c < best)) {
                best = c
                bestD = d
            }
        }
        return if (bestD == Long.MAX_VALUE) null else best
    }
}
