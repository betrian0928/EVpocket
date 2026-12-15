package com.example.handyevent

/**
 * Stand-in detector with fixed boxes: the frame is split into [cols]×[rows] regions and a
 * region "detects" whenever at least [minEvents] of the window's events fall inside it.
 *
 * Because the boxes never move, the association engine re-identifies a reappearing region
 * without any gating risk, so a gap in presence measures the engine's memory alone. That is
 * what the identity probe's known answer is about: an identity survives an absence iff the
 * absence is within the TTL. [ActivityBlobDetector] is the other stand-in; its boxes follow
 * the activity and therefore also exercise re-association, which is a different question.
 */
class RegionPresenceDetector(
    private val width: Int = SensorDefaults.CAM_W,
    private val height: Int = SensorDefaults.CAM_H,
    private val cols: Int = DEFAULT_COLS,
    private val rows: Int = DEFAULT_ROWS,
    private val minEvents: Int = DEFAULT_MIN_EVENTS,
    private val label: String = "region"
) {
    companion object {
        const val DEFAULT_COLS = 4
        const val DEFAULT_ROWS = 3
        /** On the thinned ≤ 32,768-event window; a quiet region stays absent. */
        const val DEFAULT_MIN_EVENTS = 50
    }

    private val counts = IntArray(cols * rows)
    private val regionWidth = (width + cols - 1) / cols
    private val regionHeight = (height + rows - 1) / rows

    /** [xs]/[ys] in sensor pixels, the first [count] entries; the arrays are not modified. */
    fun detect(xs: IntArray, ys: IntArray, count: Int): List<AlgorithmDetection> {
        java.util.Arrays.fill(counts, 0)
        var total = 0
        for (i in 0 until count) {
            val cx = xs[i] / regionWidth
            val cy = ys[i] / regionHeight
            if (cx < 0 || cy < 0 || cx >= cols || cy >= rows) continue
            counts[cy * cols + cx]++
            total++
        }
        if (total == 0) return emptyList()
        val out = ArrayList<AlgorithmDetection>()
        for (idx in counts.indices) {
            val n = counts[idx]
            if (n < minEvents) continue
            val cx = idx % cols
            val cy = idx / cols
            out += AlgorithmDetection(
                classId = 0,
                label = label,
                score = (n.toFloat() / total).coerceIn(0f, 1f),
                box = AlgorithmBox(
                    (cx * regionWidth).toFloat(),
                    (cy * regionHeight).toFloat(),
                    ((cx + 1) * regionWidth).coerceAtMost(width).toFloat(),
                    ((cy + 1) * regionHeight).coerceAtMost(height).toFloat()
                )
            )
        }
        return out
    }
}
