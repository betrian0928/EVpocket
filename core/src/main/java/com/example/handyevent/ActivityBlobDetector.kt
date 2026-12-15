package com.example.handyevent

import kotlin.math.ceil

/**
 * Stand-in detector: boxes around clusters of event activity.
 *
 * It exists for two situations where MOS_S cannot run: the paired A/B on a phone without the
 * weight pack, and the probe chain on a PC. It counts events per [cell]×[cell] pixel cell, keeps
 * the cells clearly above the window's typical activity, and reports the bounding boxes of
 * 8-connected active-cell components, largest first. It finds things that move, not people. Its
 * one useful property is that a box exists exactly when events exist, so an edit that removes
 * the events removes the box, and the association engines downstream see the gap the edit made.
 *
 * [detectBlobs] also hands out each component's cells, which is what the automatic layering
 * needs to cut an object's pixel shape out of the window ([AutoLayerAnalyzer]).
 */
class ActivityBlobDetector(
    private val width: Int = SensorDefaults.CAM_W,
    private val height: Int = SensorDefaults.CAM_H,
    val cell: Int = DEFAULT_CELL,
    private val minCells: Int = DEFAULT_MIN_CELLS,
    private val maxDetections: Int = 16,
    private val label: String = "blob"
) {
    companion object {
        const val DEFAULT_CELL = 16
        const val DEFAULT_MIN_CELLS = 4
        /** A cell needs at least this many events to count as active, whatever the mean. */
        const val MIN_EVENTS_PER_CELL = 3
    }

    val cols = (width + cell - 1) / cell
    val rows = (height + cell - 1) / cell
    private val counts = IntArray(cols * rows)
    private val visited = BooleanArray(cols * rows)
    private val stack = IntArray(cols * rows)
    /** Cells in the order the fills visited them; a component owns one contiguous range. */
    private val order = IntArray(cols * rows)

    private class Component(
        var minCx: Int, var maxCx: Int, var minCy: Int, var maxCy: Int,
        var cells: Int, var events: Int, val start: Int
    )

    /** A detection together with the grid cells (`cy * cols + cx`) that form it. */
    class Blob(val detection: AlgorithmDetection, val cells: IntArray)

    /** [xs]/[ys] in sensor pixels, the first [count] entries; the arrays are not modified. */
    fun detect(xs: IntArray, ys: IntArray, count: Int): List<AlgorithmDetection> =
        detectBlobs(xs, ys, count).map { it.detection }

    /** [detect] with each component's cells, largest first. */
    fun detectBlobs(xs: IntArray, ys: IntArray, count: Int): List<Blob> {
        java.util.Arrays.fill(counts, 0)
        var total = 0
        for (i in 0 until count) {
            val cx = xs[i] / cell
            val cy = ys[i] / cell
            if (cx < 0 || cy < 0 || cx >= cols || cy >= rows) continue
            counts[cy * cols + cx]++
            total++
        }
        if (total == 0) return emptyList()

        // Half the mean of the non-empty cells: an object whose cells are all about equally busy
        // keeps every cell, while cells with a stray event or two drop out.
        var nonEmpty = 0
        for (c in counts) if (c > 0) nonEmpty++
        val threshold = maxOf(MIN_EVENTS_PER_CELL, ceil(0.5 * total / nonEmpty).toInt())

        java.util.Arrays.fill(visited, false)
        val components = ArrayList<Component>()
        var filled = 0
        for (seed in counts.indices) {
            if (visited[seed] || counts[seed] < threshold) continue
            val comp = Component(seed % cols, seed % cols, seed / cols, seed / cols, 0, 0, filled)
            var sp = 0
            stack[sp++] = seed
            visited[seed] = true
            while (sp > 0) {
                val idx = stack[--sp]
                val cx = idx % cols
                val cy = idx / cols
                comp.cells++
                comp.events += counts[idx]
                order[filled++] = idx
                if (cx < comp.minCx) comp.minCx = cx
                if (cx > comp.maxCx) comp.maxCx = cx
                if (cy < comp.minCy) comp.minCy = cy
                if (cy > comp.maxCy) comp.maxCy = cy
                for (dy in -1..1) for (dx in -1..1) {
                    if (dx == 0 && dy == 0) continue
                    val nx = cx + dx
                    val ny = cy + dy
                    if (nx < 0 || ny < 0 || nx >= cols || ny >= rows) continue
                    val n = ny * cols + nx
                    if (visited[n] || counts[n] < threshold) continue
                    visited[n] = true
                    stack[sp++] = n
                }
            }
            if (comp.cells >= minCells) components += comp
        }
        components.sortByDescending { it.events }
        return components.take(maxDetections).map { c ->
            Blob(
                AlgorithmDetection(
                    classId = 0,
                    label = label,
                    score = (c.events.toFloat() / total).coerceIn(0f, 1f),
                    box = AlgorithmBox(
                        (c.minCx * cell).toFloat(),
                        (c.minCy * cell).toFloat(),
                        ((c.maxCx + 1) * cell).coerceAtMost(width).toFloat(),
                        ((c.maxCy + 1) * cell).coerceAtMost(height).toFloat()
                    )
                ),
                order.copyOfRange(c.start, c.start + c.cells)
            )
        }
    }
}
