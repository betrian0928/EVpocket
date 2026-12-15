package com.example.handyevent

import java.util.Locale

/**
 * Per-pixel "last event" map maintained by the playback thread for the stream it presents.
 *
 * It is the editor's notion of "what is on screen right now": a tap selects the connected set
 * of pixels that fired within the accumulation window, independent of which render backend
 * drew the frame. It is only read while playback is paused, so no locking is needed.
 */
class ActivityMap(val width: Int, val height: Int) {
    companion object {
        const val NEVER = Int.MIN_VALUE
    }

    val lastTs = IntArray(width * height) { NEVER }

    fun clear() {
        lastTs.fill(NEVER)
    }

    fun mark(x: Int, y: Int, ts: Int) {
        if (x in 0 until width && y in 0 until height) lastTs[y * width + x] = ts
    }

    /** Decoder packing: `(x shl 11) or (y shl 1) or polarity`. */
    fun markBatch(xyp: IntArray, ts: IntArray, offset: Int, count: Int) {
        val w = width
        val h = height
        val end = offset + count
        for (i in offset until end) {
            val packed = xyp[i]
            val x = packed ushr 11
            // y occupies bits 1..10 (720 rows); bit 11 already belongs to x, so mask 10 bits.
            val y = (packed ushr 1) and 0x3FF
            if (x < w && y < h) lastTs[y * w + x] = ts[i]
        }
    }

    fun isActive(index: Int, nowUs: Int, windowUs: Int): Boolean {
        val t = lastTs[index]
        return t != NEVER && t <= nowUs && nowUs - t <= windowUs
    }
}

/** Connected-component selection on an [ActivityMap]; pure Kotlin, JVM-tested. */
object ClusterSelector {

    data class Selection(
        /** Half-open sensor box, already padded by the requested margin and clamped. */
        val x0: Int,
        val y0: Int,
        val x1: Int,
        val y1: Int,
        val pixelCount: Int,
        val seedX: Int,
        val seedY: Int,
        /** True when the flood fill hit [maxPixels] and the box may be smaller than the cluster. */
        val truncated: Boolean,
        /**
         * The cluster's pixels over the box, each grown by the link radius (a pixel that close
         * would have joined had it fired): the shape a rule gets instead of the whole box.
         */
        val mask: PixelMask? = null,
        /**
         * Null when the plain rule picked the cluster. Otherwise the plain flood fill percolated (in a dense frame the
         * background itself is connected at the link radius) and the cluster is the seed's dense class: active pixels
         * whose share of active neighbours is at least this percent, the frame's own sparse/dense split.
         */
        val densityGatePercent: Int? = null,
        /**
         * True when the plain flood fill percolated and is the answer anyway (the seed is in the sparse class, or the
         * density fallback is off, or no dense pixel was where [selectNear] looked): the selection is the frame's
         * connected background rather than an object.
         */
        val percolated: Boolean = false,
        /** The sensor the selection was made on (0: unknown), for [spansHeight] / [spansWidth]. */
        val frameWidth: Int = 0,
        val frameHeight: Int = 0
    ) {
        val width: Int get() = x1 - x0
        val height: Int get() = y1 - y0

        /**
         * The box runs from the sensor's top to its bottom (or left to right). On EVIMO2 (2026-11-28) such selections
         * were an object joined to a large part of the background (most at precision <= 0.10 after a follow); the summary
         * says so, as it says "连成背景" for a fill that percolated.
         */
        val spansHeight: Boolean get() = frameHeight > 0 && y0 == 0 && y1 >= frameHeight
        val spansWidth: Boolean get() = frameWidth > 0 && x0 == 0 && x1 >= frameWidth

        /** The line the phone's playback page and the desktop show for a tapped cluster (one formatter, one wording). */
        fun summary(): String = String.format(
            Locale.US, "集团 %,d px · 掩码 %,d px · 框 %d×%d @ (%d,%d)", pixelCount, mask?.count ?: 0, width, height, x0, y0
        ) + (densityGatePercent?.let { " · 密度门 $it%" } ?: "") + (if (truncated) " · 已截断" else "") +
            (if (percolated && !truncated) " · 连成背景" else "") +
            (if (percolated || truncated) "" else when {
                spansHeight && spansWidth -> " · 贯通全画面"
                spansHeight -> " · 上下贯通"
                spansWidth -> " · 左右贯通"
                else -> ""
            }) + (if (pixelCount < SPECK_PIXELS) " · 孤点" else "")
    }

    /**
     * Below this many pixels a tapped cluster is flagged " · 孤点" (2026-11-28): on EVIMO2 all 6 such taps (1–14 px)
     * were made when the object emitted almost nothing, and no follow from them got anywhere; tap another frame or
     * draw a box instead.
     */
    const val SPECK_PIXELS = 20

    /**
     * Selects the cluster under a tap.
     *
     * The seed snaps to the nearest active pixel within [seedRadius]; pixels within
     * [linkRadius] (Chebyshev) of a cluster pixel join it, which bridges the one-pixel gaps
     * typical of edge events. Returns null when nothing recent is near the tap.
     *
     * That plain rule fails in a dense frame: once the share of active pixels passes the percolation threshold of
     * the link neighbourhood (about 14 % for a 5×5 one), the background is one connected set and every tap returns
     * it, hitting [maxPixels]. So when the plain fill percolates (it is truncated, covers more than [spreadPercent] of
     * the frame, or its box reaches all four sides of the sensor) and [densityFallback] is on, the frame's active pixels are split into a sparse
     * and a dense class by their share of active pixels in a (2·[densityRadius]+1)² box ([otsuThreshold] over the
     * whole frame), and a seed in the dense class gets its dense pixels, linked 8-connected. A moving object is
     * denser than the speckle around it, so it separates; a seed in the sparse class, or an object no denser than its
     * surroundings, keeps the plain answer. A frame that does not percolate gets exactly the plain rule's result.
     * Levels and sums are integers and the one ratio is an IEEE double, so the phone and the desktop select the same
     * pixels.
     */
    fun selectAt(
        map: ActivityMap,
        tapX: Int,
        tapY: Int,
        nowUs: Int,
        windowUs: Int,
        seedRadius: Int = 12,
        linkRadius: Int = 2,
        maxPixels: Int = 250_000,
        margin: Int = 3,
        densityFallback: Boolean = true,
        densityRadius: Int = 4,
        spreadPercent: Int = 25
    ): Selection? {
        val w = map.width
        val h = map.height
        var seed = -1
        var bestDist = Int.MAX_VALUE
        for (dy in -seedRadius..seedRadius) {
            val y = tapY + dy
            if (y < 0 || y >= h) continue
            for (dx in -seedRadius..seedRadius) {
                val x = tapX + dx
                if (x < 0 || x >= w) continue
                val idx = y * w + x
                if (!map.isActive(idx, nowUs, windowUs)) continue
                val dist = dx * dx + dy * dy
                if (dist < bestDist) {
                    bestDist = dist
                    seed = idx
                }
            }
        }
        if (seed < 0) return null

        val plain = flood(map, seed, nowUs, windowUs, linkRadius, maxPixels, gate = null)
        // A fill whose box reaches all four sides of the sensor is the frame's connected background as well, even
        // under the spread share; the follow already treats such a box as background (2026-11-28: on EVIMO2 with the
        // background layer hidden, a 67 k px fill over the whole 640×480 frame swallowed an object that the density
        // class keeps apart in the A view, and the follow then went with the frame).
        val framing = plain.minX <= margin && plain.minY <= margin && plain.maxX + 1 + margin >= w && plain.maxY + 1 + margin >= h
        val percolated = plain.truncated || framing || plain.count.toLong() * 100 > spreadPercent.toLong() * w * h
        if (!densityFallback || !percolated) return selection(plain, map, seed, linkRadius, margin, gatePercent = null, percolated = percolated)
        val gate = DensityGate(map, nowUs, windowUs, densityRadius)
        // A seed in the sparse class has no denser object around it to separate: keep the plain answer.
        if (!gate.admits(seed % w, seed / w)) return selection(plain, map, seed, linkRadius, margin, gatePercent = null, percolated = true)
        val dense = flood(map, seed, nowUs, windowUs, link = 1, maxPixels = maxPixels, gate = gate)
        return selection(dense, map, seed, linkRadius, margin, gatePercent = gate.percent)
    }

    /**
     * The follow's selection (2026-11-28): the clusters where an object is predicted to be. The prediction is the
     * object's last shape, [shape] with its top-left corner at ([shapeX0], [shapeY0]) (it may hang off the sensor),
     * grown by [reach] pixels for the prediction's error.
     *
     * Every active pixel inside the grown shape that no cluster holds yet seeds a fill at [linkRadius], as a tap does.
     * The cluster with the most pixels inside is kept; so is every other one that lies mostly inside (at least
     * [minInsidePercent] % of its pixels), has at least [minPixels] pixels and is at least [minSharePercent] % of that
     * first one. So an object's fragments join, while speckle and a neighbour that only touches the shape stay out.
     * Unlike a tap, which takes the nearest active pixel, this does not depend on where inside the shape a pixel
     * happens to fire: an object's centroid often lies in its empty middle, next to a stray event.
     *
     * When a cluster that would be kept percolates, as in [selectAt] (it hits [maxPixels] or spreads over
     * [spreadPercent] of the frame), or the fills together outgrow twice [maxPixels], the fills are done again on the
     * frame's dense class; a percolating background that only reaches into the grown margin and would not be kept
     * leaves the plain answer alone. With no dense pixel inside the shape, the plain answer comes back flagged
     * [Selection.percolated]. Null when no active pixel is inside the grown shape.
     */
    fun selectNear(
        map: ActivityMap,
        shape: PixelMask,
        shapeX0: Int,
        shapeY0: Int,
        reach: Int,
        nowUs: Int,
        windowUs: Int,
        linkRadius: Int = 2,
        maxPixels: Int = 250_000,
        margin: Int = 3,
        minPixels: Int = 4,
        minSharePercent: Int = 5,
        minInsidePercent: Int = 50,
        densityFallback: Boolean = true,
        densityRadius: Int = 4,
        spreadPercent: Int = 25
    ): Selection? {
        val w = map.width
        val h = map.height
        val region = Region(shape, shapeX0, shapeY0, reach.coerceAtLeast(0), w, h)
        if (region.x0 >= region.x1 || region.y0 >= region.y1) return null
        val budget = minOf(w.toLong() * h, 2L * maxPixels).toInt()
        val spread = spreadPercent.toLong() * w * h
        val plain = fills(map, region, nowUs, windowUs, linkRadius, maxPixels, budget, gate = null) ?: return null
        val keep = choose(plain, minPixels, minSharePercent, minInsidePercent)
        val percolated = plain.exhausted || (0 until plain.n).any { keep[it] && (plain.truncated[it] || plain.size(it).toLong() * 100 > spread) }
        if (!percolated || !densityFallback) {
            return selectionOf(plain, keep, map, linkRadius, margin, null, percolated)
        }
        val gate = DensityGate(map, nowUs, windowUs, densityRadius)
        val dense = fills(map, region, nowUs, windowUs, 1, maxPixels, budget, gate)
            ?: return selectionOf(plain, keep, map, linkRadius, margin, null, percolated = true)
        return selectionOf(dense, choose(dense, minPixels, minSharePercent, minInsidePercent), map, linkRadius, margin, gate.percent, percolated = false)
    }

    /**
     * Where [selectNear] looks: a shape placed on the sensor and grown by [reach]. [contains] reads an integral image
     * of the shape, so any reach costs the same.
     */
    private class Region(shape: PixelMask, private val sx0: Int, private val sy0: Int, private val reach: Int, w: Int, h: Int) {
        private val sw = shape.width
        private val sh = shape.height
        private val stride = sw + 1
        private val sums = IntArray((sw + 1) * (sh + 1))
        /** The grown shape's box on the sensor, half-open; empty when the shape is off the sensor. */
        val x0 = maxOf(0, sx0 - reach)
        val y0 = maxOf(0, sy0 - reach)
        val x1 = minOf(w, sx0 + sw + reach)
        val y1 = minOf(h, sy0 + sh + reach)

        init {
            for (my in 0 until sh) {
                var run = 0
                for (mx in 0 until sw) {
                    if (shape[mx, my]) run++
                    sums[(my + 1) * stride + mx + 1] = sums[my * stride + mx + 1] + run
                }
            }
        }

        /** The reach the region was grown by. */
        val grownBy: Int get() = reach

        /** True when a pixel of the shape is within [r] (Chebyshev; the region's reach by default) of sensor pixel ([x], [y]). */
        fun contains(x: Int, y: Int, r: Int = reach): Boolean {
            val mx = x - sx0
            val my = y - sy0
            val xa = maxOf(0, mx - r)
            val xb = minOf(sw, mx + r + 1)
            val ya = maxOf(0, my - r)
            val yb = minOf(sh, my + r + 1)
            if (xa >= xb || ya >= yb) return false
            return sums[yb * stride + xb] - sums[ya * stride + xb] - sums[yb * stride + xa] + sums[ya * stride + xa] > 0
        }
    }

    /** The clusters seeded inside a [Region], their pixels back to back: cluster k is `pixels[start[k] until start[k + 1])`. */
    private class Clusters(
        val pixels: IntArray,
        val start: IntArray,
        val inside: IntArray,
        val truncated: BooleanArray,
        val n: Int,
        /** The fills together outgrew their budget: the seeds left over were never filled. */
        val exhausted: Boolean
    ) {
        fun size(k: Int): Int = start[k + 1] - start[k]
    }

    /**
     * Breadth-first fills from every active, unvisited pixel inside [region] (at [link], through [gate] when given):
     * first the pixels inside the shape itself, then the rest of the grown shape, so the object is filled before
     * whatever clutter the margin reaches into, and a budget spent on that clutter cannot keep it out. Running out of
     * budget counts ([Clusters.exhausted]) only while seeds inside the shape itself were left unfilled.
     */
    private fun fills(
        map: ActivityMap,
        region: Region,
        nowUs: Int,
        windowUs: Int,
        link: Int,
        maxPixels: Int,
        budget: Int,
        gate: DensityGate?
    ): Clusters? {
        val w = map.width
        val h = map.height
        val visited = BooleanArray(w * h)
        val pixels = IntArray(budget)
        var starts = IntArray(16)
        var inside = IntArray(16)
        var truncs = BooleanArray(16)
        var n = 0
        var tail = 0
        var exhausted = false
        val passes = if (region.grownBy > 0) intArrayOf(0, region.grownBy) else intArrayOf(0)
        seeds@ for (r in passes) for (y in region.y0 until region.y1) {
            val row = y * w
            for (x in region.x0 until region.x1) {
                val seed = row + x
                if (visited[seed] || !map.isActive(seed, nowUs, windowUs) || !region.contains(x, y, r)) continue
                if (gate != null && !gate.admits(x, y)) continue
                if (tail == budget) {
                    if (r == 0) exhausted = true
                    break@seeds
                }
                if (n + 1 >= starts.size) {
                    starts = starts.copyOf(starts.size * 2)
                    inside = inside.copyOf(inside.size * 2)
                    truncs = truncs.copyOf(truncs.size * 2)
                }
                val begin = tail
                pixels[tail++] = seed
                visited[seed] = true
                var head = begin
                var count = 0
                var truncated = false
                fill@ while (head < tail) {
                    val p = pixels[head++]
                    val cx = p % w
                    val cy = p / w
                    if (region.contains(cx, cy)) count++
                    for (dy in -link..link) {
                        val ny = cy + dy
                        if (ny < 0 || ny >= h) continue
                        for (dx in -link..link) {
                            val nx = cx + dx
                            if (nx < 0 || nx >= w) continue
                            val q = ny * w + nx
                            if (visited[q] || !map.isActive(q, nowUs, windowUs)) continue
                            if (gate != null && !gate.admits(nx, ny)) continue
                            visited[q] = true
                            if (tail - begin >= maxPixels || tail == budget) {
                                truncated = true
                                break@fill
                            }
                            pixels[tail++] = q
                        }
                    }
                }
                // The pixels queued but not expanded when the fill stopped still belong to it; count those inside.
                while (head < tail) {
                    val p = pixels[head++]
                    if (region.contains(p % w, p / w)) count++
                }
                starts[n] = begin
                inside[n] = count
                truncs[n] = truncated
                n++
                starts[n] = tail
                // The budget is spent: the seeds left over would only start fills that cannot hold a pixel.
                if (tail == budget) {
                    if (r == 0) exhausted = true
                    break@seeds
                }
            }
        }
        if (n == 0) return null
        return Clusters(pixels, starts, inside, truncs, n, exhausted)
    }

    /** [selectNear]'s choice among [c]: the cluster with the most pixels inside ([best]), and the others that lie mostly inside. */
    private fun choose(c: Clusters, minPixels: Int, minSharePercent: Int, minInsidePercent: Int): BooleanArray {
        val best = best(c)
        val bestSize = c.size(best)
        val keep = BooleanArray(c.n)
        keep[best] = true
        for (k in 0 until c.n) {
            if (k == best) continue
            val s = c.size(k)
            if (s < minPixels || s.toLong() * 100 < minSharePercent.toLong() * bestSize) continue
            if (c.inside[k].toLong() * 100 < minInsidePercent.toLong() * s) continue
            keep[k] = true
        }
        return keep
    }

    /** The cluster with the most pixels inside the region; the larger one on a tie, the earlier one on a tie of both. */
    private fun best(c: Clusters): Int {
        var best = 0
        for (k in 1 until c.n) {
            if (c.inside[k] > c.inside[best] || (c.inside[k] == c.inside[best] && c.size(k) > c.size(best))) best = k
        }
        return best
    }

    /** The kept clusters of [c] as one selection, seeded at the best one's first pixel. */
    private fun selectionOf(
        c: Clusters,
        keep: BooleanArray,
        map: ActivityMap,
        grow: Int,
        margin: Int,
        gatePercent: Int?,
        percolated: Boolean
    ): Selection {
        val w = map.width
        var total = 0
        for (k in 0 until c.n) if (keep[k]) total += c.size(k)
        val px = IntArray(total)
        var m = 0
        var truncated = false
        var minX = Int.MAX_VALUE
        var maxX = Int.MIN_VALUE
        var minY = Int.MAX_VALUE
        var maxY = Int.MIN_VALUE
        for (k in 0 until c.n) {
            if (!keep[k]) continue
            if (c.truncated[k]) truncated = true
            for (i in c.start[k] until c.start[k + 1]) {
                val p = c.pixels[i]
                px[m++] = p
                val x = p % w
                val y = p / w
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }
        }
        val fill = Fill(px, m, truncated, minX, maxX, minY, maxY)
        return selection(fill, map, c.pixels[c.start[best(c)]], grow, margin, gatePercent, percolated)
    }

    /** Density levels: a pixel's share of active pixels in its box, in 1/[LEVELS]ths. */
    private const val LEVELS = 64

    /**
     * Otsu's split of a histogram: the first level of the upper class, the one that maximizes the between-class
     * variance. Sums are exact longs; only the final ratio is a double, the same on every JVM.
     */
    internal fun otsuThreshold(hist: LongArray): Int {
        val n = hist.sum()
        if (n == 0L) return 0
        var total = 0L
        for (i in hist.indices) total += i * hist[i]
        var w0 = 0L
        var s0 = 0L
        var best = -1.0
        var bestK = 0
        for (k in 0 until hist.size - 1) {
            w0 += hist[k]
            s0 += k * hist[k]
            val w1 = n - w0
            if (w0 == 0L || w1 == 0L) continue
            val d = (s0 * w1 - (total - s0) * w0).toDouble()        // (mean0 − mean1) · w0 · w1
            val v = d * d / (w0.toDouble() * w1.toDouble())
            if (v > best) {
                best = v
                bestK = k
            }
        }
        return bestK + 1
    }

    /** One breadth-first fill from [seed]: its pixels in visiting order, their bounds and whether it hit the budget. */
    private class Fill(val pixels: IntArray, val count: Int, val truncated: Boolean, val minX: Int, val maxX: Int, val minY: Int, val maxY: Int)

    private fun flood(map: ActivityMap, seed: Int, nowUs: Int, windowUs: Int, link: Int, maxPixels: Int, gate: DensityGate?): Fill {
        val w = map.width
        val h = map.height
        val visited = BooleanArray(w * h)
        val queue = IntArray(maxPixels)
        var head = 0
        var tail = 0
        queue[tail++] = seed
        visited[seed] = true
        var minX = seed % w
        var maxX = minX
        var minY = seed / w
        var maxY = minY
        var truncated = false
        while (head < tail) {
            val idx = queue[head++]
            val cx = idx % w
            val cy = idx / w
            if (cx < minX) minX = cx
            if (cx > maxX) maxX = cx
            if (cy < minY) minY = cy
            if (cy > maxY) maxY = cy
            for (dy in -link..link) {
                val ny = cy + dy
                if (ny < 0 || ny >= h) continue
                for (dx in -link..link) {
                    val nx = cx + dx
                    if (nx < 0 || nx >= w) continue
                    val nIdx = ny * w + nx
                    if (visited[nIdx] || !map.isActive(nIdx, nowUs, windowUs)) continue
                    if (gate != null && !gate.admits(nx, ny)) continue
                    visited[nIdx] = true
                    if (tail == queue.size) {
                        truncated = true
                    } else {
                        queue[tail++] = nIdx
                    }
                }
                if (truncated) break
            }
            if (truncated) break
        }
        return Fill(queue, tail, truncated, minX, maxX, minY, maxY)
    }

    /** The fill as a selection: its box padded by [margin], and its pixels grown by [grow] as the shape. */
    private fun selection(fill: Fill, map: ActivityMap, seed: Int, grow: Int, margin: Int, gatePercent: Int?, percolated: Boolean = false): Selection {
        val w = map.width
        val h = map.height
        val x0 = (fill.minX - margin).coerceAtLeast(0)
        val y0 = (fill.minY - margin).coerceAtLeast(0)
        val x1 = (fill.maxX + 1 + margin).coerceAtMost(w)
        val y1 = (fill.maxY + 1 + margin).coerceAtMost(h)
        val mw = x1 - x0
        val mh = y1 - y0
        val bits = LongArray(PixelMask.wordsFor(mw, mh))
        for (k in 0 until fill.count) {
            val idx = fill.pixels[k]
            val cx = idx % w
            val cy = idx / w
            for (dy in -grow..grow) {
                val my = cy + dy - y0
                if (my < 0 || my >= mh) continue
                for (dx in -grow..grow) {
                    val mx = cx + dx - x0
                    if (mx < 0 || mx >= mw) continue
                    val bit = my * mw + mx
                    bits[bit ushr 6] = bits[bit ushr 6] or (1L shl (bit and 63))
                }
            }
        }
        return Selection(
            x0 = x0, y0 = y0, x1 = x1, y1 = y1,
            pixelCount = fill.count,
            seedX = seed % w,
            seedY = seed / w,
            truncated = fill.truncated,
            mask = PixelMask.of(mw, mh, bits),
            densityGatePercent = gatePercent,
            percolated = percolated,
            frameWidth = w,
            frameHeight = h
        )
    }

    /**
     * Splits the frame's active pixels into a sparse and a dense class by local density and admits the dense one. A
     * pixel's density is the share of active pixels in its (2r+1)² box clipped to the sensor (read from an integral
     * image), in 1/[LEVELS]ths; the split is [otsuThreshold] over the histogram of every active pixel's level, so it
     * follows the frame (a speckled desk at 30–60 % under a hand at 100 %: the split falls between them).
     */
    private class DensityGate(map: ActivityMap, nowUs: Int, windowUs: Int, private val r: Int) {
        private val w = map.width
        private val h = map.height
        private val stride = w + 1
        private val sums = IntArray((w + 1) * (h + 1))
        /** Dense means a level at or above this. */
        val threshold: Int

        init {
            for (y in 0 until h) {
                var run = 0
                val row = (y + 1) * stride
                val above = y * stride
                for (x in 0 until w) {
                    if (map.isActive(y * w + x, nowUs, windowUs)) run++
                    sums[row + x + 1] = sums[above + x + 1] + run
                }
            }
            val hist = LongArray(LEVELS + 1)
            for (y in 0 until h) for (x in 0 until w) if (map.isActive(y * w + x, nowUs, windowUs)) hist[level(x, y)]++
            threshold = otsuThreshold(hist)
        }

        /** The split, in percent, for the selection's description. */
        val percent: Int get() = (threshold * 100 + LEVELS / 2) / LEVELS

        private fun level(x: Int, y: Int): Int {
            val xa = maxOf(0, x - r)
            val xb = minOf(w, x + r + 1)
            val ya = maxOf(0, y - r)
            val yb = minOf(h, y + r + 1)
            val count = sums[yb * stride + xb] - sums[ya * stride + xb] - sums[yb * stride + xa] + sums[ya * stride + xa]
            return count * LEVELS / ((xb - xa) * (yb - ya))
        }

        fun admits(x: Int, y: Int): Boolean = level(x, y) >= threshold
    }

    /** Active pixels inside a half-open box, for describing a marquee selection. */
    fun countActive(map: ActivityMap, x0: Int, y0: Int, x1: Int, y1: Int, nowUs: Int, windowUs: Int): Int {
        var n = 0
        val w = map.width
        for (y in y0.coerceAtLeast(0) until y1.coerceAtMost(map.height)) {
            val row = y * w
            for (x in x0.coerceAtLeast(0) until x1.coerceAtMost(w)) {
                if (map.isActive(row + x, nowUs, windowUs)) n++
            }
        }
        return n
    }
}
