package com.example.handyevent

/**
 * Pure-Kotlin half of the paired detector A/B: cuts the presented stream into detector
 * windows and prepares, for each window, the original events (A) and the layered subset (B).
 *
 * Everything that could make A and B differ for reasons other than the edit is pinned down
 * here. Both share the same window boundaries (anchored at the playback job's start, so a
 * paused frame's 40 ms pre-roll is exactly one window), the same thinning stride (computed
 * from A and applied once, so B ⊂ A′ rather than each side thinning on its own), and the
 * same per-event layer ids from the assignment pass ([LayerAssigner]), with one [LayerSet]
 * snapshot deciding visibility for the whole window.
 */
class MosAbWindow(
    val index: Int,
    val startUs: Long,
    /** Planned exclusive end (`startUs + windowUs`); the last event may be earlier. */
    val endUs: Long,
    val firstEventUs: Long,
    val lastEventUs: Long,
    /** False for a window emitted at the end of a job, which may not have been filled. */
    val complete: Boolean,
    /** Events offered to this window before thinning (including any beyond the storage cap). */
    val rawCount: Int,
    val stride: Int,
    val aCount: Int,
    val bCount: Int,
    val ax: IntArray,
    val ay: IntArray,
    val at: LongArray,
    val ap: IntArray,
    val bx: IntArray,
    val by: IntArray,
    val bt: LongArray,
    val bp: IntArray,
    /** The snapshot B was derived from; null when no layer set had been offered yet. */
    val layers: LayerSet? = null,
    /** Layer id of each A event from the assignment pass; B is exactly the visible ones. */
    val aLayer: IntArray = IntArray(aCount),
    /**
     * One bit per sensor pixel (row-major, `y * width + x`) that fired in B before thinning,
     * when the accumulator was asked for it ([AbWindowAccumulator.activityWidth]); a thinned
     * sample cannot say which pixels fired. The buffer is reused: read it inside the sink.
     */
    val bActive: LongArray? = null,
    val bActiveWidth: Int = 0
) {
    val removedCount: Int get() = aCount - bCount

    /** True when pixel ([x], [y]) fired in B this window; false without [bActive]. */
    fun bFired(x: Int, y: Int): Boolean {
        val bits = bActive ?: return false
        val i = y * bActiveWidth + x
        return (bits[i ushr 6] ushr (i and 63)) and 1L != 0L
    }
}

class AbWindowAccumulator(
    private val windowUs: Long = DEFAULT_WINDOW_US,
    private val maxEventsPerWindow: Int = DEFAULT_MAX_EVENTS_PER_WINDOW,
    private val maxRawPerWindow: Int = DEFAULT_MAX_RAW_PER_WINDOW,
    /** Sensor size for [MosAbWindow.bActive]; 0 (the default) leaves it out. */
    private val activityWidth: Int = 0,
    private val activityHeight: Int = 0,
    private val sink: (MosAbWindow) -> Unit
) {
    private val activity: LongArray? =
        if (activityWidth > 0 && activityHeight > 0) LongArray(PixelMask.wordsFor(activityWidth, activityHeight)) else null
    companion object {
        /** Matches MosLiveEngine's WINDOW_SPAN_US and MAX_EVENTS_PER_WINDOW. */
        const val DEFAULT_WINDOW_US = 40_000L
        const val DEFAULT_MAX_EVENTS_PER_WINDOW = 32_768
        /** 40 ms at 50 MEv/s; beyond this the window keeps counting but stops storing. */
        const val DEFAULT_MAX_RAW_PER_WINDOW = 2_000_000
    }

    private var anchorUs = Long.MIN_VALUE
    private var currentIndex = -1
    private var rawXyp = IntArray(65_536)
    private var rawTs = IntArray(65_536)
    private var rawLayer = IntArray(65_536)
    private var idScratch = IntArray(0)
    private var storedCount = 0
    private var seenCount = 0
    private var layers: LayerSet? = null

    var windowsEmitted: Long = 0L
        private set
    var eventsBeyondStorageCap: Long = 0L
        private set

    val hasAnchor: Boolean get() = anchorUs != Long.MIN_VALUE

    /** Starts a new segment; pass `Long.MIN_VALUE` to anchor at the first offered event. */
    fun reset(anchorUs: Long) {
        this.anchorUs = anchorUs
        currentIndex = -1
        storedCount = 0
        seenCount = 0
    }

    /**
     * Playback thread. Takes a copy of the ORIGINAL slice (call it before the layer filter
     * compacts the arrays) together with [layerIds], the assignment pass's layer id per event at
     * the same indices. [layers] is the snapshot the layered side B will be derived from.
     */
    fun offer(xyp: IntArray, ts: IntArray, layerIds: IntArray, offset: Int, count: Int, layers: LayerSet) {
        if (count <= 0) return
        this.layers = layers
        if (anchorUs == Long.MIN_VALUE) anchorUs = ts[offset].toLong()
        val end = offset + count
        var i = offset
        while (i < end) {
            val idx = indexOf(ts[i].toLong())
            if (idx != currentIndex) {
                if (currentIndex >= 0 && idx > currentIndex) flush(complete = true)
                if (currentIndex < 0 || idx > currentIndex) {
                    currentIndex = idx
                    storedCount = 0
                    seenCount = 0
                }
                // idx < currentIndex: a slightly out-of-order event stays in the current window.
            }
            // Fast path: the rest of the slice that falls into this window, in one copy.
            var runEnd = i + 1
            if (currentIndex >= 0) {
                val windowEndUs = anchorUs + (currentIndex + 1) * windowUs
                while (runEnd < end && ts[runEnd].toLong() < windowEndUs) runEnd++
            }
            append(xyp, ts, layerIds, i, runEnd - i)
            i = runEnd
        }
    }

    /**
     * Stateless convenience: assigns with [LayerSet.layerOf] on the spot. A set with a stateful
     * rule needs the ids a [LayerAssigner] produced along the stream, so it is refused here.
     */
    fun offer(xyp: IntArray, ts: IntArray, offset: Int, count: Int, layers: LayerSet) {
        if (count <= 0) return
        require(!layers.isStateful) { "stateful rules need layer ids from a LayerAssigner" }
        val end = offset + count
        if (idScratch.size < end) idScratch = IntArray(maxOf(end, idScratch.size * 2))
        val base = layers.baseEventTsUs
        for (i in offset until end) {
            val packed = xyp[i]
            idScratch[i] = layers.layerOf(packed ushr 11, (packed ushr 1) and 0x3FF, packed and 1, ts[i].toLong() - base)
        }
        offer(xyp, ts, idScratch, offset, count, layers)
    }

    /** Emits the current window, if any; [complete] is false at the end of a job. */
    fun flush(complete: Boolean) {
        if (currentIndex < 0 || storedCount == 0) {
            storedCount = 0
            seenCount = 0
            return
        }
        val layerSet = layers
        val stride = (storedCount + maxEventsPerWindow - 1) / maxEventsPerWindow
        val aCount = (storedCount + stride - 1) / stride
        val ax = IntArray(aCount)
        val ay = IntArray(aCount)
        val at = LongArray(aCount)
        val ap = IntArray(aCount)
        val aLayer = IntArray(aCount)
        val keep = BooleanArray(aCount)
        var bCount = 0
        var k = 0
        var src = 0
        while (k < aCount) {
            val packed = rawXyp[src]
            val x = packed ushr 11
            val y = (packed ushr 1) and 0x3FF
            val p = packed and 1
            val t = rawTs[src].toLong()
            ax[k] = x
            ay[k] = y
            at[k] = t
            ap[k] = if (p == 1) 1 else -1
            val layer = rawLayer[src]
            aLayer[k] = layer
            val visible = layerSet == null || layerSet.isLayerVisible(layer)
            if (visible) {
                keep[k] = true
                bCount++
            }
            k++
            src += stride
        }
        val bx = IntArray(bCount)
        val by = IntArray(bCount)
        val bt = LongArray(bCount)
        val bp = IntArray(bCount)
        var w = 0
        for (j in 0 until aCount) {
            if (!keep[j]) continue
            bx[w] = ax[j]
            by[w] = ay[j]
            bt[w] = at[j]
            bp[w] = ap[j]
            w++
        }
        // Every pixel that fired in B, from the raw events rather than the thinned sample.
        val fired = activity
        if (fired != null) {
            java.util.Arrays.fill(fired, 0L)
            for (j in 0 until storedCount) {
                if (layerSet != null && !layerSet.isLayerVisible(rawLayer[j])) continue
                val packed = rawXyp[j]
                val x = packed ushr 11
                val y = (packed ushr 1) and 0x3FF
                if (x >= activityWidth || y >= activityHeight) continue
                val i = y * activityWidth + x
                fired[i ushr 6] = fired[i ushr 6] or (1L shl (i and 63))
            }
        }
        val startUs = anchorUs + currentIndex * windowUs
        val window = MosAbWindow(
            index = currentIndex,
            startUs = startUs,
            endUs = startUs + windowUs,
            firstEventUs = rawTs[0].toLong(),
            lastEventUs = rawTs[storedCount - 1].toLong(),
            complete = complete,
            rawCount = seenCount,
            stride = stride,
            aCount = aCount,
            bCount = bCount,
            ax = ax, ay = ay, at = at, ap = ap,
            bx = bx, by = by, bt = bt, bp = bp,
            layers = layerSet,
            aLayer = aLayer,
            bActive = fired,
            bActiveWidth = if (fired != null) activityWidth else 0
        )
        storedCount = 0
        seenCount = 0
        windowsEmitted++
        sink(window)
    }

    private fun indexOf(tUs: Long): Int =
        if (tUs <= anchorUs) 0 else ((tUs - anchorUs) / windowUs).toInt()

    private fun append(xyp: IntArray, ts: IntArray, layerIds: IntArray, offset: Int, count: Int) {
        if (count <= 0) return
        seenCount += count
        val room = maxRawPerWindow - storedCount
        val n = minOf(count, room)
        if (n <= 0) {
            eventsBeyondStorageCap += count
            return
        }
        if (storedCount + n > rawXyp.size) {
            val grown = maxOf(rawXyp.size * 2, storedCount + n).coerceAtMost(maxRawPerWindow)
            rawXyp = rawXyp.copyOf(grown)
            rawTs = rawTs.copyOf(grown)
            rawLayer = rawLayer.copyOf(grown)
        }
        System.arraycopy(xyp, offset, rawXyp, storedCount, n)
        System.arraycopy(ts, offset, rawTs, storedCount, n)
        System.arraycopy(layerIds, offset, rawLayer, storedCount, n)
        storedCount += n
        if (n < count) eventsBeyondStorageCap += (count - n)
    }
}

/** Greedy IoU matching between the detections of A and B for one window. */
data class DetectionMatch(
    val a: AlgorithmDetection,
    val b: AlgorithmDetection,
    val iou: Float
) {
    val scoreDelta: Float get() = b.score - a.score
}

data class DetectionDiff(
    val matched: List<DetectionMatch>,
    /** Present in A (original) but not in B (layered): the edit removed them. */
    val onlyA: List<AlgorithmDetection>,
    /** Present in B but not in A: the edit created them. */
    val onlyB: List<AlgorithmDetection>
) {
    val aCount: Int get() = matched.size + onlyA.size
    val bCount: Int get() = matched.size + onlyB.size
    val meanIou: Float get() = if (matched.isEmpty()) 0f else matched.map { it.iou }.sum() / matched.size
    val meanScoreDelta: Float get() = if (matched.isEmpty()) 0f else matched.map { it.scoreDelta }.sum() / matched.size
    val unchanged: Boolean get() = onlyA.isEmpty() && onlyB.isEmpty()

    fun summary(): String = buildString {
        append("A ").append(aCount).append(" 框 / B ").append(bCount).append(" 框")
        append(" · 匹配 ").append(matched.size)
        if (onlyA.isNotEmpty()) append(" · 消失 ").append(onlyA.size)
        if (onlyB.isNotEmpty()) append(" · 新增 ").append(onlyB.size)
        if (matched.isNotEmpty()) {
            append(String.format(java.util.Locale.US, " · IoU %.2f · Δ分 %+.2f", meanIou, meanScoreDelta))
        }
    }
}

object DetectionDiffer {

    fun iou(a: AlgorithmBox, b: AlgorithmBox): Float {
        val ix = (minOf(a.x2, b.x2) - maxOf(a.x1, b.x1)).coerceAtLeast(0f)
        val iy = (minOf(a.y2, b.y2) - maxOf(a.y1, b.y1)).coerceAtLeast(0f)
        val inter = ix * iy
        val areaA = (a.x2 - a.x1).coerceAtLeast(0f) * (a.y2 - a.y1).coerceAtLeast(0f)
        val areaB = (b.x2 - b.x1).coerceAtLeast(0f) * (b.y2 - b.y1).coerceAtLeast(0f)
        val union = areaA + areaB - inter
        return if (union <= 0f) 0f else inter / union
    }

    /** Best pairs first; each detection is used at most once; pairs below [iouThreshold] stay unmatched. */
    fun diff(
        a: List<AlgorithmDetection>,
        b: List<AlgorithmDetection>,
        iouThreshold: Float = 0.5f
    ): DetectionDiff {
        data class Candidate(val i: Int, val j: Int, val iou: Float)
        val candidates = ArrayList<Candidate>()
        for (i in a.indices) for (j in b.indices) {
            val v = iou(a[i].box, b[j].box)
            if (v >= iouThreshold) candidates.add(Candidate(i, j, v))
        }
        candidates.sortByDescending { it.iou }
        val usedA = BooleanArray(a.size)
        val usedB = BooleanArray(b.size)
        val matched = ArrayList<DetectionMatch>()
        for (c in candidates) {
            if (usedA[c.i] || usedB[c.j]) continue
            usedA[c.i] = true
            usedB[c.j] = true
            matched.add(DetectionMatch(a[c.i], b[c.j], c.iou))
        }
        return DetectionDiff(
            matched = matched,
            onlyA = a.filterIndexed { i, _ -> !usedA[i] },
            onlyB = b.filterIndexed { j, _ -> !usedB[j] }
        )
    }
}
