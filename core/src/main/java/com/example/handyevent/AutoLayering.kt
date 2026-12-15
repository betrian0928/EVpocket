package com.example.handyevent

import java.util.Locale
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Automatic layering: a recording re-layered by motion and time without a hand-drawn box.
 *
 * Two streaming passes over the same event order. They are separate passes because the first
 * needs the whole span before it can say what is a hot pixel or a flickering region, and the
 * second wants those removed before it looks for things that move.
 *
 * 1. **Statistics.** Per-pixel event counts give hot pixels: a pixel that fires [Config.hotNeighbourFactor]
 *    times more than the median of its eight neighbours, with at least [Config.hotMinEvents] events,
 *    is firing on its own, not because of the scene. Per cell, a phase histogram at the mains
 *    frequencies gives flicker: the Rayleigh resultant of the event phases is near zero for anything
 *    aperiodic and rises towards one for a lamp, so cells above [Config.flickerMinStrength] that stayed
 *    active over several periods form the flicker layer.
 * 2. **Motion.** Per 40 ms window, the events outside those cells go through [ActivityBlobDetector];
 *    blobs are linked across windows by box overlap with a short grace, and every link that lasted
 *    [Config.minTrackWindows] windows becomes one MOTION layer whose rule is a [LayerRule.Track]:
 *    the window boxes reduced to keyframes that interpolate within [Config.keyframeTolerancePx].
 *    Each window's blob also gets its **pixel shape** ([PixelMask]): the pixels of its cells that
 *    fired in the window, linked within [Config.maskLinkRadius] so that specks a few pixels off the
 *    object are dropped, grown by [Config.maskDilationPx]. The keyframe's time is the window's
 *    midpoint, the time the shape was measured around, so the tube's interpolation is centred on
 *    it; the first and last keyframes hold half a window each way ([LayerRule.Track.leadUs] /
 *    `holdUs`). Simplification then drops a window only when the interpolated shape still covers
 *    [Config.maskMinCoverage] of its pixels. A shape with more than [Config.maxMaskRuns] runs (the
 *    handheld "whole frame" blob) is kept as a plain box.
 *
 * The result also carries a NOISE layer whose rule is the MLPF verdict ([LayerRule.Noise]): a
 * per-event, stateful judgement that needs no pass here, because the [LayerAssigner] evaluates it
 * along whatever stream is played; [Config.denoiseMotionPass] applies it inside pass 2 as well.
 *
 * The output is ordinary layers and rules, so everything the editor can do with a hand-drawn layer
 * (hide, solo, A/B, probe) applies to a discovered object. Nothing here needs the phone: the same
 * class runs over a RAW on the PC (RealRecordingHarnessTest) and in the playback screen's
 * background thread.
 */
class AutoLayerAnalyzer(
    private val baseUs: Long,
    private val width: Int = SensorDefaults.CAM_W,
    private val height: Int = SensorDefaults.CAM_H,
    private val config: Config = Config()
) {
    data class Config(
        val flickerCell: Int = 16,
        val flickerFrequenciesHz: List<Double> = listOf(50.0, 60.0, 100.0, 120.0),
        val flickerMinEvents: Int = 400,
        /** Rayleigh resultant length above which a cell counts as periodic. */
        val flickerMinStrength: Float = 0.35f,
        /** The cell must have been active over at least this many periods of the frequency found. */
        val flickerMinPeriods: Int = 5,
        val hotMinEvents: Int = 200,
        val hotNeighbourFactor: Float = 8f,
        val maxHotPixels: Int = 4000,
        val windowUs: Long = 40_000L,
        val maxEventsPerWindow: Int = 32_768,
        val trackIou: Float = 0.3f,
        val trackGraceWindows: Int = 2,
        val minTrackWindows: Int = 5,
        val keyframeTolerancePx: Int = 8,
        val maxTracks: Int = 24,
        /** Give each window's blob its pixel shape; false keeps the tubes as boxes. */
        val objectMasks: Boolean = true,
        /** Pixels this close (Chebyshev) belong to the same piece of a shape. */
        val maskLinkRadius: Int = 2,
        /** A piece with fewer pixels is a speck, not part of the object. */
        val maskMinPixels: Int = 8,
        /** The shape is grown by this much so an interpolated position a pixel off still holds the object. */
        val maskDilationPx: Int = 1,
        /** A shape with more runs than this is kept as a plain box: too complex to be one object's outline. */
        val maxMaskRuns: Int = 4096,
        /** A window is dropped from the keyframes only when the interpolation still covers this share of its pixels. */
        val maskMinCoverage: Float = 0.9f,
        /** Windows a trace keeps before simplifying them into keyframes; bounds memory on long recordings. */
        val maxPendingWindows: Int = 32,
        /** Add a NOISE layer whose rule is the MLPF verdict; it is judged lazily, wherever the stream is played. */
        val noiseLayer: Boolean = true,
        /** Also judge it during the motion pass so blobs are found on the denoised stream (costs the verdict per event). */
        val denoiseMotionPass: Boolean = false,
        /** [LayerRule.Noise.MODEL] (the MLPF) or [LayerRule.Noise.BAF] (about ten times cheaper per event). */
        val noiseModel: String = LayerRule.Noise.MODEL,
        /** BAF parameters when [noiseModel] is [LayerRule.Noise.BAF]. */
        val bafRadius: Int = 1,
        val bafDtTicks: Int = 8,
        val bafMinSupport: Int = 1
    )

    class Report(
        val eventsAnalysed: Long,
        val spanUs: Long,
        val hotPixels: Int,
        val flickerCells: Int,
        val flickerCellSize: Int,
        val windows: Int,
        val tracksSeen: Int,
        val tracksKept: Int,
        val keyframes: Int,
        val statisticsMs: Long,
        val motionMs: Long,
        val noiseLayer: Boolean = false,
        /** Keyframes that carry a pixel shape rather than a plain box. */
        val maskedKeyframes: Int = 0,
        /** The noise rule's model when [noiseLayer]. */
        val noiseModel: String = LayerRule.Noise.MODEL,
        /** True when the motion pass ran on the denoised stream. */
        val denoisedMotionPass: Boolean = false
    ) {
        fun describe(): String = String.format(
            Locale.US,
            "自动分层：%,d 事件 · %.2f s · 热像素 %d · 闪烁 %d 区（%d px）· %d 窗 · 轨迹 %d/%d · 关键帧 %d（掩码 %d）%s · 统计 %d ms · 运动 %d ms",
            eventsAnalysed, spanUs / 1e6, hotPixels, flickerCells, flickerCellSize, windows, tracksKept, tracksSeen,
            keyframes, maskedKeyframes,
            if (noiseLayer) " · 噪声层（" + (if (noiseModel == LayerRule.Noise.BAF) "BAF" else "MLPF") + (if (denoisedMotionPass) "，运动遍已去噪" else "") + "）" else "",
            statisticsMs, motionMs
        )
    }

    /** Layers with provisional ids (1-based, in order) and rules pointing at them. */
    class Result(val layers: List<EventLayer>, val rules: List<LayerRule>, val report: Report)

    // ── pass 1 state ─────────────────────────────────────────────────────

    private val pixelCount = IntArray(width * height)
    private val cell = config.flickerCell
    private val cols = (width + cell - 1) / cell
    private val rows = (height + cell - 1) / cell
    private val freqs = config.flickerFrequenciesHz.toDoubleArray()
    private val phaseHist = IntArray(cols * rows * freqs.size * PHASE_BINS)
    private val cellCount = IntArray(cols * rows)
    private val cellFirstUs = LongArray(cols * rows) { Long.MAX_VALUE }
    private val cellLastUs = LongArray(cols * rows) { Long.MIN_VALUE }
    private var events = 0L
    private var firstUs = Long.MAX_VALUE
    private var lastUs = Long.MIN_VALUE
    private var statisticsNanos = 0L
    private var motionNanos = 0L

    private var hotRule: LayerRule.PixelSet? = null
    private var flickerRule: LayerRule.PixelSet? = null
    private var statisticsDone = false

    // ── pass 2 state ─────────────────────────────────────────────────────

    private var maskSet: LayerSet? = null
    private var assigner: LayerAssigner? = null
    private var ids = IntArray(0)
    private var windower: AbWindowAccumulator? = null
    private val blobs = ActivityBlobDetector(width, height)
    private val tracker = BlobTracker(
        config.trackIou, config.trackGraceWindows,
        config.keyframeTolerancePx, if (config.objectMasks) config.maskMinCoverage else 0f, config.maxPendingWindows
    )
    private var windows = 0

    // Shape scratch, sized for a blob as large as the sensor; allocated once per analysis.
    /** Which blob of the window owns each detector cell (-1: none); a shape takes its own and unowned cells. */
    private val cellOwner = IntArray(blobs.cols * blobs.rows)
    private val shapeBits = LongArray(PixelMask.wordsFor(width, height))
    private val keptBits = LongArray(PixelMask.wordsFor(width, height))
    /** Flood-fill work: the component's pixels grow from the bottom, the pending stack from the top. */
    private val fillWork = IntArray(width * height)

    /** Pass 1: any slice of the stream, in order. Arrays keep the decoder packing. */
    fun offerStatistics(xyp: IntArray, ts: IntArray, offset: Int, count: Int) {
        check(!statisticsDone) { "statistics pass already finished" }
        val t0 = System.nanoTime()
        val end = offset + count
        val nf = freqs.size
        for (i in offset until end) {
            val packed = xyp[i]
            val x = packed ushr 11
            val y = (packed ushr 1) and 0x3FF
            if (x >= width || y >= height) continue
            val t = ts[i].toLong()
            pixelCount[y * width + x]++
            val c = (y / cell) * cols + (x / cell)
            cellCount[c]++
            if (t < cellFirstUs[c]) cellFirstUs[c] = t
            if (t > cellLastUs[c]) cellLastUs[c] = t
            val histBase = c * nf * PHASE_BINS
            for (f in 0 until nf) {
                val phase = (t * freqs[f] / 1e6)
                val bin = ((phase - Math.floor(phase)) * PHASE_BINS).toInt().coerceIn(0, PHASE_BINS - 1)
                phaseHist[histBase + f * PHASE_BINS + bin]++
            }
            if (t < firstUs) firstUs = t
            if (t > lastUs) lastUs = t
        }
        events += count
        statisticsNanos += System.nanoTime() - t0
    }

    /** Ends pass 1 and fixes the hot-pixel and flicker rules the motion pass will exclude. */
    fun finishStatistics() {
        if (statisticsDone) return
        statisticsDone = true
        val t0 = System.nanoTime()
        val spanT0 = if (events == 0L) 0L else firstUs - baseUs
        val spanT1 = if (events == 0L) 1L else lastUs - baseUs + 1L

        // Hot pixels: far above the median of the 8 neighbours.
        val hot = ArrayList<Int>()
        val neighbours = IntArray(8)
        for (y in 0 until height) for (x in 0 until width) {
            val n = pixelCount[y * width + x]
            if (n < config.hotMinEvents) continue
            var k = 0
            for (dy in -1..1) for (dx in -1..1) {
                if (dx == 0 && dy == 0) continue
                val nx = x + dx
                val ny = y + dy
                neighbours[k++] = if (nx < 0 || ny < 0 || nx >= width || ny >= height) 0 else pixelCount[ny * width + nx]
            }
            neighbours.sort()
            val median = (neighbours[3] + neighbours[4]) / 2
            if (n > config.hotNeighbourFactor * max(median, 1)) hot += y * width + x
        }
        if (hot.size > config.maxHotPixels) {
            hot.sortByDescending { pixelCount[it] }
            while (hot.size > config.maxHotPixels) hot.removeAt(hot.size - 1)
            hot.sort()
        }
        hotRule = if (hot.isEmpty()) null else LayerRule.PixelSet(
            id = 2, layerId = HOT_LAYER, cellSize = 1, cols = width, rows = height,
            cells = hot.toIntArray(), t0Us = spanT0, t1Us = spanT1
        )

        // Flicker: periodic phase at one of the mains frequencies, sustained over several periods.
        val flicker = ArrayList<Int>()
        val nf = freqs.size
        val cosTable = DoubleArray(PHASE_BINS) { cos(2.0 * Math.PI * (it + 0.5) / PHASE_BINS) }
        val sinTable = DoubleArray(PHASE_BINS) { sin(2.0 * Math.PI * (it + 0.5) / PHASE_BINS) }
        for (c in 0 until cols * rows) {
            val n = cellCount[c]
            if (n < config.flickerMinEvents) continue
            val activeUs = cellLastUs[c] - cellFirstUs[c]
            var best = 0.0
            for (f in 0 until nf) {
                val periodUs = 1e6 / freqs[f]
                if (activeUs < config.flickerMinPeriods * periodUs) continue
                var sc = 0.0
                var ss = 0.0
                val base = (c * nf + f) * PHASE_BINS
                for (b in 0 until PHASE_BINS) {
                    val h = phaseHist[base + b].toDouble()
                    sc += h * cosTable[b]
                    ss += h * sinTable[b]
                }
                val r = sqrt(sc * sc + ss * ss) / n
                if (r > best) best = r
            }
            if (best >= config.flickerMinStrength) flicker += c
        }
        flickerRule = if (flicker.isEmpty()) null else LayerRule.PixelSet(
            id = 1, layerId = FLICKER_LAYER, cellSize = cell, cols = cols, rows = rows,
            cells = flicker.toIntArray(), t0Us = spanT0, t1Us = spanT1
        )

        // The motion pass sees the stream through a set that hides both; B of the windower is that stream.
        var mask = LayerSet(baseEventTsUs = baseUs)
            .withLayer(EventLayer(FLICKER_LAYER, "flicker", 0, visible = false, kind = LayerKind.FLICKER))
            .withLayer(EventLayer(HOT_LAYER, "hot", 0, visible = false, kind = LayerKind.HOT_PIXEL))
        flickerRule?.let { mask = mask.withRule(it) }
        hotRule?.let { mask = mask.withRule(it) }
        if (config.denoiseMotionPass) {
            mask = mask.withLayer(EventLayer(NOISE_LAYER, "noise", 0, visible = false, kind = LayerKind.NOISE))
                .withRule(noiseRule())
        }
        maskSet = mask
        assigner = LayerAssigner(mask, width, height)
        windower = AbWindowAccumulator(
            windowUs = config.windowUs,
            maxEventsPerWindow = config.maxEventsPerWindow,
            activityWidth = if (config.objectMasks) width else 0,
            activityHeight = if (config.objectMasks) height else 0,
            sink = ::onWindow
        ).also { it.reset(Long.MIN_VALUE) }
        statisticsNanos += System.nanoTime() - t0
    }

    /** Pass 2: the same stream again, in order, after [finishStatistics]. */
    fun offerMotion(xyp: IntArray, ts: IntArray, offset: Int, count: Int) {
        val w = windower ?: throw IllegalStateException("call finishStatistics() before the motion pass")
        val t0 = System.nanoTime()
        if (ids.size < offset + count) ids = IntArray(maxOf(offset + count, ids.size * 2))
        assigner!!.assign(xyp, ts, offset, count, ids)
        w.offer(xyp, ts, ids, offset, count, maskSet!!)
        motionNanos += System.nanoTime() - t0
    }

    private fun noiseRule() = LayerRule.Noise(
        id = NOISE_LAYER, layerId = NOISE_LAYER, model = config.noiseModel,
        radius = config.bafRadius, dtTicks = config.bafDtTicks, minSupport = config.bafMinSupport
    )

    private fun onWindow(window: MosAbWindow) {
        windows++
        val found = blobs.detectBlobs(window.bx, window.by, window.bCount)
        if (config.objectMasks) {
            java.util.Arrays.fill(cellOwner, -1)
            found.forEachIndexed { b, blob -> for (c in blob.cells) cellOwner[c] = b }
        }
        val seen = found.mapIndexed { b, blob ->
            WindowBlob(blob.detection.box, if (config.objectMasks) shapeOf(blob, b, window) else null)
        }
        // The keyframe sits at the middle of the window the shape was measured over.
        tracker.update(window.index, window.startUs - baseUs + config.windowUs / 2, seen)
    }

    /**
     * The blob's pixel shape: the pixels inside its box that fired in the window (every raw
     * event, [MosAbWindow.bActive], not the thinned sample the detector saw) and lie in its own
     * cells or in cells no other blob owns (a sparse edge of the object sits in a cell the
     * detector's threshold dropped), in pieces linked within [Config.maskLinkRadius] of at least
     * [Config.maskMinPixels] pixels, grown by [Config.maskDilationPx]. Null when nothing is left
     * or the outline is too complex to be one object ([Config.maxMaskRuns]).
     */
    private fun shapeOf(blob: ActivityBlobDetector.Blob, self: Int, window: MosAbWindow): PixelMask? {
        val box = blob.detection.box
        val bx0 = box.x1.toInt()
        val by0 = box.y1.toInt()
        val bx1 = box.x2.toInt()
        val by1 = box.y2.toInt()
        val w = bx1 - bx0
        val h = by1 - by0
        if (w <= 0 || h <= 0) return null
        val words = PixelMask.wordsFor(w, h)
        java.util.Arrays.fill(shapeBits, 0, words, 0L)
        java.util.Arrays.fill(keptBits, 0, words, 0L)
        val cellSize = blobs.cell
        val cellCols = blobs.cols
        var active = 0
        val fired = window.bActive
        if (fired != null) {
            // Walk the set bits of the box's rows in the window's activity bitmap.
            val stride = window.bActiveWidth
            for (y in by0 until by1) {
                val rowCells = (y / cellSize) * cellCols
                val from = y * stride + bx0
                val to = y * stride + bx1
                var wi = from ushr 6
                val lastWord = (to - 1) ushr 6
                while (wi <= lastWord) {
                    var word = fired[wi]
                    while (word != 0L) {
                        val i = (wi shl 6) + java.lang.Long.numberOfTrailingZeros(word)
                        word = word and (word - 1)
                        if (i < from || i >= to) continue
                        val x = i - y * stride
                        val owner = cellOwner[rowCells + x / cellSize]
                        if (owner != self && owner != -1) continue
                        val p = (y - by0) * w + (x - bx0)
                        shapeBits[p ushr 6] = shapeBits[p ushr 6] or (1L shl (p and 63))
                        active++
                    }
                    wi++
                }
            }
        } else {
            for (i in 0 until window.bCount) {
                val x = window.bx[i]
                val y = window.by[i]
                if (x < bx0 || x >= bx1 || y < by0 || y >= by1) continue
                val owner = cellOwner[(y / cellSize) * cellCols + (x / cellSize)]
                if (owner != self && owner != -1) continue
                val p = (y - by0) * w + (x - bx0)
                val wi = p ushr 6
                val bit = 1L shl (p and 63)
                if (shapeBits[wi] and bit == 0L) {
                    shapeBits[wi] = shapeBits[wi] or bit
                    active++
                }
            }
        }
        if (active < config.maskMinPixels) return null

        // Pieces: flood fills that clear the bits they visit, so shapeBits is the "unvisited" set.
        val r = config.maskLinkRadius
        val work = fillWork
        var kept = 0
        for (wi in 0 until words) {
            while (shapeBits[wi] != 0L) {
                val seed = (wi shl 6) + java.lang.Long.numberOfTrailingZeros(shapeBits[wi])
                shapeBits[wi] = shapeBits[wi] and (shapeBits[wi] - 1)
                var n = 0
                var top = work.size
                work[--top] = seed
                while (top < work.size) {
                    val p = work[top++]
                    work[n++] = p
                    val px = p % w
                    val py = p / w
                    for (dy in -r..r) {
                        val ny = py + dy
                        if (ny < 0 || ny >= h) continue
                        for (dx in -r..r) {
                            val nx = px + dx
                            if (nx < 0 || nx >= w) continue
                            val q = ny * w + nx
                            val qw = q ushr 6
                            val qb = 1L shl (q and 63)
                            if (shapeBits[qw] and qb != 0L) {
                                shapeBits[qw] = shapeBits[qw] and qb.inv()
                                work[--top] = q
                            }
                        }
                    }
                }
                if (n >= config.maskMinPixels) {
                    for (k in 0 until n) {
                        val p = work[k]
                        keptBits[p ushr 6] = keptBits[p ushr 6] or (1L shl (p and 63))
                    }
                    kept += n
                }
            }
        }
        if (kept == 0) return null

        // Dilation into shapeBits (all zero again after the fills).
        val d = config.maskDilationPx
        val result = if (d <= 0) keptBits else {
            for (wi in 0 until words) {
                var word = keptBits[wi]
                while (word != 0L) {
                    val p = (wi shl 6) + java.lang.Long.numberOfTrailingZeros(word)
                    word = word and (word - 1)
                    val px = p % w
                    val py = p / w
                    for (dy in -d..d) {
                        val ny = py + dy
                        if (ny < 0 || ny >= h) continue
                        for (dx in -d..d) {
                            val nx = px + dx
                            if (nx < 0 || nx >= w) continue
                            val q = ny * w + nx
                            shapeBits[q ushr 6] = shapeBits[q ushr 6] or (1L shl (q and 63))
                        }
                    }
                }
            }
            shapeBits
        }
        if (PixelMask.runCountOf(result, w * h) > config.maxMaskRuns) return null
        return PixelMask.of(w, h, result)
    }

    /** Ends pass 2 and assembles layers and rules with provisional ids. */
    fun finish(): Result {
        if (!statisticsDone) finishStatistics()
        val t0 = System.nanoTime()
        windower?.flush(complete = false)
        val tracks = tracker.finish(config.minTrackWindows)
            .sortedByDescending { it.windows }
            .take(config.maxTracks)
        motionNanos += System.nanoTime() - t0

        // Layers in chip order; rules in priority order (last match wins): flicker < objects <
        // noise < hot pixel. An isolated event inside an object's tube is still noise, and a hot
        // pixel is a sensor fact that beats both.
        val layers = ArrayList<EventLayer>()
        val rules = ArrayList<LayerRule>()
        flickerRule?.let { rule ->
            layers += EventLayer(FLICKER_LAYER, "闪烁", 0, visible = true, kind = LayerKind.FLICKER)
            rules += rule
        }
        hotRule?.let { layers += EventLayer(HOT_LAYER, "热像素", 0, visible = true, kind = LayerKind.HOT_PIXEL) }
        if (config.noiseLayer) layers += EventLayer(NOISE_LAYER, "噪声", 0, visible = true, kind = LayerKind.NOISE)
        var keyframes = 0
        var masked = 0
        val lead = config.windowUs / 2
        val hold = config.windowUs - lead
        tracks.forEachIndexed { k, track ->
            val layerId = FIRST_TRACK_LAYER + k
            val keys = tracker.keyframesOf(track)
            keyframes += keys.size
            masked += keys.count { it.mask != null }
            layers += EventLayer(layerId, "对象 ${k + 1}", 0, visible = true, kind = LayerKind.MOTION)
            rules += LayerRule.Track(id = FIRST_TRACK_LAYER + k, layerId = layerId, keys = keys, holdUs = hold, leadUs = lead)
        }
        if (config.noiseLayer) rules += noiseRule()
        hotRule?.let { rules += it }
        val report = Report(
            eventsAnalysed = events,
            spanUs = if (events == 0L) 0L else lastUs - firstUs,
            hotPixels = hotRule?.cells?.size ?: 0,
            flickerCells = flickerRule?.cells?.size ?: 0,
            flickerCellSize = cell,
            windows = windows,
            tracksSeen = tracker.seen,
            tracksKept = tracks.size,
            keyframes = keyframes,
            statisticsMs = statisticsNanos / 1_000_000L,
            motionMs = motionNanos / 1_000_000L,
            noiseLayer = config.noiseLayer,
            noiseModel = config.noiseModel,
            denoisedMotionPass = config.denoiseMotionPass,
            maskedKeyframes = masked
        )
        return Result(layers, rules, report)
    }

    // ── tracking ─────────────────────────────────────────────────────────

    /** One window's blob: its box and, when the analysis made one, its pixel shape over that box. */
    class WindowBlob(val box: AlgorithmBox, val mask: PixelMask? = null)

    class TrackedBox(val tUs: Long, val box: AlgorithmBox, val mask: PixelMask? = null)

    class Trace(val id: Int) {
        /** Windows not yet simplified; never empty while the trace is alive. */
        val boxes = ArrayList<TrackedBox>()
        /** Keyframes of the chunks already simplified, up to but excluding the first pending box. */
        val keys = ArrayList<LayerRule.Key>()
        var windows = 0
        var lastWindow = -1
        var missed = 0
        val last: AlgorithmBox get() = boxes.last().box
    }

    /**
     * Greedy overlap linking of window blobs with a short grace for missed windows. Overlap is
     * measured between the boxes grown by half their size, so an object that moves most of its
     * own width in one window still links to itself. A trace holding more than [maxPending]
     * windows simplifies them into keyframes on the spot and keeps only its last window as the
     * next chunk's anchor, so memory does not grow with the recording's length.
     */
    class BlobTracker(
        private val minIou: Float,
        private val grace: Int,
        private val tolerancePx: Int = 8,
        private val minCoverage: Float = 0f,
        private val maxPending: Int = 32
    ) {
        private val active = ArrayList<Trace>()
        private val finished = ArrayList<Trace>()
        private var nextId = 1
        val seen: Int get() = nextId - 1

        private fun grown(b: AlgorithmBox): AlgorithmBox {
            val dx = (b.x2 - b.x1) * 0.25f
            val dy = (b.y2 - b.y1) * 0.25f
            return AlgorithmBox(b.x1 - dx, b.y1 - dy, b.x2 + dx, b.y2 + dy)
        }

        private fun extend(trace: Trace, windowIndex: Int, tUs: Long, blob: WindowBlob) {
            trace.boxes += TrackedBox(tUs, blob.box, blob.mask)
            trace.windows++
            trace.lastWindow = windowIndex
            trace.missed = 0
            if (trace.boxes.size > maxPending) {
                val keys = simplify(trace.boxes, tolerancePx, minCoverage)
                trace.keys += keys.subList(0, keys.size - 1)
                val anchor = trace.boxes.last()
                trace.boxes.clear()
                trace.boxes += anchor
            }
        }

        fun update(windowIndex: Int, tUs: Long, blobs: List<WindowBlob>) {
            class Candidate(val trace: Trace, val blob: Int, val iou: Float)
            val candidates = ArrayList<Candidate>()
            for (trace in active) for ((j, blob) in blobs.withIndex()) {
                val v = DetectionDiffer.iou(grown(trace.last), grown(blob.box))
                if (v >= minIou) candidates += Candidate(trace, j, v)
            }
            candidates.sortByDescending { it.iou }
            val usedBlob = BooleanArray(blobs.size)
            val matched = HashSet<Trace>()
            for (c in candidates) {
                if (c.trace in matched || usedBlob[c.blob]) continue
                matched += c.trace
                usedBlob[c.blob] = true
                extend(c.trace, windowIndex, tUs, blobs[c.blob])
            }
            val iterator = active.iterator()
            while (iterator.hasNext()) {
                val trace = iterator.next()
                if (trace in matched) continue
                trace.missed++
                if (trace.missed > grace) {
                    iterator.remove()
                    finished += trace
                }
            }
            for ((j, blob) in blobs.withIndex()) {
                if (usedBlob[j]) continue
                val trace = Trace(nextId++)
                extend(trace, windowIndex, tUs, blob)
                active += trace
            }
        }

        fun finish(minWindows: Int): List<Trace> {
            val all = finished + active
            return all.filter { it.windows >= minWindows }
        }

        /** Every keyframe of [trace]: the chunks simplified so far, then what is still pending. */
        fun keyframesOf(trace: Trace): List<LayerRule.Key> =
            trace.keys + simplify(trace.boxes, tolerancePx, minCoverage)
    }

    companion object {
        const val PHASE_BINS = 32
        /** Provisional layer ids inside a [Result]; [LayerSet.withAutoLayers] assigns real ones. */
        const val FLICKER_LAYER = 1
        const val HOT_LAYER = 2
        const val NOISE_LAYER = 3
        const val FIRST_TRACK_LAYER = 4
        /** Pixels of a window's shape sampled when checking an interpolation's coverage. */
        const val COVERAGE_SAMPLES = 4096

        /**
         * Keeps the first and last box and every box whose linear interpolation between the kept
         * neighbours would be off by more than [tolerancePx] on any edge or, when every box has a
         * shape and [minCoverage] > 0, whose shape the interpolated tube (evaluated exactly as
         * [LayerRule.Track] does) covers less than [minCoverage] of. Shapes are carried into the
         * keyframes only when every box of the list has one; otherwise the keys are plain boxes.
         */
        fun simplify(boxes: List<TrackedBox>, tolerancePx: Int, minCoverage: Float = 0f): List<LayerRule.Key> {
            val masked = boxes.isNotEmpty() && boxes.all { it.mask != null }
            fun key(b: TrackedBox) = LayerRule.Key(
                b.tUs, b.box.x1.toInt(), b.box.y1.toInt(), b.box.x2.toInt(), b.box.y2.toInt(),
                mask = if (masked) b.mask else null
            )
            if (boxes.size <= 2) return boxes.map(::key)
            val coverage = if (masked) minCoverage else 0f
            val keys = ArrayList<LayerRule.Key>()
            var anchor = 0
            keys += key(boxes[0])
            while (anchor < boxes.size - 1) {
                var j = anchor + 1
                var lastGood = j
                while (j < boxes.size) {
                    if (withinTolerance(boxes, anchor, j, tolerancePx) && covered(boxes, anchor, j, coverage, ::key)) lastGood = j else break
                    j++
                }
                keys += key(boxes[lastGood])
                anchor = lastGood
            }
            return keys
        }

        private fun withinTolerance(boxes: List<TrackedBox>, a: Int, b: Int, tol: Int): Boolean {
            val ka = boxes[a]
            val kb = boxes[b]
            val den = (kb.tUs - ka.tUs).toDouble()
            for (i in a + 1 until b) {
                val f = (boxes[i].tUs - ka.tUs) / den
                val x1 = ka.box.x1 + (kb.box.x1 - ka.box.x1) * f
                val y1 = ka.box.y1 + (kb.box.y1 - ka.box.y1) * f
                val x2 = ka.box.x2 + (kb.box.x2 - ka.box.x2) * f
                val y2 = ka.box.y2 + (kb.box.y2 - ka.box.y2) * f
                val bx = boxes[i].box
                if (Math.abs(x1 - bx.x1) > tol || Math.abs(y1 - bx.y1) > tol ||
                    Math.abs(x2 - bx.x2) > tol || Math.abs(y2 - bx.y2) > tol
                ) return false
            }
            return true
        }

        /** Every intermediate shape is covered to [minCoverage] by the two-keyframe tube from [a] to [b]. */
        private fun covered(
            boxes: List<TrackedBox>,
            a: Int,
            b: Int,
            minCoverage: Float,
            key: (TrackedBox) -> LayerRule.Key
        ): Boolean {
            if (minCoverage <= 0f || b - a < 2) return true
            val tube = LayerRule.Track(id = 0, layerId = 1, keys = listOf(key(boxes[a]), key(boxes[b])), holdUs = 1L)
            for (i in a + 1 until b) {
                val box = boxes[i]
                val mask = box.mask ?: continue
                val x0 = box.box.x1.toInt()
                val y0 = box.box.y1.toInt()
                val stride = maxOf(1, mask.count / COVERAGE_SAMPLES)
                var k = 0
                var sampled = 0
                var hit = 0
                mask.forEachPixel { mx, my ->
                    if (k++ % stride == 0) {
                        sampled++
                        if (tube.matches(x0 + mx, y0 + my, 0, box.tUs)) hit++
                    }
                }
                if (sampled > 0 && hit < minCoverage * sampled) return false
            }
            return true
        }
    }
}
