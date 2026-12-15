package com.example.handyevent

import java.io.File
import java.util.Locale

/**
 * The PC side of the paired A/B probe (research doc §11): the assignment pass over a segment of a
 * RAW, the paired window accumulator, the stand-in detector on both sides of every window and the
 * dependence summary. `RealRecordingHarnessTest` and [EvLayersCli] share this code, so a command
 * line run reproduces the harness numbers exactly. Pure JVM: no Android types.
 */
object AssignedStream {
    /**
     * The assignment pass (one layer id per event, window-delayed for motion rules) over
     * `[start, end)`: every slice reaches [sink] in stream order after the assigner was warmed up
     * with the events of `[start - warmUpUs, start)`. Decoding runs span-parallel ahead of it.
     */
    fun run(raw: File, index: Evt3TimeIndex, geometry: SensorGeometry, set: LayerSet, start: Long, end: Long, sink: LayerAssigner.Sink) {
        val assigner = LayerAssigner(set, geometry.width, geometry.height)
        val warmFrom = start - assigner.warmUpUs
        Evt3ParallelDecoder(raw, index).decode(warmFrom) { xyp, ts, count ->
            var from = 0
            while (from < count && ts[from].toLong() < warmFrom) from++
            var warmEnd = from
            while (warmEnd < count && ts[warmEnd].toLong() < start) warmEnd++
            if (warmEnd > from) assigner.warmUp(xyp, ts, from, warmEnd - from)
            var to = count
            while (to > warmEnd && ts[to - 1].toLong() >= end) to--
            if (to > warmEnd) assigner.offer(xyp, ts, warmEnd, to - warmEnd, sink)
            to == count
        }
        assigner.flush(sink)
    }
}

/** What one paired A/B pass found: the stand-in detector's boxes on A against B, summed over the windows. */
class DependenceSummary(
    val windows: Int,
    val changedWindows: Int,
    val aEvents: Long,
    val bEvents: Long,
    val aBoxes: Int,
    val bBoxes: Int,
    val matched: Int,
    val lost: Int,
    val added: Int,
    private val iouSum: Double,
    val wallMs: Long
) {
    val keptShare: Double get() = bEvents.toDouble() / aEvents.coerceAtLeast(1L)
    /** Boxes the edit removed or created, per box of A: the probe's dependence measure (research doc §11.2). */
    val d: Double get() = (lost + added).toDouble() / aBoxes.coerceAtLeast(1)
    val meanIou: Double get() = if (matched > 0) iouSum / matched else 0.0

    /** The one-line report the harness and the CLI print, after [prefix]. */
    fun line(prefix: String): String =
        "%s: %d windows, B keeps %5.1f%% of A, A %d boxes, B %d, lost %d, added %d, matched %d (mean IoU %.3f), changed windows %d, D = %.3f, %d ms".format(
            Locale.US, prefix, windows, keptShare * 100.0, aBoxes, bBoxes, lost, added, matched, meanIou, changedWindows, d, wallMs
        )
}

/** One window as the probe saw it: both sides' events and the stand-in's boxes on each, with their diff. */
class ProbeWindow(val window: MosAbWindow, val a: List<AlgorithmDetection>, val b: List<AlgorithmDetection>, val diff: DetectionDiff)

/**
 * Runs layer sets over one segment of [raw]: the assignment pass, the paired A/B accumulator
 * (A thinned to the phone's per-window cap, B the visible subset of the same sample) and the
 * stand-in [detector] on both sides of every window.
 */
class PairedAbProbe(
    private val raw: File,
    private val index: Evt3TimeIndex,
    private val geometry: SensorGeometry,
    private val windowUs: Long,
    private val detector: ActivityBlobDetector = ActivityBlobDetector(geometry.width, geometry.height)
) {
    /**
     * [set] over `[start, end)` on the window grid anchored at [start]; [onWindow] sees every
     * window with both sides' boxes before the next one is built. Returns the summed dependence.
     */
    fun measure(set: LayerSet, start: Long, end: Long, onWindow: ((ProbeWindow) -> Unit)? = null): DependenceSummary {
        var aBoxes = 0
        var bBoxes = 0
        var lost = 0
        var added = 0
        var matched = 0
        var iouSum = 0.0
        var aEvents = 0L
        var bEvents = 0L
        var windows = 0
        var changed = 0
        val acc = AbWindowAccumulator(windowUs = windowUs, sink = { w ->
            val a = detector.detect(w.ax, w.ay, w.aCount)
            val b = detector.detect(w.bx, w.by, w.bCount)
            val d = DetectionDiffer.diff(a, b)
            aBoxes += a.size
            bBoxes += b.size
            lost += d.onlyA.size
            added += d.onlyB.size
            matched += d.matched.size
            iouSum += d.meanIou.toDouble() * d.matched.size
            aEvents += w.aCount
            bEvents += w.bCount
            windows++
            if (!d.unchanged) changed++
            onWindow?.invoke(ProbeWindow(w, a, b, d))
        })
        val t0 = System.nanoTime()
        acc.reset(start)
        AssignedStream.run(raw, index, geometry, set, start, end) { xyp, ts, ids, off, n -> acc.offer(xyp, ts, ids, off, n, set) }
        acc.flush(complete = false)
        return DependenceSummary(windows, changed, aEvents, bEvents, aBoxes, bBoxes, matched, lost, added, iouSum, (System.nanoTime() - t0) / 1_000_000)
    }
}

/**
 * Preprocessing strength as a swept rule parameter (research doc §11.5c). Today's pipelines denoise
 * and background-filter at one fixed, hidden strength; here every strength is a complete
 * `layers.json` over the untouched RAW, run through the same pass as everything else.
 */
object StrengthSweep {
    /** Families in the order they run. */
    val FAMILIES = listOf("baf_support", "baf_dt", "mlpf", "mf_scale", "mf_fixed")

    /** Windows of the motion-field grid a probe runs over by default (2 s at 40 ms). */
    const val DEFAULT_WINDOWS = 50L

    /** One strength: the [family], its human label (the CSV's `strength` column), the parameter and the complete set. */
    class Point(val family: String, val label: String, val param: Int, val set: LayerSet) {
        /** File-name-safe id: `baf_support_3`, `mlpf_m32`, `none_0`. */
        val id: String get() = "${family}_${param.toString().replace('-', 'm')}"
    }

    /** Where a probe runs. */
    class Segment(val start: Long, val end: Long, val windowUs: Long) {
        val windows: Int get() = ((end - start) / windowUs).toInt()
    }

    /** `all` (or empty) is every family; else a comma list, each a known family. */
    fun families(spec: String): List<String> {
        val trimmed = spec.trim()
        val families = if (trimmed.isEmpty() || trimmed == "all") FAMILIES else trimmed.split(',').map { it.trim() }.filter { it.isNotEmpty() }
        for (f in families) require(f in FAMILIES) { "unknown sweep family: $f (known: ${FAMILIES.joinToString(",")})" }
        return families
    }

    /** The sidecar's background motion-field rule: the BACKGROUND layer's, else its first motion rule. */
    fun backgroundRule(sidecar: LayerSet?): LayerRule.MotionField? {
        val motion = sidecar?.rules?.filterIsInstance<LayerRule.MotionField>().orEmpty()
        return motion.firstOrNull { sidecar!!.layer(it.layerId)?.kind == LayerKind.BACKGROUND } ?: motion.firstOrNull()
    }

    /**
     * The segment: [startUs] or, with a sidecar, the first window of its motion-field grid, else a
     * third into the recording; [windows] windows of [windowUs] (default the grid's window, else 40 ms),
     * never past the grid's end or the recording's last event.
     */
    fun segment(index: Evt3TimeIndex, sidecar: LayerSet?, windows: Long = DEFAULT_WINDOWS, startUs: Long? = null, windowUs: Long? = null): Segment {
        val base = index.firstEventUs
        val motion = sidecar?.rules?.filterIsInstance<LayerRule.MotionField>().orEmpty()
        val w = windowUs ?: motion.firstOrNull()?.windowUs ?: AbWindowAccumulator.DEFAULT_WINDOW_US
        require(w > 0) { "the window must be positive" }
        val start = startUs ?: if (motion.isNotEmpty()) base + motion.minOf { it.t0Us } else base + index.durationUs / 3
        val gridEnd = if (motion.isNotEmpty() && startUs == null) base + motion.maxOf { it.t1Us } else Long.MAX_VALUE
        val end = minOf(gridEnd, start + windows * w, index.lastEventUs + 1)
        require(end > start) { "empty segment: start $start, end $end" }
        return Segment(start, end, w)
    }

    /**
     * The probe's points: the identity (A/A, an empty set) first, then every strength of every
     * family as a complete [LayerSet] over [base]. `baf_support`: BAF (radius 1, dt 8 ticks)
     * min_support 1..8; `baf_dt`: BAF (radius 1, support 1) dt 64..1 ticks; `mlpf`: threshold
     * −128..128; `mf_scale`: the sidecar's [background] motion-field rule with its per-window
     * thresholds scaled 50–300 %; `mf_fixed`: the same rule with one threshold for every window.
     * [sidecar] must already be rebased to [base] with every layer shown.
     */
    fun points(families: List<String>, base: Long, sidecar: LayerSet?, background: LayerRule.MotionField? = backgroundRule(sidecar)): List<Point> {
        fun noiseOnly(rule: LayerRule.Noise): LayerSet = LayerSet(baseEventTsUs = base)
            .withLayer(EventLayer(1, "噪声", 0, visible = false, kind = LayerKind.NOISE))
            .withRule(rule)
        /** [sidecar] with [rule] in the background rule's place (order kept: it stays the lowest rule) and its layer hidden. */
        fun withBackground(rule: LayerRule.MotionField): LayerSet {
            val set = requireNotNull(sidecar) { "the mf_* families need a sidecar with a background motion-field rule" }
            return LayerSet(set.baseEventTsUs, set.layers, set.rules.map { if (it.id == rule.id) rule else it }, set.baseVisible)
                .withLayerVisible(rule.layerId, false)
        }
        fun bg(): LayerRule.MotionField = requireNotNull(background) { "the mf_* families need a sidecar with a background motion-field rule" }
        val points = ArrayList<Point>()
        points += Point("none", "identity", 0, LayerSet(baseEventTsUs = base))
        for (family in families) when (family) {
            "baf_support" -> for (k in 1..8) points += Point(
                family, "support>=$k", k,
                noiseOnly(LayerRule.Noise(id = 1, layerId = 1, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8, minSupport = k))
            )
            "baf_dt" -> for (dt in intArrayOf(64, 32, 16, 8, 4, 2, 1)) points += Point(
                family, "dt<=$dt", dt,
                noiseOnly(LayerRule.Noise(id = 1, layerId = 1, model = LayerRule.Noise.BAF, radius = 1, dtTicks = dt, minSupport = 1))
            )
            "mlpf" -> for (th in intArrayOf(-128, -64, -32, -16, 0, 16, 32, 64, 128)) points += Point(
                family, "logit<$th", th, noiseOnly(LayerRule.Noise(id = 1, layerId = 1, thresholdLogit128 = th))
            )
            "mf_scale" -> for (pct in intArrayOf(50, 75, 100, 150, 200, 300)) {
                val rule = bg()
                fun scaled(v: Int): Int = if (v < 0) v else ((v * pct + 99) / 100).coerceAtLeast(1)
                val thresholds = rule.thresholds?.let { t -> IntArray(t.size) { i -> scaled(t[i]) } }
                points += Point(family, "tau*$pct%", pct, withBackground(rule.copy(threshold = scaled(rule.threshold), thresholds = thresholds)))
            }
            "mf_fixed" -> for (tau in intArrayOf(2, 3, 4, 5, 6, 8, 10, 12)) points += Point(
                family, "tau=$tau", tau, withBackground(bg().copy(threshold = tau, thresholds = null))
            )
            else -> throw IllegalArgumentException("unknown sweep family: $family")
        }
        return points
    }
}
