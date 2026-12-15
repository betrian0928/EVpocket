package com.example.handyevent.desktop

import com.example.handyevent.Evt3EventHistogram
import com.example.handyevent.LayerCensus
import com.example.handyevent.LayerEdits
import com.example.handyevent.LayerKind
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * The part of the recording the timeline shows: `[startUs, startUs + spanUs)`, µs relative to the first event, inside
 * `[0, durationUs]`. Immutable; every change returns a new viewport, clamped (the span between [minSpanUs] and the
 * whole recording, the start so that the span stays inside it).
 */
class TimelineViewport private constructor(val durationUs: Long, val startUs: Double, val spanUs: Double) {

    /** The smallest span the zoom reaches: [MIN_SPAN_US], or the whole recording when it is shorter. */
    val minSpanUs: Double get() = min(MIN_SPAN_US, total)

    private val total: Double get() = max(durationUs, 1L).toDouble()

    val endUs: Double get() = startUs + spanUs

    /** True when the whole recording is on show. */
    val isWhole: Boolean get() = spanUs >= total

    /** Recording time per pixel over [widthPx]. */
    fun usPerPx(widthPx: Float): Double = spanUs / max(widthPx, 1f)

    fun xOf(tUs: Double, widthPx: Float): Float = ((tUs - startUs) / spanUs * widthPx).toFloat()

    fun timeAt(x: Float, widthPx: Float): Double = startUs + x / max(widthPx, 1f) * spanUs

    /** [factor] > 1 zooms in, keeping the time under [x] where it is on screen. */
    fun zoomedAt(x: Float, widthPx: Float, factor: Double): TimelineViewport {
        if (!(factor > 0.0)) return this
        val frac = (x / max(widthPx, 1f)).toDouble().coerceIn(0.0, 1.0)
        val anchor = startUs + frac * spanUs
        val span = (spanUs / factor).coerceIn(minSpanUs, total)
        return of(durationUs, anchor - frac * span, span)
    }

    /** Moved by [dxPx] pixels of [widthPx] (positive: later). */
    fun pannedBy(dxPx: Float, widthPx: Float): TimelineViewport = of(durationUs, startUs + dxPx / max(widthPx, 1f) * spanUs, spanUs)

    /** The same span, starting at [tUs]. */
    fun startingAt(tUs: Double): TimelineViewport = of(durationUs, tUs, spanUs)

    /** The same span, centred on [tUs]. */
    fun centredOn(tUs: Double): TimelineViewport = of(durationUs, tUs - spanUs / 2, spanUs)

    /** `[t0Us, t1Us)` with a margin of [marginFrac] of it on both sides. */
    fun showing(t0Us: Double, t1Us: Double, marginFrac: Double = 0.1): TimelineViewport {
        val len = max(t1Us - t0Us, 0.0)
        val span = (len * (1 + 2 * marginFrac)).coerceIn(minSpanUs, total)
        return of(durationUs, (t0Us + t1Us) / 2 - span / 2, span)
    }

    /**
     * Keeps [tUs] (the playhead) on show while it plays: unchanged while it is inside, else the next page, the
     * playhead [leadFrac] of the span from the left edge (a seek behind the view pages back the same way).
     */
    fun following(tUs: Double, leadFrac: Double = 0.05): TimelineViewport {
        if (isWhole || (tUs >= startUs && tUs <= endUs)) return this
        return of(durationUs, tUs - leadFrac * spanUs, spanUs)
    }

    fun whole(): TimelineViewport = whole(durationUs)

    override fun equals(other: Any?): Boolean =
        other is TimelineViewport && other.durationUs == durationUs && other.startUs == startUs && other.spanUs == spanUs

    override fun hashCode(): Int = (durationUs.hashCode() * 31 + startUs.hashCode()) * 31 + spanUs.hashCode()

    override fun toString(): String = String.format(Locale.US, "TimelineViewport(%.0f + %.0f of %d us)", startUs, spanUs, durationUs)

    companion object {
        /** 5 ms across the timeline: a few µs per pixel, the scale of a rule's edge or a slice. */
        const val MIN_SPAN_US = 5_000.0
        /** One wheel notch zooms by this factor. */
        const val WHEEL_ZOOM = 1.25

        fun whole(durationUs: Long): TimelineViewport = TimelineViewport(durationUs, 0.0, max(durationUs, 1L).toDouble())

        fun of(durationUs: Long, startUs: Double, spanUs: Double): TimelineViewport {
            val total = max(durationUs, 1L).toDouble()
            val span = spanUs.coerceIn(min(MIN_SPAN_US, total), total)
            val start = startUs.coerceIn(0.0, total - span)
            return TimelineViewport(durationUs, start, span)
        }
    }
}

/** A rule as the timeline draws it: its span clamped to the recording (sentinels included), and what to mark in it. */
class LaneBlock(
    val rule: LayerRule,
    /** Span, µs relative to the first event, clamped to `[0, durationUs]`. */
    val t0Us: Double,
    val t1Us: Double,
    /** It covers the whole recording (a noise rule, an IMU motion field, a whole-recording pixel set). */
    val recordingLong: Boolean,
    /** Keyframe times of a track (clamped), else empty. */
    val keyTimesUs: DoubleArray
) {
    val enabled: Boolean get() = rule.enabled
}

/** One lane: the base (id 0, the events no rule takes) or a layer, with its rules in priority order. */
class Lane(
    val id: Int,
    val name: String,
    val colorArgb: Int,
    val visible: Boolean,
    val kind: LayerKind?,
    val blocks: List<LaneBlock>
) {
    val isBase: Boolean get() = id == 0

    /** The block under [tUs] (within [slopUs]), the last one in priority order (the one that wins), or null. */
    fun blockAt(tUs: Double, slopUs: Double): LaneBlock? =
        blocks.lastOrNull { tUs >= it.t0Us - slopUs && tUs < it.t1Us + slopUs }

    /**
     * The block a click at [tUs] picks: the one that wins there, or, when the rule [selectedRuleId] is under the click
     * too, the next one below it (so repeated clicks go through rules that lie on top of each other); null for none.
     */
    fun blockToPick(tUs: Double, slopUs: Double, selectedRuleId: Int): LaneBlock? {
        val under = blocks.filter { tUs >= it.t0Us - slopUs && tUs < it.t1Us + slopUs }
        if (under.isEmpty()) return null
        val i = under.indexOfFirst { it.rule.id == selectedRuleId }
        return if (i < 0) under.last() else under[(i - 1 + under.size) % under.size]
    }
}

/** A rule's span for a notice or the rule list (the core's, which the phone's timeline uses too). */
fun ruleSpanText(rule: LayerRule, durationUs: Long): String = LayerEdits.spanText(rule, durationUs)

/** Why [rule]'s span stops where it does (the core's text, shared with the phone). */
fun retimeLimit(rule: LayerRule): String = LayerEdits.retimeLimitText(rule)

/**
 * Snapping of a dragged edge: to the nearest of [targets] within [reachUs], so a rule's end meets the playhead or
 * another rule's start exactly. Targets are µs relative to the first event.
 */
object TimelineSnap {
    /** The target nearest [tUs] within [reachUs], or null. */
    fun nearest(tUs: Double, targets: DoubleArray, reachUs: Double): Double? {
        var best: Double? = null
        var bestD = reachUs
        for (c in targets) {
            val d = abs(c - tUs)
            if (d <= bestD) {
                best = c
                bestD = d
            }
        }
        return best
    }

    /**
     * Where a drag can snap: the start and end of the recording, [extra] (the playhead when the drag began, the edit
     * window's edges) and the edges of every rule on the [lanes] except [exceptRuleId]'s (the one being dragged).
     */
    fun targets(lanes: List<Lane>, durationUs: Long, extra: DoubleArray, exceptRuleId: Int): DoubleArray {
        val out = ArrayList<Double>(2 + extra.size + lanes.sumOf { it.blocks.size } * 2)
        out += 0.0
        out += durationUs.toDouble()
        for (e in extra) if (e >= 0.0) out += e
        for (lane in lanes) for (b in lane.blocks) if (b.rule.id != exceptRuleId) {
            out += b.t0Us
            out += b.t1Us
        }
        return out.toDoubleArray()
    }

    /** The shift that snaps a span `[t0Us, t1Us)` moved by [deltaUs] with either edge (the nearer snap wins), or [deltaUs]. */
    fun move(t0Us: Double, t1Us: Double, deltaUs: Double, targets: DoubleArray, reachUs: Double): Pair<Double, Double?> {
        val a = nearest(t0Us + deltaUs, targets, reachUs)
        val b = nearest(t1Us + deltaUs, targets, reachUs)
        val da = a?.let { it - (t0Us + deltaUs) }
        val db = b?.let { it - (t1Us + deltaUs) }
        return when {
            da != null && (db == null || abs(da) <= abs(db)) -> deltaUs + da to a
            db != null -> deltaUs + db to b
            else -> deltaUs to null
        }
    }
}

object LaneModel {
    /** The base lane first, then one lane per layer in the set's order (the layer list's order). */
    fun of(set: LayerSet, durationUs: Long, baseName: String = "原始（未分层）", baseColor: Int = 0xFFC2CDE0.toInt()): List<Lane> {
        val byLayer = set.rules.groupBy { it.layerId }
        val lanes = ArrayList<Lane>(set.layers.size + 1)
        lanes += Lane(0, baseName, baseColor, set.baseVisible, null, emptyList())
        for (layer in set.layers) {
            val blocks = byLayer[layer.id].orEmpty().map { block(it, durationUs) }
            lanes += Lane(layer.id, layer.name, layer.colorArgb, layer.visible, layer.kind, blocks)
        }
        return lanes
    }

    fun block(rule: LayerRule, durationUs: Long): LaneBlock {
        val t0 = clamp(rule.t0Us, durationUs)
        val t1 = clamp(rule.t1Us, durationUs)
        val keys = if (rule is LayerRule.Track) DoubleArray(rule.keys.size) { clamp(rule.keys[it].tUs, durationUs) } else DoubleArray(0)
        // By kind: a noise rule or a motion field over the whole recording is a property of the stream, drawn as a band;
        // a box or a shape that happens to run from the start to the end is still a block.
        val longKind = rule is LayerRule.Noise || rule is LayerRule.MotionField
        return LaneBlock(rule, t0, t1, longKind && rule.t0Us <= 0L && rule.t1Us >= durationUs, keys)
    }

    /** [tUs] inside `[0, durationUs]`, safe for the `Long.MIN_VALUE` / `Long.MAX_VALUE` sentinels. */
    fun clamp(tUs: Long, durationUs: Long): Double = tUs.coerceIn(0L, maxOf(durationUs, 0L)).toDouble()
}

/**
 * The event-rate strip's columns over a viewport: the mean rate (events per second) of each pixel column and whether
 * it holds an empty tick (4,096 µs without a single event). [base] is the recording's first event (decoder µs).
 */
class RateColumns(val mean: FloatArray, val empty: BooleanArray) {
    companion object {
        fun of(h: Evt3EventHistogram, base: Long, v: TimelineViewport, columns: Int): RateColumns {
            val n = columns.coerceAtLeast(0)
            val mean = FloatArray(n)
            val empty = BooleanArray(n)
            val per = v.spanUs / maxOf(n, 1)
            for (c in 0 until n) {
                // The part of the column inside the recording: past its end there is no rate, not a zero one.
                val a = v.startUs + c * per
                val b = minOf(a + per, v.durationUs.toDouble() + 1.0)
                if (b <= a) continue
                mean[c] = (h.eventsBetween(base + a, base + b) / ((b - a) / 1e6)).toFloat()
                empty[c] = h.emptyTicksBetween(base + a, base + b) > 0
            }
            return RateColumns(mean, empty)
        }

        /** The scale of the strip: the busiest tick of the recording, events per second (fixed while zooming). */
        fun peakRate(h: Evt3EventHistogram): Double = h.peak / (Evt3EventHistogram.TICK_US / 1e6)
    }
}

/**
 * A snapshot of a (possibly still running) [LayerCensus] as prefix sums, for drawing: each lane's share of the events
 * in a time range, and the events of the visible layers (what the B view keeps). Bins at or after [coveredBins] are not
 * counted yet.
 */
class CensusColumns private constructor(
    private val census: LayerCensus,
    private val prefix: Map<Int, LongArray>,
    private val totalPrefix: LongArray,
    val coveredBins: Int,
    /** Each id's largest share of one bin over the counted bins (the lane's full height). */
    val peakShare: Map<Int, Double>
) {
    val complete: Boolean get() = coveredBins >= census.binCount

    /** Decoder time up to which the counts are final. */
    val coveredUs: Long get() = census.startUs + coveredBins.toLong() * census.binUs

    /** Events of [id] in `[fromUs, toUs)` (decoder µs; bins cut in proportion), counted bins only. */
    fun events(id: Int, fromUs: Double, toUs: Double): Double = prefix[id]?.let { between(it, fromUs, toUs) } ?: 0.0

    /**
     * Fraction of the events of [ids] among all events over the census bins `[fromUs, toUs)` touches (widened to whole
     * bins, where the census is exact), or -1 when nothing there is counted.
     */
    fun fraction(ids: List<Int>, fromUs: Double, toUs: Double): Double {
        val a = census.startUs + Math.floor((fromUs - census.startUs) / census.binUs) * census.binUs
        val b = census.startUs + Math.ceil((toUs - census.startUs) / census.binUs) * census.binUs
        val all = allEvents(a, b)
        return if (all > 0.0) ids.sumOf { events(it, a, b) } / all else -1.0
    }

    /** All events in `[fromUs, toUs)`, counted bins only. */
    fun allEvents(fromUs: Double, toUs: Double): Double = between(totalPrefix, fromUs, toUs)

    /** Share of [id] of the events in `[fromUs, toUs)`, or -1 when nothing there is counted (or there are no events). */
    fun share(id: Int, fromUs: Double, toUs: Double): Double {
        val all = allEvents(fromUs, toUs)
        return if (all > 0.0) events(id, fromUs, toUs) / all else -1.0
    }

    private fun between(p: LongArray, fromUs: Double, toUs: Double): Double {
        if (!(toUs > fromUs)) return 0.0
        return cumulative(p, toUs) - cumulative(p, fromUs)
    }

    private fun cumulative(p: LongArray, tUs: Double): Double {
        val x = ((tUs - census.startUs) / census.binUs).coerceIn(0.0, coveredBins.toDouble())
        val k = x.toInt()
        if (k >= coveredBins) return p[coveredBins].toDouble()
        return p[k] + (p[k + 1] - p[k]) * (x - k)
    }

    companion object {
        fun of(census: LayerCensus): CensusColumns {
            val covered = if (census.complete) census.binCount
            else ((census.coveredUs - census.startUs) / census.binUs).toInt().coerceIn(0, census.binCount)
            val ids = census.layerIds()
            val prefix = HashMap<Int, LongArray>()
            val total = LongArray(covered + 1)
            val counts = ids.associateWith { census.counts(it)!! }
            for (id in ids) {
                val c = counts.getValue(id)
                val p = LongArray(covered + 1)
                for (k in 0 until covered) p[k + 1] = p[k] + c[k]
                prefix[id] = p
            }
            for (k in 0 until covered) {
                var s = 0L
                for (id in ids) s += counts.getValue(id)[k]
                total[k + 1] = total[k] + s
            }
            val peak = HashMap<Int, Double>()
            for (id in ids) {
                val p = prefix.getValue(id)
                var best = 0.0
                for (k in 0 until covered) {
                    val all = total[k + 1] - total[k]
                    if (all > 0) best = maxOf(best, (p[k + 1] - p[k]).toDouble() / all)
                }
                peak[id] = best
            }
            return CensusColumns(census, prefix, total, covered, peak)
        }
    }
}

/** A ruler tick: its time (µs relative to the first event), whether it is a labelled one, and the label. */
class RulerTick(val tUs: Double, val major: Boolean, val label: String?)

object TimelineRuler {
    /** Labelled ticks at least this far apart (a label such as "123.4567 s" fits). */
    const val MIN_MAJOR_PX = 84f

    /** Steps of a second and more, in seconds, with their minor steps: a clock's, not 1-2-5 (no 50 s ticks). */
    private val CLOCK_STEPS = doubleArrayOf(1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1_800.0, 3_600.0, 7_200.0, 10_800.0, 21_600.0)
    private val CLOCK_MINORS = doubleArrayOf(0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1_800.0, 3_600.0, 7_200.0)

    /**
     * The labelled step for [usPerPx]: below a second the first 1, 2 or 5 × 10^k µs at least [minMajorPx] wide, from
     * a second on the first clock step (1, 2, 5, 10, 15, 30 s, 1, 2, 5, 10, 15, 30 min, …).
     */
    fun majorStepUs(usPerPx: Double, minMajorPx: Float = MIN_MAJOR_PX): Double {
        val want = max(usPerPx * minMajorPx, 1.0)
        if (want > 1e6) {
            for (s in CLOCK_STEPS) if (s * 1e6 >= want * (1 - 1e-9)) return s * 1e6
            var step = CLOCK_STEPS.last() * 1e6
            while (step < want) step *= 2
            return step
        }
        var decade = 10.0.pow(floor(log10(want)))
        while (true) {
            for (m in doubleArrayOf(1.0, 2.0, 5.0)) if (m * decade >= want * (1 - 1e-9)) return m * decade
            decade *= 10
        }
    }

    /** Unlabelled ticks between labelled ones: fifths of a 1 or 5 step, quarters of a 2, a clock's below a clock step. */
    fun minorStepUs(majorUs: Double): Double {
        val clock = CLOCK_STEPS.indexOfFirst { abs(it * 1e6 - majorUs) < 1e-3 }
        if (clock >= 0) return CLOCK_MINORS[clock] * 1e6
        if (majorUs > CLOCK_STEPS.last() * 1e6) return majorUs / 4
        val lead = majorUs / 10.0.pow(floor(log10(majorUs) + 1e-9))
        return majorUs / if (lead in 1.5..2.5) 4 else 5
    }

    /** Decimals of a seconds label that tell the ticks of [majorUs] apart. */
    fun decimalsFor(majorUs: Double): Int = max(0, ceil(-log10(majorUs / 1e6) - 1e-9).toInt())

    fun label(tUs: Double, decimals: Int): String = String.format(Locale.US, "%.${decimals}f s", tUs / 1e6)

    /** "m:ss.fff" from whole units of 10^-[decimals] s, so 59.9996 s at 3 decimals reads 1:00.000, not 0:60.000. */
    fun minuteLabel(tUs: Double, decimals: Int): String {
        val scale = 10.0.pow(decimals).toLong()
        val units = Math.round(tUs / 1e6 * scale)
        val perMinute = 60L * scale
        val minutes = units / perMinute
        val rest = units % perMinute
        val seconds = rest / scale
        return if (decimals == 0) String.format(Locale.US, "%d:%02d", minutes, seconds)
        else String.format(Locale.US, "%d:%02d.%0${decimals}d", minutes, seconds, rest % scale)
    }

    /** Recordings at least this long are labelled in minutes. */
    const val MINUTE_LABELS_FROM_US = 60_000_000L

    /** The ticks over [viewport] for a ruler [widthPx] wide, minor and major, in time order. */
    fun ticks(viewport: TimelineViewport, widthPx: Float, minMajorPx: Float = MIN_MAJOR_PX): List<RulerTick> {
        val major = majorStepUs(viewport.usPerPx(widthPx), minMajorPx)
        val minor = minorStepUs(major)
        val decimals = decimalsFor(major)
        val minutes = viewport.durationUs >= MINUTE_LABELS_FROM_US
        val ratio = Math.round(major / minor)
        val out = ArrayList<RulerTick>()
        var k = ceil(viewport.startUs / minor - 1e-9).toLong()
        while (true) {
            val t = k * minor
            if (t > viewport.endUs + 1e-6) break
            val isMajor = Math.floorMod(k, ratio) == 0L
            out += RulerTick(t, isMajor, if (!isMajor) null else if (minutes) minuteLabel(t, decimals) else label(t, decimals))
            k++
        }
        return out
    }
}
