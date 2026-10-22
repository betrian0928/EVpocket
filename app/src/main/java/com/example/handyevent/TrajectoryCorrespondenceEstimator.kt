package com.example.handyevent

import kotlin.math.abs
import kotlin.math.sqrt

/** One candidate object's normalized source-coordinate trajectory, in its own sensor clock. */
internal class ObjectTrajectory(
    val generation: Long,
    points: List<Point>,
) {
    val points = points.toList()
    data class Point(val timeNs: Long, val x: Double, val y: Double)
    init {
        require(generation > 0 && this.points.size <= 512)
        require(this.points.all { it.timeNs >= 0 && it.x.isFinite() && it.y.isFinite() &&
            it.x in 0.0..1.0 && it.y in 0.0..1.0 })
        require(this.points.zipWithNext().all { (a, b) -> a.timeNs < b.timeNs })
        require(this.points.isEmpty() || this.points.last().timeNs - this.points.first().timeNs <= 60_000_000_000)
    }
}

/**
 * Experimental single-target trajectory baseline for fixed cameras and approximately affine
 * motion across the observed area. Searches a time shift and fits a 2-D affine map, then scores
 * disjoint later points. It does not infer identity from a single pair or a category match.
 *
 * A returned hypothesis is an empirical motion fit, NOT a measured EventRgbClockRelation,
 * a general camera calibration, or proof of identity. Its clock uncertainty is not bounded.
 * A caller still needs track continuity, source/ROI lifetime checks and future confirmation.
 */
internal class TrajectoryCorrespondenceEstimator(private val config: Config = Config()) {
    data class Config(
        val minShiftNs: Long = -1_000_000_000,
        val maxShiftNs: Long = 1_000_000_000,
        val shiftStepNs: Long = 25_000_000,
        val distinctShiftNs: Long = 150_000_000,
        val minPairs: Int = 36,
        val minSpanNs: Long = 3_000_000_000,
        val maxInterpolationGapNs: Long = 350_000_000,
        val maxTrainRms: Double = .02,
        val maxValidationRms: Double = .035,
        val maxValidationError: Double = .08,
        val minDistinctShiftErrorGap: Double = .006,
    ) {
        init {
            require(minShiftNs >= -5_000_000_000 && maxShiftNs <= 5_000_000_000 && minShiftNs < maxShiftNs)
            require(shiftStepNs > 0 && (maxShiftNs - minShiftNs) / shiftStepNs in 2..400)
            require(distinctShiftNs >= shiftStepNs && distinctShiftNs <= (maxShiftNs - minShiftNs) / 2)
            require(minPairs in 12..512 && minSpanNs > 0 && maxInterpolationGapNs > 0)
            require(listOf(maxTrainRms, maxValidationRms, maxValidationError, minDistinctShiftErrorGap)
                .all { it.isFinite() && it > 0 })
        }
    }

    data class Affine(val xx: Double, val xy: Double, val xt: Double,
        val yx: Double, val yy: Double, val yt: Double) {
        fun map(x: Double, y: Double): Pair<Double, Double> =
            (xx * x + xy * y + xt) to (yx * x + yy * y + yt)
    }
    enum class Outcome { INSUFFICIENT_HISTORY, DEGENERATE_MOTION, INCONSISTENT_MOTION,
        AMBIGUOUS_TIME_SHIFT, SHIFT_AT_SEARCH_BOUNDARY, HYPOTHESIS }
    data class Hypothesis(
        val eventGeneration: Long,
        val rgbGeneration: Long,
        val eventAnchorNs: Long,
        val rgbAnchorNs: Long,
        /** RGB relative time = event relative time + shift, with each relative to its anchor. */
        val relativeShiftNs: Long,
        val eventToRgb: Affine,
        val trainedPairs: Int,
        val validatedPairs: Int,
        val trainingRms: Double,
        val validationRms: Double,
        val distinctShiftErrorGap: Double,
        val lastLearningEventNs: Long,
        val lastLearningRgbNs: Long,
    ) {
        fun rgbTimeForEvent(eventTimeNs: Long): Long? = try {
            Math.addExact(rgbAnchorNs, Math.addExact(Math.subtractExact(eventTimeNs, eventAnchorNs), relativeShiftNs))
                .takeIf { it >= 0 }
        } catch (_: ArithmeticException) { null }
    }
    data class Result(val outcome: Outcome, val hypothesis: Hypothesis? = null, val pairs: Int = 0)
    enum class Continuation { NEED_MORE_DATA, WRONG_SOURCE, INCONSISTENT, CONSISTENT }
    data class ContinuationEvidence(val outcome: Continuation, val pairs: Int = 0, val rms: Double? = null,
        val lastEventNs: Long? = null)
    private data class PairPoint(val event: ObjectTrajectory.Point, val rgb: ObjectTrajectory.Point)
    private data class Score(val rms: Double, val maximum: Double)
    private data class Candidate(val shift: Long, val affine: Affine, val train: Score, val validation: Score)

    fun estimate(event: ObjectTrajectory, rgb: ObjectTrajectory): Result {
        if (event.points.isEmpty() || rgb.points.isEmpty()) return Result(Outcome.INSUFFICIENT_HISTORY)
        val e0 = event.points.first().timeNs
        val r0 = rgb.points.first().timeNs
        val eventRelative = event.points.map { it.copy(timeNs = it.timeNs - e0) }
        val rgbRelative = rgb.points.map { it.copy(timeNs = it.timeNs - r0) }
        // Every candidate uses the same event samples. Edge shifts cannot win by discarding
        // hard observations or using fewer validation points.
        val common = eventRelative.filter {
            it.timeNs >= -config.minShiftNs && it.timeNs <= rgbRelative.last().timeNs - config.maxShiftNs
        }
        if (common.size < config.minPairs || common.last().timeNs - common.first().timeNs < config.minSpanNs)
            return Result(Outcome.INSUFFICIENT_HISTORY, pairs = common.size)
        val split = common.size * 2 / 3
        if (common.last().timeNs - common[split].timeNs < config.minSpanNs / 4)
            return Result(Outcome.INSUFFICIENT_HISTORY, pairs = common.size)
        val candidates = ArrayList<Candidate>()
        var completeCandidates = 0
        var shift = config.minShiftNs
        while (shift <= config.maxShiftNs) {
            val pairs = common.mapNotNull { e -> interpolate(rgbRelative, e.timeNs + shift)?.let { PairPoint(e, it) } }
            if (pairs.size == common.size) {
                completeCandidates++
                val train = pairs.take(split)
                val affine = fit(train)
                if (affine != null) {
                    candidates += Candidate(shift, affine, score(affine, train), score(affine, pairs.drop(split)))
                }
            }
            shift += config.shiftStepNs
        }
        val best = candidates.minByOrNull { it.validation.rms }
            ?: return Result(if (completeCandidates == 0) Outcome.INSUFFICIENT_HISTORY else Outcome.DEGENERATE_MOTION,
                pairs = common.size)
        if (best.train.rms > config.maxTrainRms || best.validation.rms > config.maxValidationRms ||
            best.validation.maximum > config.maxValidationError)
            return Result(Outcome.INCONSISTENT_MOTION, pairs = common.size)
        // A time shift on a straight or periodic path can be absorbed into the spatial map.
        // A low fitting error alone therefore cannot identify synchronization or identity.
        val competitor = candidates.filter { abs(it.shift - best.shift) >= config.distinctShiftNs }
            .minOfOrNull { it.validation.rms }
        if (competitor == null || competitor - best.validation.rms < config.minDistinctShiftErrorGap)
            return Result(Outcome.AMBIGUOUS_TIME_SHIFT, pairs = common.size)
        if (best.shift - config.minShiftNs < config.shiftStepNs || config.maxShiftNs - best.shift < config.shiftStepNs)
            return Result(Outcome.SHIFT_AT_SEARCH_BOUNDARY, pairs = common.size)
        return Result(Outcome.HYPOTHESIS, Hypothesis(event.generation, rgb.generation, e0, r0,
            best.shift, best.affine, split, common.size - split, best.train.rms, best.validation.rms,
            competitor - best.validation.rms, e0 + common.last().timeNs,
            // Also exclude RGB samples observed during model selection from future confirmation.
            rgb.points.last().timeNs), common.size)
    }

    /** Frozen hypothesis evaluated on observations after BOTH learning histories, without refit. */
    fun checkContinuation(h: Hypothesis, event: ObjectTrajectory, rgb: ObjectTrajectory,
        minPairs: Int = 12, minSpanNs: Long = 1_000_000_000): ContinuationEvidence {
        require(minPairs >= 2 && minSpanNs > 0)
        if (h.eventGeneration != event.generation || h.rgbGeneration != rgb.generation)
            return ContinuationEvidence(Continuation.WRONG_SOURCE)
        val newRgb = rgb.points.filter { it.timeNs > h.lastLearningRgbNs }
        val pairs = event.points.filter { it.timeNs > h.lastLearningEventNs }.mapNotNull { e ->
            val target = h.rgbTimeForEvent(e.timeNs) ?: return@mapNotNull null
            interpolate(newRgb, target)?.let { PairPoint(e, it) }
        }
        if (pairs.size < minPairs || pairs.last().event.timeNs - pairs.first().event.timeNs < minSpanNs)
            return ContinuationEvidence(Continuation.NEED_MORE_DATA, pairs.size)
        val score = score(h.eventToRgb, pairs)
        return ContinuationEvidence(if (score.rms <= config.maxValidationRms && score.maximum <= config.maxValidationError)
            Continuation.CONSISTENT else Continuation.INCONSISTENT, pairs.size, score.rms, pairs.last().event.timeNs)
    }

    private fun interpolate(points: List<ObjectTrajectory.Point>, target: Long): ObjectTrajectory.Point? {
        if (points.isEmpty() || target < points.first().timeNs || target > points.last().timeNs) return null
        var lo = 0
        var hi = points.lastIndex
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (points[mid].timeNs < target) lo = mid + 1 else hi = mid
        }
        val b = points[lo]
        if (b.timeNs == target) return b
        if (lo == 0) return null
        val a = points[lo - 1]
        val gap = b.timeNs - a.timeNs
        if (gap > config.maxInterpolationGapNs) return null
        val alpha = (target - a.timeNs).toDouble() / gap
        return ObjectTrajectory.Point(target, a.x + alpha * (b.x - a.x), a.y + alpha * (b.y - a.y))
    }

    /** Centered two-variable least squares, with a rank check before the 2x2 solve. */
    private fun fit(pairs: List<PairPoint>): Affine? {
        val n = pairs.size.toDouble()
        val x = pairs.sumOf { it.event.x } / n
        val y = pairs.sumOf { it.event.y } / n
        val u = pairs.sumOf { it.rgb.x } / n
        val v = pairs.sumOf { it.rgb.y } / n
        var xx = 0.0; var xy = 0.0; var yy = 0.0
        var xu = 0.0; var yu = 0.0; var xv = 0.0; var yv = 0.0
        for (p in pairs) {
            val dx = p.event.x - x; val dy = p.event.y - y
            xx += dx * dx; xy += dx * dy; yy += dy * dy
            xu += dx * (p.rgb.x - u); yu += dy * (p.rgb.x - u)
            xv += dx * (p.rgb.y - v); yv += dy * (p.rgb.y - v)
        }
        val discriminant = sqrt((xx - yy) * (xx - yy) + 4 * xy * xy)
        val small = (xx + yy - discriminant) / 2
        val large = (xx + yy + discriminant) / 2
        if (small / n < .0001 || large <= 0 || small / large < .02) return null
        val det = xx * yy - xy * xy
        val a = (xu * yy - yu * xy) / det
        val b = (yu * xx - xu * xy) / det
        val c = (xv * yy - yv * xy) / det
        val d = (yv * xx - xv * xy) / det
        // Reject a collapsing or wildly extrapolating affine fit.
        if (!listOf(a, b, c, d).all(Double::isFinite) || abs(a * d - b * c) < .03 ||
            sqrt(a * a + b * b) !in .1..8.0 || sqrt(c * c + d * d) !in .1..8.0) return null
        return Affine(a, b, u - a * x - b * y, c, d, v - c * x - d * y)
    }

    private fun score(affine: Affine, pairs: List<PairPoint>): Score {
        var sum = 0.0
        var maximum = 0.0
        for (p in pairs) {
            val (x, y) = affine.map(p.event.x, p.event.y)
            val squared = (x - p.rgb.x) * (x - p.rgb.x) + (y - p.rgb.y) * (y - p.rgb.y)
            sum += squared
            maximum = maxOf(maximum, squared)
        }
        return Score(sqrt(sum / pairs.size), sqrt(maximum))
    }
}
