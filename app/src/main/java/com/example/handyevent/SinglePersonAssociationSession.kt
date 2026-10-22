package com.example.handyevent

import kotlin.math.hypot

/**
 * Bounded experimental online adapter around the trajectory estimator. Call from one worker,
 * never the UI thread: an estimation step may inspect dozens of time-shift hypotheses.
 * Inputs are independent detector observations; no image pixels or calibrated geometry.
 *
 * A shared ID is a model prediction under a stationary-camera/single-visible-person assumption.
 * It is not ground truth. Missing people, competing people, discontinuities, ROI/source changes
 * and stale evidence withdraw the ID. Multi-person crossing/reidentification are not supported.
 */
internal class SinglePersonAssociationSession(
    private val estimator: TrajectoryCorrespondenceEstimator = TrajectoryCorrespondenceEstimator(),
    private val maxIdleNs: Long = 750_000_000,
) {
    enum class Phase { WAITING, COLLECTING, CHECKING, PREDICTED_ASSOCIATION, REJECTED }
    data class State(val phase: Phase, val reason: String, val predictedId: Long? = null,
        val rgbSamples: Int = 0, val eventSamples: Int = 0,
        val hypothesis: TrajectoryCorrespondenceEstimator.Hypothesis? = null)
    private var region: CommonViewRoi? = null
    private val rgbPoints = ArrayDeque<ObjectTrajectory.Point>()
    private val eventPoints = ArrayDeque<ObjectTrajectory.Point>()
    private var seenRgb = -1L
    private var seenEvent = -1L
    private var rgbAdvancedAt = -1L
    private var eventAdvancedAt = -1L
    private var lastCall = -1L
    private var lastFitAt = -1L
    private var candidateAt = -1L
    private var lastConfirmedEvent = -1L
    private var confirmedAt = -1L
    private var nextId = 1L
    private var hypothesis: TrajectoryCorrespondenceEstimator.Hypothesis? = null
    private var blockedGenerations: Pair<Long, Long>? = null
    private var state = State(Phase.WAITING, "需要共同视野和连续单人轨迹")

    init { require(maxIdleNs in 100_000_000..5_000_000_000) }

    fun update(view: IndependentCameraView?, roi: CommonViewRoi?, nowNs: Long): State {
        require(nowNs >= 0 && nowNs >= lastCall)
        lastCall = nowNs
        if (region != roi) {
            region = roi
            seenRgb = -1; seenEvent = -1
            rgbAdvancedAt = -1; eventAdvancedAt = -1
            clear(Phase.WAITING, "共同视野或来源已变化")
        }
        if (roi == null) return clear(Phase.WAITING, "请先设置共同视野")
        val generations = roi.rgbGeneration to roi.eventGeneration
        if (blockedGenerations == generations) return clear(Phase.REJECTED, "时间戳回退，需要重新连接来源")
        if (blockedGenerations != null) blockedGenerations = null
        if (view?.phase != AlgorithmPhase.RUNNING || view.rgb == null || view.event == null)
            return clear(Phase.WAITING, "等待两路新观测")
        val rgb = view.rgb
        val event = view.event
        if (rgb.streamGeneration != roi.rgbGeneration || event.streamGeneration != roi.eventGeneration ||
            rgb.geometry != roi.rgbGeometry || event.geometry != roi.eventGeometry ||
            rgb.timestampSource != RgbTimestampSource.REALTIME)
            return clear(Phase.REJECTED, "来源、尺寸或 RGB 时钟不符")
        if (event.windowStartTimestampUs < 0 || event.windowEndTimestampUs < event.windowStartTimestampUs || rgb.timestampNs < 0)
            return clear(Phase.REJECTED, "事件窗口时间无效或过长")
        val durationUs = event.windowEndTimestampUs - event.windowStartTimestampUs
        if (durationUs > 250_000) return clear(Phase.REJECTED, "事件窗口时间无效或过长")
        // A box aggregated over an event interval has no exact exposure instant. Use its
        // midpoint only as this baseline's motion proxy, never as synchronization truth.
        val eventNs = try {
            Math.multiplyExact(event.windowStartTimestampUs + durationUs / 2, 1000L)
        } catch (_: ArithmeticException) { return clear(Phase.REJECTED, "事件时间溢出") }
        if (rgb.timestampNs < seenRgb || eventNs < seenEvent) {
            blockedGenerations = generations
            return clear(Phase.REJECTED, "时间戳回退，需要重新连接来源")
        }
        val newRgb = rgb.timestampNs > seenRgb
        val newEvent = eventNs > seenEvent
        seenRgb = rgb.timestampNs; seenEvent = eventNs
        if (newRgb) rgbAdvancedAt = nowNs
        if (newEvent) eventAdvancedAt = nowNs
        if (rgbAdvancedAt < 0 || eventAdvancedAt < 0 || nowNs - rgbAdvancedAt > maxIdleNs || nowNs - eventAdvancedAt > maxIdleNs)
            return clear(Phase.WAITING, "观测未更新，已撤销对应")
        val filtered = roi.filter(view)
        val rgbPeople = filtered.rgb!!.detections.filter { person(it, DetectionClassCompatibility.Model.DAGR_DSEC) }
        val eventPeople = filtered.event!!.detections.filter { person(it, DetectionClassCompatibility.Model.EVENT_PERSON_YOLO) }
        if (rgbPeople.size != 1 || eventPeople.size != 1)
            return clear(Phase.WAITING, "需要两路各一个人；多人或漏检时不关联")
        val rp = point(rgbPeople.single(), rgb.geometry, rgb.timestampNs)
            ?: return clear(Phase.REJECTED, "RGB 框超出来源范围")
        val ep = point(eventPeople.single(), event.geometry, eventNs)
            ?: return clear(Phase.REJECTED, "事件框超出来源范围")
        if ((newRgb && !continuous(rgbPoints.lastOrNull(), rp)) ||
            (newEvent && !continuous(eventPoints.lastOrNull(), ep)))
            return clear(Phase.COLLECTING, "轨迹中断，重新学习")
        if (newRgb) append(rgbPoints, rp)
        if (newEvent) append(eventPoints, ep)
        val rgbTrace = ObjectTrajectory(roi.rgbGeneration, rgbPoints.toList())
        val eventTrace = ObjectTrajectory(roi.eventGeneration, eventPoints.toList())
        val h = hypothesis
        if (h == null) {
            if (lastFitAt < 0 || nowNs - lastFitAt >= 500_000_000) {
                lastFitAt = nowNs
                val result = estimator.estimate(eventTrace, rgbTrace)
                hypothesis = result.hypothesis
                if (hypothesis != null) candidateAt = nowNs
                state = State(if (hypothesis == null) Phase.COLLECTING else Phase.CHECKING,
                    if (hypothesis == null) learningMessage(result.outcome) else "候选对应，等待后续运动验证")
            }
        } else {
            val evidence = estimator.checkContinuation(h, eventTrace, rgbTrace)
            when (evidence.outcome) {
                TrajectoryCorrespondenceEstimator.Continuation.WRONG_SOURCE,
                TrajectoryCorrespondenceEstimator.Continuation.INCONSISTENT ->
                    return clear(Phase.REJECTED, "后续轨迹不一致，已撤销对应")
                TrajectoryCorrespondenceEstimator.Continuation.CONSISTENT -> {
                    if (evidence.lastEventNs!! > lastConfirmedEvent) {
                        lastConfirmedEvent = evidence.lastEventNs
                        confirmedAt = nowNs
                        state = State(Phase.PREDICTED_ASSOCIATION, "单人轨迹对应预测",
                            state.predictedId ?: nextId++)
                    }
                }
                TrajectoryCorrespondenceEstimator.Continuation.NEED_MORE_DATA -> Unit
            }
            if (state.predictedId != null && nowNs - confirmedAt > maxIdleNs)
                return clear(Phase.WAITING, "对应证据未更新，已撤销对应")
            if (state.predictedId == null && nowNs - candidateAt > 5_000_000_000)
                return clear(Phase.REJECTED, "后续对应验证超时，重新学习")
        }
        state = state.copy(rgbSamples = rgbPoints.size, eventSamples = eventPoints.size, hypothesis = hypothesis)
        return state
    }

    private fun clear(phase: Phase, reason: String): State {
        rgbPoints.clear(); eventPoints.clear(); hypothesis = null
        lastFitAt = -1; candidateAt = -1; lastConfirmedEvent = -1; confirmedAt = -1
        state = State(phase, reason)
        return state
    }
    private fun append(points: ArrayDeque<ObjectTrajectory.Point>, point: ObjectTrajectory.Point) {
        points.addLast(point)
        while (points.size > 256 || point.timeNs - points.first().timeNs > 15_000_000_000) points.removeFirst()
    }
    private fun person(d: AlgorithmDetection, model: DetectionClassCompatibility.Model): Boolean =
        d.score.isFinite() && d.score in .3f..1f &&
            DetectionClassCompatibility.category(model, d.classId) == DetectionClassCompatibility.Category.PERSON
    private fun point(d: AlgorithmDetection, geometry: SensorGeometry, time: Long): ObjectTrajectory.Point? {
        val b = d.box
        if (geometry.width <= 0 || geometry.height <= 0 ||
            !listOf(b.x1, b.y1, b.x2, b.y2).all(Float::isFinite) || b.x1 < 0 || b.y1 < 0 ||
            b.x2 <= b.x1 || b.y2 <= b.y1 || b.x2 > geometry.width || b.y2 > geometry.height) return null
        // Bottom centre approximates a ground-contact trajectory; detector truncation can violate it.
        return ObjectTrajectory.Point(time, (b.x1.toDouble() + b.x2) / (2.0 * geometry.width), b.y2.toDouble() / geometry.height)
    }
    private fun continuous(previous: ObjectTrajectory.Point?, next: ObjectTrajectory.Point): Boolean {
        if (previous == null) return true
        val gap = next.timeNs - previous.timeNs
        return gap in 1..maxIdleNs && hypot(next.x - previous.x, next.y - previous.y) <= minOf(.25, .03 + 2.0 * gap / 1e9)
    }
    private fun learningMessage(outcome: TrajectoryCorrespondenceEstimator.Outcome): String = when (outcome) {
        TrajectoryCorrespondenceEstimator.Outcome.INSUFFICIENT_HISTORY -> "正在积累单人运动轨迹"
        TrajectoryCorrespondenceEstimator.Outcome.DEGENERATE_MOTION -> "运动信息不足，需要改变方向和速度"
        TrajectoryCorrespondenceEstimator.Outcome.INCONSISTENT_MOTION -> "两路运动暂不一致，继续观察"
        TrajectoryCorrespondenceEstimator.Outcome.AMBIGUOUS_TIME_SHIFT -> "运动重复，时间对应不明确"
        TrajectoryCorrespondenceEstimator.Outcome.SHIFT_AT_SEARCH_BOUNDARY -> "时间偏移超出当前搜索范围"
        TrajectoryCorrespondenceEstimator.Outcome.HYPOTHESIS -> "候选对应，等待后续运动验证"
    }
}
