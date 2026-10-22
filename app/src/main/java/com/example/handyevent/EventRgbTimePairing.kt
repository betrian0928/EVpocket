package com.example.handyevent

/** Sensor-time extent and the event-clock instant to which the RGB image should correspond.
 * The reference is explicit: the pinned DSEC example uses window START, not its last event.
 * Timestamps must already be unwrapped within the indicated event stream generation.
 */
internal data class EventWindowTime(
    val streamGeneration: Long,
    val startUs: Long,
    val endUs: Long,
    val referenceUs: Long,
) {
    init {
        require(streamGeneration > 0L && startUs >= 0L && endUs >= startUs)
        require(referenceUs in startUs..endUs)
    }
}

/**
 * Caller-supplied, measured event-clock -> phone REALTIME relation, with a bounded lifetime.
 * This class does not estimate synchronization from USB arrival or torch command time.
 * [evidenceId] identifies the measurement or replay timestamp provenance; it is not a claim
 * that arbitrary caller-provided values have been independently validated.
 *
 * phoneNs = phoneAnchorNs + round((eventUs - eventAnchorUs) * rateNumerator / rateDenominator)
 * A nominal microsecond clock has rate 1000/1. 1000001/1000 describes +1 ppm.
 * [measurementErrorNs] must bound the mapping error throughout the complete validity interval,
 * including drift. One extra nanosecond covers rational-rate rounding when needed.
 */
internal data class EventRgbClockRelation(
    val eventGeneration: Long,
    val rgbGeneration: Long,
    val eventAnchorUs: Long,
    val phoneAnchorNs: Long,
    val validFromEventUs: Long,
    val validUntilEventUs: Long,
    val measurementErrorNs: Long,
    val evidenceId: String,
    val rateNumerator: Long = 1000L,
    val rateDenominator: Long = 1L,
) {
    val totalErrorNs: Long

    init {
        require(eventGeneration > 0 && rgbGeneration > 0)
        require(eventAnchorUs >= 0 && phoneAnchorNs >= 0)
        require(validFromEventUs >= 0 && validUntilEventUs >= validFromEventUs)
        require(eventAnchorUs in validFromEventUs..validUntilEventUs)
        require(measurementErrorNs >= 0 && evidenceId.isNotBlank())
        require(rateNumerator > 0 && rateDenominator > 0)
        totalErrorNs = Math.addExact(measurementErrorNs,
            if (rateNumerator % rateDenominator == 0L) 0L else 1L)
    }

    /** Null means out of validity range, numeric overflow, or a negative mapped phone time. */
    fun toPhoneNs(eventUs: Long): Long? {
        if (eventUs !in validFromEventUs..validUntilEventUs) return null
        return try {
            val product = Math.multiplyExact(Math.subtractExact(eventUs, eventAnchorUs), rateNumerator)
            var delta = product / rateDenominator
            val remainder = product % rateDenominator
            val magnitude = if (remainder < 0) -remainder else remainder
            if (magnitude >= rateDenominator / 2 + rateDenominator % 2 && remainder != 0L) {
                delta = Math.addExact(delta, if (remainder < 0) -1L else 1L)
            }
            Math.addExact(phoneAnchorNs, delta).takeIf { it >= 0L }
        } catch (_: ArithmeticException) { null }
    }
}

/** Bounded temporal selection only; a match implies no shared image plane or object identity. */
internal class EventRgbTimePairing(
    private val maxFrames: Int = 8,
    private val maxBytes: Long = 16L * 1024 * 1024,
    private val maxFrameAgeNs: Long = 250_000_000L,
    private val maxSkewNs: Long = 20_000_000L,
) {
    enum class Admission { ACCEPTED, WRONG_GENERATION, UNKNOWN_CLOCK, INVALID_TIME, OUT_OF_ORDER, TOO_LARGE }
    enum class Unpaired { WRONG_GENERATION, NO_CLOCK_RELATION, OUTSIDE_CLOCK_VALIDITY,
        CLOCK_OVERFLOW, CLOCK_UNCERTAIN, NO_FRESH_FRAME, EXCESSIVE_SKEW }
    class Match internal constructor(
        val frame: OwnedRgbFrame,
        val eventWindow: EventWindowTime,
        val targetPhoneNs: Long,
        val skewNs: Long,
        val worstCaseSkewNs: Long,
        val evidenceId: String,
        internal val revision: Long,
        internal val owner: Any,
    )
    data class Selection(val match: Match? = null, val unpaired: Unpaired? = null)

    init { require(maxFrames > 0 && maxBytes > 0 && maxFrameAgeNs >= 0 && maxSkewNs >= 0) }
    private val owner = Any()
    private val frames = ArrayDeque<OwnedRgbFrame>()
    private var bytes = 0L
    private var eventGeneration = 0L
    private var rgbGeneration = 0L
    private var revision = 0L
    private var lastTimestampNs = -1L
    private var relation: EventRgbClockRelation? = null

    /** Called by the stream owner on either camera reconnect/reset; old in-flight matches expire. */
    @Synchronized
    fun reset(eventGeneration: Long, rgbGeneration: Long) {
        require(eventGeneration > 0 && rgbGeneration > 0)
        this.eventGeneration = eventGeneration
        this.rgbGeneration = rgbGeneration
        relation = null
        revision++
        frames.clear()
        bytes = 0
        lastTimestampNs = -1L
    }

    /** Null withdraws a previous measurement; updating it invalidates already selected results. */
    @Synchronized
    fun setClockRelation(value: EventRgbClockRelation?) {
        require(value == null || (value.eventGeneration == eventGeneration && value.rgbGeneration == rgbGeneration))
        relation = value
        revision++
    }

    /** Zero copy: OwnedRgbFrame is immutable; overflow evicts oldest buffered frames. */
    @Synchronized
    fun offer(frame: OwnedRgbFrame): Admission {
        if (rgbGeneration == 0L || frame.streamGeneration != rgbGeneration) return Admission.WRONG_GENERATION
        if (frame.timestampSource != RgbTimestampSource.REALTIME) return Admission.UNKNOWN_CLOCK
        if (frame.timestampNs < 0L) return Admission.INVALID_TIME
        if (frame.timestampNs <= lastTimestampNs) return Admission.OUT_OF_ORDER
        val size = frame.width.toLong() * frame.height * 3
        if (size > maxBytes) return Admission.TOO_LARGE
        while (frames.isNotEmpty() && (frames.size >= maxFrames || bytes > maxBytes - size)) removeFirst()
        frames.addLast(frame)
        bytes += size
        lastTimestampNs = frame.timestampNs
        return Admission.ACCEPTED
    }

    /** Select nearest currently available exposure to the explicit reference. Earlier wins ties.
     * Frames may be reused across event windows. The caller decides when enough look-ahead has
     * arrived; NO_FRESH_FRAME/EXCESSIVE_SKEW may be retried with a bounded waiting deadline.
     * [nowRealtimeNs] is required, so queued work cannot silently consume a stale camera image.
     */
    @Synchronized
    fun select(window: EventWindowTime, nowRealtimeNs: Long): Selection {
        require(nowRealtimeNs >= 0L)
        if (eventGeneration == 0L || window.streamGeneration != eventGeneration)
            return Selection(unpaired = Unpaired.WRONG_GENERATION)
        val clock = relation ?: return Selection(unpaired = Unpaired.NO_CLOCK_RELATION)
        if (window.startUs < clock.validFromEventUs || window.endUs > clock.validUntilEventUs)
            return Selection(unpaired = Unpaired.OUTSIDE_CLOCK_VALIDITY)
        val target = clock.toPhoneNs(window.referenceUs)
            ?: return Selection(unpaired = Unpaired.CLOCK_OVERFLOW)
        if (clock.totalErrorNs > maxSkewNs) return Selection(unpaired = Unpaired.CLOCK_UNCERTAIN)
        val oldest = (nowRealtimeNs - maxFrameAgeNs).coerceAtLeast(0L)
        while (frames.isNotEmpty() && frames.first().timestampNs < oldest) removeFirst()
        var best: OwnedRgbFrame? = null
        var distance = Long.MAX_VALUE
        for (frame in frames) {
            if (frame.timestampNs > nowRealtimeNs) continue
            val d = if (frame.timestampNs >= target) frame.timestampNs - target else target - frame.timestampNs
            if (best == null || d < distance) { best = frame; distance = d }
        }
        val frame = best ?: return Selection(unpaired = Unpaired.NO_FRESH_FRAME)
        if (distance > maxSkewNs - clock.totalErrorNs)
            return Selection(unpaired = Unpaired.EXCESSIVE_SKEW)
        return Selection(match = Match(frame, window, target, distance,
            distance + clock.totalErrorNs, clock.evidenceId, revision, owner))
    }

    /** Check immediately before publishing asynchronous inference; reset/clock updates cancel it. */
    @Synchronized
    fun isCurrent(match: Match): Boolean = match.owner === owner && match.revision == revision

    /** A still-current generation is insufficient if inference missed the result-age deadline. */
    @Synchronized
    fun canPublish(match: Match, nowRealtimeNs: Long, maxResultAgeNs: Long): Boolean {
        require(nowRealtimeNs >= 0L && maxResultAgeNs >= 0L)
        return isCurrent(match) && nowRealtimeNs >= match.frame.timestampNs &&
            nowRealtimeNs - match.frame.timestampNs <= maxResultAgeNs
    }

    @Synchronized
    fun retainedBytes(): Long = bytes

    private fun removeFirst() {
        val frame = frames.removeFirst()
        bytes -= frame.width.toLong() * frame.height * 3
    }
}
