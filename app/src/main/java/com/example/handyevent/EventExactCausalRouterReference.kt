package com.example.handyevent

/**
 * Pure-JVM semantic contract for the motion-aware causal utility router.
 *
 * The router deliberately does not call every ego-motion event "noise". A learned, causal
 * front-end supplies three already-quantized scores for each event:
 *
 *  * physical confidence: whether the sensor event is credible;
 *  * motion-explained confidence: whether the event is predictable from past motion state;
 *  * task utility: whether an expensive detector-state update is likely to be useful.
 *
 * Every raw event updates the cheap diagnostic state. Physically accepted events additionally
 * update the trusted shadow state. Only SHALLOW_UPDATE and DEEP_UPDATE consume persistent token
 * budget. The policy is independent of Vulkan submission boundaries and is intended to become
 * the correctness oracle for a future GPU router, not a live CPU inference path.
 */
internal enum class EventExactRouteAction {
    DROP_INVALID,
    CHEAP_SHADOW_UPDATE,
    SHALLOW_UPDATE,
    DEEP_UPDATE
}

internal class EventExactCausalRouterConfig(
    val macrocellCount: Int,
    val tokenCapacityUnits: Long,
    val initialTokenUnits: Long = tokenCapacityUnits,
    val refillUnitsPerSecond: Long,
    val shallowCostUnits: Long = 1L,
    val deepCostUnits: Long = 4L,
    val physicalAcceptThresholdQ16: Int,
    val shallowPriorityThresholdQ16: Int,
    val deepPriorityThresholdQ16: Int,
    val motionNoveltyWeightQ16: Int,
    val refreshAgeUs: Long,
    val refreshBoostQ16: Int
) {
    init {
        require(macrocellCount > 0) { "macrocellCount must be positive" }
        require(tokenCapacityUnits >= 0L) { "tokenCapacityUnits must be non-negative" }
        require(tokenCapacityUnits <= Long.MAX_VALUE / MICROS_PER_SECOND) {
            "tokenCapacityUnits is too large for exact refill arithmetic"
        }
        require(tokenCapacityUnits <= Long.MAX_VALUE / macrocellCount.toLong()) {
            "aggregate macrocell burst capacity overflows Long"
        }
        require(initialTokenUnits in 0L..tokenCapacityUnits) {
            "initialTokenUnits must be inside the bucket capacity"
        }
        require(refillUnitsPerSecond >= 0L) { "refillUnitsPerSecond must be non-negative" }
        require(refillUnitsPerSecond <= Long.MAX_VALUE / macrocellCount.toLong()) {
            "aggregate macrocell refill rate overflows Long"
        }
        require(shallowCostUnits > 0L) { "shallowCostUnits must be positive" }
        require(deepCostUnits >= shallowCostUnits) {
            "deepCostUnits must be at least shallowCostUnits"
        }
        require(shallowCostUnits <= tokenCapacityUnits || tokenCapacityUnits == 0L) {
            "shallowCostUnits exceeds the bucket capacity"
        }
        require(deepCostUnits <= tokenCapacityUnits || tokenCapacityUnits == 0L) {
            "deepCostUnits exceeds the bucket capacity"
        }
        require(physicalAcceptThresholdQ16 in 0..SCORE_ONE)
        require(shallowPriorityThresholdQ16 in 0..SCORE_ONE)
        require(deepPriorityThresholdQ16 in shallowPriorityThresholdQ16..SCORE_ONE)
        require(motionNoveltyWeightQ16 in 0..SCORE_ONE)
        require(refreshAgeUs > 0L) { "refreshAgeUs must be positive" }
        require(refreshBoostQ16 in 0..SCORE_ONE)
    }

    /**
     * The total device budget is statically partitioned into independent macrocell buckets.
     * This gives a hard full-frame bound without a shared token dependency that would serialize
     * otherwise independent macrocells on GPU.
     */
    val aggregateBurstCapacityUnits: Long
        get() = tokenCapacityUnits * macrocellCount.toLong()

    val aggregateRefillUnitsPerSecond: Long
        get() = refillUnitsPerSecond * macrocellCount.toLong()

    companion object {
        const val SCORE_ONE = 65_535
        internal const val MICROS_PER_SECOND = 1_000_000L

        /** Quantizes a learned probability/utility before any decision-critical comparison. */
        fun scoreQ16(value: Float): Int {
            require(value.isFinite() && value in 0f..1f) { "score must be finite and in [0, 1]" }
            return (value * SCORE_ONE.toFloat()).toInt().coerceIn(0, SCORE_ONE)
        }
    }
}

/** Scores must have been computed from event i and state available strictly before event i. */
internal data class EventExactCausalRouterInput(
    val sequenceId: Long,
    /** Budget owner; one admitted event may later fan out to several affine stateIds. */
    val ownerMacrocellId: Int,
    val timestampUs: Long,
    /** Latest historical event visible to the scorer; must be strictly before [sequenceId]. */
    val historyValidThroughSequenceId: Long,
    val physicalConfidenceQ16: Int,
    val motionExplainedQ16: Int,
    val taskUtilityQ16: Int
)

internal data class EventExactCausalRouterDecision(
    val sequenceId: Long,
    val ownerMacrocellId: Int,
    val timestampUs: Long,
    val physicalAccepted: Boolean,
    val motionNoveltyQ16: Int,
    val refreshBoostApplied: Boolean,
    val priorityQ16: Int,
    val desiredAction: EventExactRouteAction,
    val action: EventExactRouteAction,
    val tokensBeforeUnits: Long,
    val tokensAfterUnits: Long,
    /** True when the token budget forced a shallower action than the causal policy requested. */
    val budgetDowngraded: Boolean
)

/** Counters required to distinguish semantic routing from budget pressure in device telemetry. */
internal data class EventExactCausalRouterCounts(
    val rawEvents: Long,
    val invalidDropped: Long,
    val shadowOnly: Long,
    val shallowUpdates: Long,
    val deepUpdates: Long,
    val budgetDowngraded: Long
) {
    val physicallyAccepted: Long
        get() = shadowOnly + shallowUpdates + deepUpdates
}

/**
 * Persistent per-macrocell routing state. Token, fractional refill credit, timestamp surfaces and
 * sequence metadata all survive microbatch boundaries.
 */
internal class EventExactCausalRouterSnapshot private constructor(
    val macrocellCount: Int,
    internal val tokensStorage: LongArray,
    internal val refillRemainderStorage: LongArray,
    internal val lastRefillTimestampStorage: LongArray,
    internal val refillSeenStorage: BooleanArray,
    internal val rawEventCountStorage: LongArray,
    internal val lastRawTimestampStorage: LongArray,
    internal val rawSeenStorage: BooleanArray,
    internal val trustedEventCountStorage: LongArray,
    internal val lastTrustedTimestampStorage: LongArray,
    internal val trustedSeenStorage: BooleanArray,
    internal val lastExpensiveTimestampStorage: LongArray,
    internal val expensiveSeenStorage: BooleanArray,
    /** [lastSequenceId] and [lastGlobalTimestampUs] are valid only after the first raw event. */
    val streamSeen: Boolean,
    val lastSequenceId: Long,
    val lastGlobalTimestampUs: Long
) {
    fun tokensUnits(macrocellId: Int): Long = tokensStorage[checked(macrocellId)]

    fun refillRemainder(macrocellId: Int): Long =
        refillRemainderStorage[checked(macrocellId)]

    fun rawEventCount(macrocellId: Int): Long = rawEventCountStorage[checked(macrocellId)]

    fun trustedEventCount(macrocellId: Int): Long =
        trustedEventCountStorage[checked(macrocellId)]

    fun lastRawTimestampUs(macrocellId: Int): Long? {
        val index = checked(macrocellId)
        return if (rawSeenStorage[index]) lastRawTimestampStorage[index] else null
    }

    fun lastTrustedTimestampUs(macrocellId: Int): Long? {
        val index = checked(macrocellId)
        return if (trustedSeenStorage[index]) lastTrustedTimestampStorage[index] else null
    }

    fun lastExpensiveTimestampUs(macrocellId: Int): Long? {
        val index = checked(macrocellId)
        return if (expensiveSeenStorage[index]) lastExpensiveTimestampStorage[index] else null
    }

    private fun checked(macrocellId: Int): Int {
        require(macrocellId in 0 until macrocellCount) { "macrocellId is outside the snapshot" }
        return macrocellId
    }

    companion object {
        fun initial(config: EventExactCausalRouterConfig): EventExactCausalRouterSnapshot =
            EventExactCausalRouterSnapshot(
                macrocellCount = config.macrocellCount,
                tokensStorage = LongArray(config.macrocellCount) { config.initialTokenUnits },
                refillRemainderStorage = LongArray(config.macrocellCount),
                lastRefillTimestampStorage = LongArray(config.macrocellCount),
                refillSeenStorage = BooleanArray(config.macrocellCount),
                rawEventCountStorage = LongArray(config.macrocellCount),
                lastRawTimestampStorage = LongArray(config.macrocellCount),
                rawSeenStorage = BooleanArray(config.macrocellCount),
                trustedEventCountStorage = LongArray(config.macrocellCount),
                lastTrustedTimestampStorage = LongArray(config.macrocellCount),
                trustedSeenStorage = BooleanArray(config.macrocellCount),
                lastExpensiveTimestampStorage = LongArray(config.macrocellCount),
                expensiveSeenStorage = BooleanArray(config.macrocellCount),
                streamSeen = false,
                lastSequenceId = -1L,
                lastGlobalTimestampUs = 0L
            )

        internal fun fromMutable(
            mutable: MutableRouterState,
            streamSeen: Boolean,
            lastSequenceId: Long,
            lastGlobalTimestampUs: Long
        ): EventExactCausalRouterSnapshot = EventExactCausalRouterSnapshot(
            macrocellCount = mutable.macrocellCount,
            tokensStorage = mutable.tokens.copyOf(),
            refillRemainderStorage = mutable.refillRemainders.copyOf(),
            lastRefillTimestampStorage = mutable.lastRefillTimestamps.copyOf(),
            refillSeenStorage = mutable.refillSeen.copyOf(),
            rawEventCountStorage = mutable.rawEventCounts.copyOf(),
            lastRawTimestampStorage = mutable.lastRawTimestamps.copyOf(),
            rawSeenStorage = mutable.rawSeen.copyOf(),
            trustedEventCountStorage = mutable.trustedEventCounts.copyOf(),
            lastTrustedTimestampStorage = mutable.lastTrustedTimestamps.copyOf(),
            trustedSeenStorage = mutable.trustedSeen.copyOf(),
            lastExpensiveTimestampStorage = mutable.lastExpensiveTimestamps.copyOf(),
            expensiveSeenStorage = mutable.expensiveSeen.copyOf(),
            streamSeen = streamSeen,
            lastSequenceId = lastSequenceId,
            lastGlobalTimestampUs = lastGlobalTimestampUs
        )
    }
}

internal data class EventExactCausalRouterTrace(
    val finalSnapshot: EventExactCausalRouterSnapshot,
    /** Decisions are returned in raw source-event order, including explicit invalid/no-op events. */
    val decisions: List<EventExactCausalRouterDecision>
) {
    val consumedCostUnits: Long
        get() = decisions.sumOf { it.tokensBeforeUnits - it.tokensAfterUnits }

    val counts: EventExactCausalRouterCounts
        get() {
            var invalidDropped = 0L
            var shadowOnly = 0L
            var shallowUpdates = 0L
            var deepUpdates = 0L
            var budgetDowngraded = 0L
            for (decision in decisions) {
                when (decision.action) {
                    EventExactRouteAction.DROP_INVALID -> invalidDropped++
                    EventExactRouteAction.CHEAP_SHADOW_UPDATE -> shadowOnly++
                    EventExactRouteAction.SHALLOW_UPDATE -> shallowUpdates++
                    EventExactRouteAction.DEEP_UPDATE -> deepUpdates++
                }
                if (decision.budgetDowngraded) budgetDowngraded++
            }
            return EventExactCausalRouterCounts(
                rawEvents = decisions.size.toLong(),
                invalidDropped = invalidDropped,
                shadowOnly = shadowOnly,
                shallowUpdates = shallowUpdates,
                deepUpdates = deepUpdates,
                budgetDowngraded = budgetDowngraded
            )
        }
}

/** Strict serial and stable per-macrocell reference executions of the same causal policy. */
internal object EventExactCausalRouterReference {
    fun executeSerial(
        config: EventExactCausalRouterConfig,
        initial: EventExactCausalRouterSnapshot,
        events: List<EventExactCausalRouterInput>
    ): EventExactCausalRouterTrace {
        validateRun(config, initial, events)
        val mutable = MutableRouterState(initial)
        val decisions = events.map { event -> processEvent(config, mutable, event) }
        return trace(initial, mutable, events, decisions)
    }

    /**
     * Executes independent macrocells separately while preserving source order within each cell,
     * then scatters decisions back to source order. It is exactly equivalent to [executeSerial]
     * because no bucket or shadow state is shared between macrocells.
     */
    fun executeSegmented(
        config: EventExactCausalRouterConfig,
        initial: EventExactCausalRouterSnapshot,
        events: List<EventExactCausalRouterInput>
    ): EventExactCausalRouterTrace {
        validateRun(config, initial, events)
        val indicesByMacrocell = Array(config.macrocellCount) { ArrayList<Int>() }
        for (index in events.indices) {
            indicesByMacrocell[events[index].ownerMacrocellId] += index
        }

        val mutable = MutableRouterState(initial)
        val decisions = arrayOfNulls<EventExactCausalRouterDecision>(events.size)
        for (indices in indicesByMacrocell) {
            for (eventIndex in indices) {
                decisions[eventIndex] = processEvent(config, mutable, events[eventIndex])
            }
        }
        return trace(initial, mutable, events, decisions.map { it!! })
    }

    private fun trace(
        initial: EventExactCausalRouterSnapshot,
        mutable: MutableRouterState,
        events: List<EventExactCausalRouterInput>,
        decisions: List<EventExactCausalRouterDecision>
    ): EventExactCausalRouterTrace {
        val lastSequence = events.lastOrNull()?.sequenceId ?: initial.lastSequenceId
        val lastTimestamp = events.lastOrNull()?.timestampUs ?: initial.lastGlobalTimestampUs
        return EventExactCausalRouterTrace(
            finalSnapshot = EventExactCausalRouterSnapshot.fromMutable(
                mutable,
                streamSeen = initial.streamSeen || events.isNotEmpty(),
                lastSequenceId = lastSequence,
                lastGlobalTimestampUs = lastTimestamp
            ),
            decisions = decisions
        )
    }

    private fun processEvent(
        config: EventExactCausalRouterConfig,
        mutable: MutableRouterState,
        event: EventExactCausalRouterInput
    ): EventExactCausalRouterDecision {
        val cell = event.ownerMacrocellId
        refill(config, mutable, cell, event.timestampUs)
        mutable.rawEventCounts[cell]++
        mutable.lastRawTimestamps[cell] = event.timestampUs
        mutable.rawSeen[cell] = true

        val tokensBefore = mutable.tokens[cell]
        val physicalAccepted = event.physicalConfidenceQ16 >=
            config.physicalAcceptThresholdQ16
        if (!physicalAccepted) {
            return EventExactCausalRouterDecision(
                sequenceId = event.sequenceId,
                ownerMacrocellId = cell,
                timestampUs = event.timestampUs,
                physicalAccepted = false,
                motionNoveltyQ16 = EventExactCausalRouterConfig.SCORE_ONE -
                    event.motionExplainedQ16,
                refreshBoostApplied = false,
                priorityQ16 = 0,
                desiredAction = EventExactRouteAction.DROP_INVALID,
                action = EventExactRouteAction.DROP_INVALID,
                tokensBeforeUnits = tokensBefore,
                tokensAfterUnits = tokensBefore,
                budgetDowngraded = false
            )
        }

        mutable.trustedEventCounts[cell]++
        mutable.lastTrustedTimestamps[cell] = event.timestampUs
        mutable.trustedSeen[cell] = true

        val motionNovelty = EventExactCausalRouterConfig.SCORE_ONE - event.motionExplainedQ16
        val noveltyContribution = (
            motionNovelty.toLong() * config.motionNoveltyWeightQ16.toLong() +
                EventExactCausalRouterConfig.SCORE_ONE / 2L
            ) / EventExactCausalRouterConfig.SCORE_ONE
        val refreshBoostApplied = !mutable.expensiveSeen[cell] ||
            event.timestampUs - mutable.lastExpensiveTimestamps[cell] >= config.refreshAgeUs
        val refreshContribution = if (refreshBoostApplied) config.refreshBoostQ16 else 0
        val priority = (
            event.taskUtilityQ16.toLong() + noveltyContribution + refreshContribution
            ).coerceAtMost(EventExactCausalRouterConfig.SCORE_ONE.toLong()).toInt()
        val desired = when {
            priority >= config.deepPriorityThresholdQ16 -> EventExactRouteAction.DEEP_UPDATE
            priority >= config.shallowPriorityThresholdQ16 -> EventExactRouteAction.SHALLOW_UPDATE
            else -> EventExactRouteAction.CHEAP_SHADOW_UPDATE
        }
        val action = affordableAction(config, desired, tokensBefore)
        val cost = when (action) {
            EventExactRouteAction.SHALLOW_UPDATE -> config.shallowCostUnits
            EventExactRouteAction.DEEP_UPDATE -> config.deepCostUnits
            else -> 0L
        }
        mutable.tokens[cell] -= cost
        if (cost > 0L) {
            mutable.lastExpensiveTimestamps[cell] = event.timestampUs
            mutable.expensiveSeen[cell] = true
        }
        return EventExactCausalRouterDecision(
            sequenceId = event.sequenceId,
            ownerMacrocellId = cell,
            timestampUs = event.timestampUs,
            physicalAccepted = true,
            motionNoveltyQ16 = motionNovelty,
            refreshBoostApplied = refreshBoostApplied,
            priorityQ16 = priority,
            desiredAction = desired,
            action = action,
            tokensBeforeUnits = tokensBefore,
            tokensAfterUnits = mutable.tokens[cell],
            budgetDowngraded = action.depth < desired.depth
        )
    }

    private fun affordableAction(
        config: EventExactCausalRouterConfig,
        desired: EventExactRouteAction,
        tokens: Long
    ): EventExactRouteAction = when (desired) {
        EventExactRouteAction.DEEP_UPDATE -> when {
            tokens >= config.deepCostUnits -> EventExactRouteAction.DEEP_UPDATE
            tokens >= config.shallowCostUnits -> EventExactRouteAction.SHALLOW_UPDATE
            else -> EventExactRouteAction.CHEAP_SHADOW_UPDATE
        }
        EventExactRouteAction.SHALLOW_UPDATE -> {
            if (tokens >= config.shallowCostUnits) {
                EventExactRouteAction.SHALLOW_UPDATE
            } else {
                EventExactRouteAction.CHEAP_SHADOW_UPDATE
            }
        }
        else -> desired
    }

    /**
     * Exact integer refill. Fractional token credit is retained below capacity and discarded on
     * saturation, matching a continuous bucket with a hard capacity while avoiding float drift.
     */
    private fun refill(
        config: EventExactCausalRouterConfig,
        mutable: MutableRouterState,
        cell: Int,
        timestampUs: Long
    ) {
        if (!mutable.refillSeen[cell]) {
            // The raw timestamp may be an arbitrary unwrapped sensor epoch. The first event starts
            // this bucket's clock but must not mint token from that absolute value.
            mutable.refillSeen[cell] = true
            mutable.lastRefillTimestamps[cell] = timestampUs
            return
        }
        val previousTimestamp = mutable.lastRefillTimestamps[cell]
        require(timestampUs >= previousTimestamp) { "macrocell $cell timestamp moved backwards" }
        val elapsedUs = timestampUs - previousTimestamp
        mutable.lastRefillTimestamps[cell] = timestampUs
        if (elapsedUs == 0L || config.refillUnitsPerSecond == 0L) return

        val capacity = config.tokenCapacityUnits
        val current = mutable.tokens[cell]
        if (current >= capacity) {
            mutable.tokens[cell] = capacity
            mutable.refillRemainders[cell] = 0L
            return
        }

        val remainder = mutable.refillRemainders[cell]
        val deficit = capacity - current
        val neededNumerator = deficit * EventExactCausalRouterConfig.MICROS_PER_SECOND -
            remainder
        val elapsedToFill = 1L +
            (neededNumerator - 1L) / config.refillUnitsPerSecond
        if (elapsedUs >= elapsedToFill) {
            mutable.tokens[cell] = capacity
            mutable.refillRemainders[cell] = 0L
            return
        }

        // Because elapsedUs < ceil(neededNumerator / rate), this product is strictly below the
        // bounded needed numerator and cannot overflow Long.
        val numerator = elapsedUs * config.refillUnitsPerSecond + remainder
        mutable.tokens[cell] = current +
            numerator / EventExactCausalRouterConfig.MICROS_PER_SECOND
        mutable.refillRemainders[cell] =
            numerator % EventExactCausalRouterConfig.MICROS_PER_SECOND
    }

    private fun validateRun(
        config: EventExactCausalRouterConfig,
        initial: EventExactCausalRouterSnapshot,
        events: List<EventExactCausalRouterInput>
    ) {
        require(initial.macrocellCount == config.macrocellCount) {
            "initial router snapshot shape does not match the configuration"
        }
        var previousSequence = if (initial.streamSeen) initial.lastSequenceId else -1L
        var previousTimestamp = if (initial.streamSeen) initial.lastGlobalTimestampUs else 0L
        for (event in events) {
            require(event.sequenceId >= 0L) { "sequenceId must be non-negative" }
            require(event.sequenceId > previousSequence) {
                "sequenceId must be strictly increasing across the complete stream"
            }
            require(event.timestampUs >= previousTimestamp) {
                "timestamps must be non-decreasing across the complete stream"
            }
            require(event.ownerMacrocellId in 0 until config.macrocellCount) {
                "ownerMacrocellId is outside the configuration"
            }
            require(event.timestampUs >= 0L) { "timestampUs must be non-negative" }
            require(
                !initial.refillSeenStorage[event.ownerMacrocellId] ||
                    event.timestampUs >=
                    initial.lastRefillTimestampStorage[event.ownerMacrocellId]
            ) {
                "event predates the macrocell's persistent router state"
            }
            require(event.historyValidThroughSequenceId in -1L until event.sequenceId) {
                "router scores use current or future event history"
            }
            require(event.physicalConfidenceQ16 in 0..EventExactCausalRouterConfig.SCORE_ONE)
            require(event.motionExplainedQ16 in 0..EventExactCausalRouterConfig.SCORE_ONE)
            require(event.taskUtilityQ16 in 0..EventExactCausalRouterConfig.SCORE_ONE)
            previousSequence = event.sequenceId
            previousTimestamp = event.timestampUs
        }
    }

    private val EventExactRouteAction.depth: Int
        get() = when (this) {
            EventExactRouteAction.DROP_INVALID -> 0
            EventExactRouteAction.CHEAP_SHADOW_UPDATE -> 1
            EventExactRouteAction.SHALLOW_UPDATE -> 2
            EventExactRouteAction.DEEP_UPDATE -> 3
        }
}

/** Mutable copy used only inside one reference execution. */
internal class MutableRouterState(snapshot: EventExactCausalRouterSnapshot) {
    val macrocellCount = snapshot.macrocellCount
    val tokens = snapshot.tokensStorage.copyOf()
    val refillRemainders = snapshot.refillRemainderStorage.copyOf()
    val lastRefillTimestamps = snapshot.lastRefillTimestampStorage.copyOf()
    val refillSeen = snapshot.refillSeenStorage.copyOf()
    val rawEventCounts = snapshot.rawEventCountStorage.copyOf()
    val lastRawTimestamps = snapshot.lastRawTimestampStorage.copyOf()
    val rawSeen = snapshot.rawSeenStorage.copyOf()
    val trustedEventCounts = snapshot.trustedEventCountStorage.copyOf()
    val lastTrustedTimestamps = snapshot.lastTrustedTimestampStorage.copyOf()
    val trustedSeen = snapshot.trustedSeenStorage.copyOf()
    val lastExpensiveTimestamps = snapshot.lastExpensiveTimestampStorage.copyOf()
    val expensiveSeen = snapshot.expensiveSeenStorage.copyOf()
}
