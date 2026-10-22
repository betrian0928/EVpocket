package com.example.handyevent

/** Source-time phase used by the schema-v4 SSLA-lite benchmark. */
internal enum class SslaLiteBenchmarkPhase {
    STREAM_START,
    SETTLING,
    STEADY_STATE
}

/** Which latency phase an instrumentation run is required to pass. */
internal enum class SslaLiteRequiredGate(val wireName: String) {
    STREAM_START("stream-start"),
    STEADY_STATE("steady-state"),
    BOTH("both");

    companion object {
        fun parse(value: String): SslaLiteRequiredGate =
            entries.firstOrNull { it.wireName == value.trim().lowercase() }
                ?: throw IllegalArgumentException(
                    "requiredGate must be one of: ${entries.joinToString { it.wireName }}"
                )
    }
}

/**
 * Pure benchmark timing contract shared by device instrumentation and JVM tests.
 *
 * The three phases are continuous: state, queues, and integrity counters are never reset at the
 * boundaries. Phase attribution is based on source time so a delayed stream-start event cannot be
 * reclassified as a fast steady-state completion. Queue capacity is derived from time rather
 * than packet count so different micro-batch periods receive the same buffering interval.
 */
internal data class SslaLiteBenchmarkProtocol(
    val microBatchUs: Long,
    val deadlineUs: Long,
    val streamStartSeconds: Long,
    val settlingSeconds: Long,
    val measurementSeconds: Long,
    val queueBufferUs: Long
) {
    val streamStartUs: Long = Math.multiplyExact(streamStartSeconds, MICROS_PER_SECOND)
    val settlingUs: Long = Math.multiplyExact(settlingSeconds, MICROS_PER_SECOND)
    val steadyStateStartUs: Long = Math.addExact(streamStartUs, settlingUs)
    val measurementUs: Long = Math.multiplyExact(measurementSeconds, MICROS_PER_SECOND)
    val totalDurationUs: Long = Math.addExact(steadyStateStartUs, measurementUs)
    val streamStartPacketCount: Long = streamStartUs / microBatchUs
    val settlingPacketCount: Long = settlingUs / microBatchUs
    val steadyStateStartPacket: Long = Math.addExact(
        streamStartPacketCount,
        settlingPacketCount
    )
    val measurementPacketCount: Long = measurementUs / microBatchUs
    val totalPacketCount: Long = Math.addExact(steadyStateStartPacket, measurementPacketCount)
    val queueCapacityPackets: Int = Math.toIntExact(ceilDiv(queueBufferUs, microBatchUs))
    val effectiveQueueBufferUs: Long = Math.multiplyExact(
        queueCapacityPackets.toLong(),
        microBatchUs
    )

    init {
        require(microBatchUs in 100L..100_000L) {
            "microBatchUs must be in 100..100000"
        }
        require(deadlineUs in 100L..100_000L) {
            "deadlineUs must be in 100..100000"
        }
        require(streamStartSeconds in 1L..60L) {
            "streamStartSeconds must be in 1..60"
        }
        require(settlingSeconds in 0L..300L) {
            "settlingSeconds must be in 0..300"
        }
        require(measurementSeconds in 1L..1_800L) {
            "measurementSeconds must be in 1..1800"
        }
        require(streamStartSeconds + settlingSeconds + measurementSeconds <= 1_800L) {
            "streamStartSeconds + settlingSeconds + measurementSeconds must not exceed 1800"
        }
        require(streamStartUs % microBatchUs == 0L) {
            "stream-start phase must contain an integer number of micro-batches"
        }
        require(settlingUs % microBatchUs == 0L) {
            "settling phase must contain an integer number of micro-batches"
        }
        require(measurementUs % microBatchUs == 0L) {
            "steady-state phase must contain an integer number of micro-batches"
        }
        require(queueBufferUs > 0L) { "queueBufferUs must be positive" }
        require(queueCapacityPackets in 1..MAX_QUEUE_CAPACITY_PACKETS) {
            "queueBufferUs resolves to $queueCapacityPackets packets; expected 1..$MAX_QUEUE_CAPACITY_PACKETS"
        }
    }

    fun phaseForPacketIndex(packetIndex: Long): SslaLiteBenchmarkPhase {
        require(packetIndex in 0L until totalPacketCount) {
            "packetIndex must be in 0 until $totalPacketCount"
        }
        return when {
            packetIndex < streamStartPacketCount -> SslaLiteBenchmarkPhase.STREAM_START
            packetIndex < steadyStateStartPacket -> SslaLiteBenchmarkPhase.SETTLING
            else -> SslaLiteBenchmarkPhase.STEADY_STATE
        }
    }

    fun phaseForSourceTimestampUs(timestampUs: Long): SslaLiteBenchmarkPhase {
        require(timestampUs >= 0L) { "source timestamp must be non-negative" }
        return when {
            timestampUs < streamStartUs -> SslaLiteBenchmarkPhase.STREAM_START
            timestampUs < steadyStateStartUs -> SslaLiteBenchmarkPhase.SETTLING
            else -> SslaLiteBenchmarkPhase.STEADY_STATE
        }
    }

    companion object {
        const val MAX_QUEUE_CAPACITY_PACKETS = 4_096
        private const val MICROS_PER_SECOND = 1_000_000L

        private fun ceilDiv(numerator: Long, denominator: Long): Long =
            1L + (numerator - 1L) / denominator
    }
}

internal data class SslaLitePhaseGateInput(
    val evaluated: Boolean,
    val hostSamples: Long,
    val hostP95Nanos: Long,
    val localHeadSamples: Long,
    val localHeadP95Nanos: Long,
    val expectedEvents: Long,
    val inputEvents: Long,
    val acceptedEvents: Long,
    val processedEvents: Long,
    val expectedBatches: Long,
    val scheduledBatches: Long,
    val overflowEvents: Long,
    val overflowBatches: Long,
    val failedDispatches: Long,
    val schedulerBacklogTrendWithinBound: Boolean,
    val arrivalQueueTrendWithinBound: Boolean,
    val requireTrendChecks: Boolean
)

internal data class SslaLitePhaseGate(
    val evaluated: Boolean,
    val hostP95WithinDeadline: Boolean,
    val localHeadP95Within15Ms: Boolean,
    val exactEventProduction: Boolean,
    val exactBatchProduction: Boolean,
    val allProducedEventsProcessed: Boolean,
    val zeroOverflowOrDispatchFailure: Boolean,
    val schedulerBacklogTrendWithinBound: Boolean,
    val arrivalQueueTrendWithinBound: Boolean,
    val passed: Boolean
)

internal fun evaluateSslaLitePhaseGate(
    input: SslaLitePhaseGateInput,
    deadlineUs: Long
): SslaLitePhaseGate {
    require(deadlineUs > 0L)
    val hostPass = input.hostSamples > 0L &&
        input.hostP95Nanos <= Math.multiplyExact(deadlineUs, NANOS_PER_MICROSECOND)
    val localHeadPass = input.localHeadSamples > 0L &&
        input.localHeadP95Nanos <= LOCAL_HEAD_P95_LIMIT_NANOS
    val exactEvents = input.inputEvents == input.expectedEvents
    val exactBatches = input.scheduledBatches == input.expectedBatches
    val allProcessed = input.acceptedEvents == input.inputEvents &&
        input.processedEvents == input.inputEvents
    val zeroLoss = input.overflowEvents == 0L &&
        input.overflowBatches == 0L &&
        input.failedDispatches == 0L
    val schedulerTrendPass = !input.requireTrendChecks ||
        input.schedulerBacklogTrendWithinBound
    val queueTrendPass = !input.requireTrendChecks ||
        input.arrivalQueueTrendWithinBound
    return SslaLitePhaseGate(
        evaluated = input.evaluated,
        hostP95WithinDeadline = hostPass,
        localHeadP95Within15Ms = localHeadPass,
        exactEventProduction = exactEvents,
        exactBatchProduction = exactBatches,
        allProducedEventsProcessed = allProcessed,
        zeroOverflowOrDispatchFailure = zeroLoss,
        schedulerBacklogTrendWithinBound = schedulerTrendPass,
        arrivalQueueTrendWithinBound = queueTrendPass,
        passed = input.evaluated &&
            hostPass &&
            localHeadPass &&
            exactEvents &&
            exactBatches &&
            allProcessed &&
            zeroLoss &&
            schedulerTrendPass &&
            queueTrendPass
    )
}

internal fun requestedSslaLiteGatePassed(
    requiredGate: SslaLiteRequiredGate,
    integrityGatePassed: Boolean,
    streamStartGatePassed: Boolean,
    steadyStateGatePassed: Boolean
): Boolean = integrityGatePassed && when (requiredGate) {
    SslaLiteRequiredGate.STREAM_START -> streamStartGatePassed
    SslaLiteRequiredGate.STEADY_STATE -> steadyStateGatePassed
    SslaLiteRequiredGate.BOTH -> streamStartGatePassed && steadyStateGatePassed
}

/**
 * A steady-state percentile measured on top of leftover settling backlog is not a
 * steady-state percentile, so the boundary is rejected when work was already owed.
 *
 * "Owed" depends on the dispatch trigger. Periodic dispatch closes a window at every packet
 * boundary, so anything still pending there is genuine carry-over and the bar is zero.
 * Event-driven dispatch fires at [asyncTriggerTiles], so by construction 0..threshold-1
 * tiles are always waiting: that residue is the trigger's hysteresis, not contamination,
 * and demanding zero would make the gate unsatisfiable rather than strict.
 */
internal fun isSslaLiteSteadyBoundaryClean(
    pendingEventsBeforeFirstOffer: Long,
    pendingDirtyTilesBeforeFirstOffer: Int,
    asyncTriggerTiles: Int = 0
): Boolean {
    require(pendingEventsBeforeFirstOffer >= 0L)
    require(pendingDirtyTilesBeforeFirstOffer >= 0)
    require(asyncTriggerTiles >= 0)
    if (asyncTriggerTiles <= 0) {
        return pendingEventsBeforeFirstOffer == 0L && pendingDirtyTilesBeforeFirstOffer == 0
    }
    return pendingDirtyTilesBeforeFirstOffer < asyncTriggerTiles
}

private const val NANOS_PER_MICROSECOND = 1_000L
private const val LOCAL_HEAD_P95_LIMIT_NANOS = 15_000_000L
