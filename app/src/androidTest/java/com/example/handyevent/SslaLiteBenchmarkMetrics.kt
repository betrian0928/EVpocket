package com.example.handyevent

import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicLongArray
import kotlin.math.ceil

internal data class SslaLiteHistogramSnapshot(
    val count: Long,
    val p50Nanos: Long,
    val p95Nanos: Long,
    val p99Nanos: Long,
    val maxNanos: Long,
    val overflowCount: Long
)

/**
 * Fixed-memory cumulative latency histogram.
 *
 * Resolution is 1 us below 100 ms, 1 ms from 100 ms to 10 s, and 100 ms from
 * 10 s to 30 minutes. Percentiles are conservative bucket upper bounds.
 */
internal class SslaLiteLatencyHistogram {
    private val bins = AtomicLongArray(TOTAL_BUCKET_COUNT)
    private val totalCount = AtomicLong()
    private val maximumNanos = AtomicLong()

    fun add(valueNanos: Long) {
        val value = valueNanos.coerceAtLeast(0L)
        bins.incrementAndGet(bucketIndex(value))
        totalCount.incrementAndGet()
        updateMaximum(maximumNanos, value)
    }

    fun snapshot(): SslaLiteHistogramSnapshot {
        val count = totalCount.get()
        val p50Target = percentileRank(count, 0.50)
        val p95Target = percentileRank(count, 0.95)
        val p99Target = percentileRank(count, 0.99)
        var p50Nanos = 0L
        var p95Nanos = 0L
        var p99Nanos = 0L
        var cumulative = 0L
        for (index in 0 until TOTAL_BUCKET_COUNT) {
            cumulative += bins.get(index)
            if (p50Nanos == 0L && cumulative >= p50Target) {
                p50Nanos = bucketUpperBoundNanos(index)
            }
            if (p95Nanos == 0L && cumulative >= p95Target) {
                p95Nanos = bucketUpperBoundNanos(index)
            }
            if (p99Nanos == 0L && cumulative >= p99Target) {
                p99Nanos = bucketUpperBoundNanos(index)
                break
            }
        }
        return SslaLiteHistogramSnapshot(
            count = count,
            p50Nanos = p50Nanos,
            p95Nanos = p95Nanos,
            p99Nanos = p99Nanos,
            maxNanos = maximumNanos.get(),
            overflowCount = bins.get(OVERFLOW_BUCKET_INDEX)
        )
    }

    private fun bucketIndex(nanos: Long): Int = when {
        nanos < FIRST_RANGE_END_NANOS ->
            (nanos / FIRST_BUCKET_WIDTH_NANOS).toInt()
        nanos < SECOND_RANGE_END_NANOS ->
            FIRST_BUCKET_COUNT +
                ((nanos - FIRST_RANGE_END_NANOS) / SECOND_BUCKET_WIDTH_NANOS).toInt()
        nanos < HISTOGRAM_RANGE_END_NANOS ->
            FIRST_BUCKET_COUNT + SECOND_BUCKET_COUNT +
                ((nanos - SECOND_RANGE_END_NANOS) / THIRD_BUCKET_WIDTH_NANOS).toInt()
        else -> OVERFLOW_BUCKET_INDEX
    }

    private fun percentileRank(total: Long, fraction: Double): Long =
        if (total == 0L) Long.MAX_VALUE
        else ceil(total * fraction).toLong().coerceAtLeast(1L)

    private fun bucketUpperBoundNanos(index: Int): Long = when {
        index < FIRST_BUCKET_COUNT ->
            (index + 1L) * FIRST_BUCKET_WIDTH_NANOS
        index < FIRST_BUCKET_COUNT + SECOND_BUCKET_COUNT ->
            FIRST_RANGE_END_NANOS +
                (index - FIRST_BUCKET_COUNT + 1L) * SECOND_BUCKET_WIDTH_NANOS
        index < OVERFLOW_BUCKET_INDEX ->
            SECOND_RANGE_END_NANOS +
                (index - FIRST_BUCKET_COUNT - SECOND_BUCKET_COUNT + 1L) *
                THIRD_BUCKET_WIDTH_NANOS
        else -> HISTOGRAM_RANGE_END_NANOS
    }

    companion object {
        const val DEFINITION =
            "cumulative-upper-bound:1us<100ms,1ms<10s,100ms<30min,overflow>=30min"
        private const val FIRST_BUCKET_WIDTH_NANOS = 1_000L
        private const val SECOND_BUCKET_WIDTH_NANOS = 1_000_000L
        private const val THIRD_BUCKET_WIDTH_NANOS = 100_000_000L
        private const val FIRST_RANGE_END_NANOS = 100_000_000L
        private const val SECOND_RANGE_END_NANOS = 10_000_000_000L
        private const val HISTOGRAM_RANGE_END_NANOS = 1_800_000_000_000L
        private const val FIRST_BUCKET_COUNT = 100_000
        private const val SECOND_BUCKET_COUNT = 9_900
        private const val THIRD_BUCKET_COUNT = 17_900
        private const val OVERFLOW_BUCKET_INDEX =
            FIRST_BUCKET_COUNT + SECOND_BUCKET_COUNT + THIRD_BUCKET_COUNT
        private const val TOTAL_BUCKET_COUNT = OVERFLOW_BUCKET_INDEX + 1

        private fun updateMaximum(target: AtomicLong, candidate: Long) {
            var observed = target.get()
            while (candidate > observed && !target.compareAndSet(observed, candidate)) {
                observed = target.get()
            }
        }
    }
}

internal data class SslaLiteTrendSnapshot(
    val startPacket: Long,
    val packetCount: Long,
    val middleStartPacket: Long,
    val middleEndPacketExclusive: Long,
    val endStartPacket: Long,
    val endPacketExclusive: Long,
    val middleSamples: Long,
    val endSamples: Long,
    val middleMean: Double?,
    val endMean: Double?,
    val growth: Double?,
    val allowedGrowth: Long,
    val withinBound: Boolean
)

/** Fixed-memory middle-versus-end trend audit over an explicit packet range. */
internal class SslaLiteRangeTrendAccumulator(
    private val startPacket: Long,
    private val packetCount: Long,
    private val allowedGrowth: Long
) {
    private val endPacket = Math.addExact(startPacket, packetCount)
    private val middleStart = startPacket + packetCount * 2L / 5L
    private val middleEnd = startPacket + packetCount * 3L / 5L
    private val endStart = startPacket + packetCount * 4L / 5L
    private val middleSum = AtomicLong()
    private val middleCount = AtomicLong()
    private val endSum = AtomicLong()
    private val endCount = AtomicLong()

    init {
        require(startPacket >= 0L)
        require(packetCount > 0L)
        require(allowedGrowth >= 0L)
    }

    fun add(packetIndex: Long, value: Long) {
        require(value >= 0L)
        when {
            packetIndex in middleStart until middleEnd -> {
                middleSum.addAndGet(value)
                middleCount.incrementAndGet()
            }
            packetIndex in endStart until endPacket -> {
                endSum.addAndGet(value)
                endCount.incrementAndGet()
            }
        }
    }

    fun snapshot(): SslaLiteTrendSnapshot {
        val middleSamples = middleCount.get()
        val endSamples = endCount.get()
        val middleMean = middleSum.get().takeIf { middleSamples > 0L }
            ?.toDouble()?.div(middleSamples)
        val endMean = endSum.get().takeIf { endSamples > 0L }
            ?.toDouble()?.div(endSamples)
        val growth = if (middleMean != null && endMean != null) {
            endMean - middleMean
        } else {
            null
        }
        return SslaLiteTrendSnapshot(
            startPacket = startPacket,
            packetCount = packetCount,
            middleStartPacket = middleStart,
            middleEndPacketExclusive = middleEnd,
            endStartPacket = endStart,
            endPacketExclusive = endPacket,
            middleSamples = middleSamples,
            endSamples = endSamples,
            middleMean = middleMean,
            endMean = endMean,
            growth = growth,
            allowedGrowth = allowedGrowth,
            withinBound = growth != null && growth <= allowedGrowth.toDouble()
        )
    }
}

internal data class SslaLitePhaseSnapshot(
    val phase: SslaLiteBenchmarkPhase,
    val expectedEvents: Long,
    val expectedBatches: Long,
    val inputEvents: Long,
    val acceptedEvents: Long,
    val processedEvents: Long,
    val scheduledBatches: Long,
    val overflowEvents: Long,
    val overflowBatches: Long,
    val dispatches: Long,
    val failedDispatches: Long,
    val deadlineMisses: Long,
    val maxArrivalQueueDepthPackets: Int,
    val hostLatency: SslaLiteHistogramSnapshot,
    val eventToLocalHeadLatency: SslaLiteHistogramSnapshot
)

internal class SslaLitePhaseAccumulator(
    private val phase: SslaLiteBenchmarkPhase
) {
    val inputEvents = AtomicLong()
    val acceptedEvents = AtomicLong()
    val processedEvents = AtomicLong()
    val scheduledBatches = AtomicLong()
    val overflowEvents = AtomicLong()
    val overflowBatches = AtomicLong()
    val dispatches = AtomicLong()
    val failedDispatches = AtomicLong()
    val deadlineMisses = AtomicLong()
    val maxArrivalQueueDepthPackets = AtomicInteger()
    val hostLatency = SslaLiteLatencyHistogram()
    val eventToLocalHeadLatency = SslaLiteLatencyHistogram()

    fun snapshot(expectedEvents: Long, expectedBatches: Long): SslaLitePhaseSnapshot =
        SslaLitePhaseSnapshot(
            phase = phase,
            expectedEvents = expectedEvents,
            expectedBatches = expectedBatches,
            inputEvents = inputEvents.get(),
            acceptedEvents = acceptedEvents.get(),
            processedEvents = processedEvents.get(),
            scheduledBatches = scheduledBatches.get(),
            overflowEvents = overflowEvents.get(),
            overflowBatches = overflowBatches.get(),
            dispatches = dispatches.get(),
            failedDispatches = failedDispatches.get(),
            deadlineMisses = deadlineMisses.get(),
            maxArrivalQueueDepthPackets = maxArrivalQueueDepthPackets.get(),
            hostLatency = hostLatency.snapshot(),
            eventToLocalHeadLatency = eventToLocalHeadLatency.snapshot()
        )

    companion object {
        fun updateMaximum(target: AtomicInteger, candidate: Int) {
            var observed = target.get()
            while (candidate > observed && !target.compareAndSet(observed, candidate)) {
                observed = target.get()
            }
        }
    }
}
