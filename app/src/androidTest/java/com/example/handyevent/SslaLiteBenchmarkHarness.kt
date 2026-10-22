package com.example.handyevent

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import androidx.test.platform.app.InstrumentationRegistry
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.LockSupport
import kotlin.math.abs
import org.json.JSONObject

/** Exact floor(eventOrdinal * 1e6 / rate) sequence without a division per event. */
internal fun fillUniformTimestampsUs(
    output: IntArray,
    count: Int,
    firstEvent: Long,
    rateEventsPerSecond: Long
) {
    require(count in 0..output.size)
    require(firstEvent >= 0L)
    require(rateEventsPerSecond > 0L)
    val wholeSeconds = firstEvent / rateEventsPerSecond
    val eventsWithinSecond = firstEvent % rateEventsPerSecond
    val fractionalNumerator = Math.multiplyExact(eventsWithinSecond, MICROS_PER_SECOND)
    var timestampUs = Math.addExact(
        Math.multiplyExact(wholeSeconds, MICROS_PER_SECOND),
        fractionalNumerator / rateEventsPerSecond
    )
    var fractionalRemainder = fractionalNumerator % rateEventsPerSecond
    val wholeStepUs = MICROS_PER_SECOND / rateEventsPerSecond
    val remainderStep = MICROS_PER_SECOND % rateEventsPerSecond
    for (index in 0 until count) {
        check(timestampUs in 0L..Int.MAX_VALUE.toLong())
        output[index] = timestampUs.toInt()
        timestampUs += wholeStepUs
        fractionalRemainder += remainderStep
        if (fractionalRemainder >= rateEventsPerSecond) {
            timestampUs++
            fractionalRemainder -= rateEventsPerSecond
        }
    }
}

/**
 * Absolute-clock, continuous-state SSLA-lite schema-v4 benchmark.
 *
 * Stream-start, settling, and steady-state phases share one scheduler, one queue, and one native
 * state. Dispatches are attributed by their oldest selected source timestamp, never by completion
 * time. Arrival overflow is recorded as a protocol violation but does not truncate later phases.
 */
internal class SslaLiteBenchmarkHarness(
    private val context: Context,
    private val config: SslaLiteBenchmarkConfig,
    private val backend: SslaLiteVulkanBackend
) {
    private val protocol = config.protocol
    /** True when the scheduler owns the dispatch trigger instead of the packet cadence. */
    private val eventDrivenDispatch = config.asyncTriggerTiles > 0
    // The benchmark is exactly the place that needs the host-time breakdown: a total is not
    // actionable, and the extra clock reads are noise next to a dispatch.
    private val scheduler = SslaLiteScheduler(
        config = config.schedulerConfig,
        backend = backend,
        phaseTiming = true,
        strictOutputValidation = config.strictValidation
    )
    private val packetIntervalNanos = Math.multiplyExact(
        config.microBatchUs,
        NANOS_PER_MICROSECOND
    )
    private val durationNanos = Math.multiplyExact(protocol.totalDurationUs, NANOS_PER_MICROSECOND)
    private val totalPacketCount = protocol.totalPacketCount
    private val expectedInputEvents = Math.multiplyExact(
        config.rateEventsPerSecond,
        protocol.totalDurationUs / MICROS_PER_SECOND
    )
    private val maximumPacketEvents = eventsBeforeElapsedNanos(packetIntervalNanos)
    private val maxEventsPerPacket = Math.toIntExact(maximumPacketEvents + EVENT_CAPACITY_HEADROOM)
    private val workQueue = ArrayBlockingQueue<EventPacket>(protocol.queueCapacityPackets)
    private val freePackets = ArrayBlockingQueue<EventPacket>(protocol.queueCapacityPackets + 2)

    private val phaseAccumulators = SslaLiteBenchmarkPhase.entries.associateWith {
        SslaLitePhaseAccumulator(it)
    }
    private val producerDone = AtomicBoolean(false)
    private val inputEvents = AtomicLong()
    private val acceptedEvents = AtomicLong()
    private val processedEvents = AtomicLong()
    private val scheduledBatches = AtomicLong()
    private val overflowEvents = AtomicLong()
    private val overflowBatches = AtomicLong()
    private val maxQueueDepth = AtomicInteger()
    private val producerLateBatches = AtomicLong()
    private val producerCompletionLagNanos = AtomicLong()
    private val producerLag = SslaLiteLatencyHistogram()
    private val producerFill = SslaLiteLatencyHistogram()
    private val queueResidence = SslaLiteLatencyHistogram()
    private val schedulerOffer = SslaLiteLatencyHistogram()
    private val eventToLocalHead = SslaLiteLatencyHistogram()
    private val preDrainMetrics = AtomicReference<SslaLiteMetrics?>()
    private val cachedMetrics = AtomicReference(SslaLiteMetrics())
    private val preDrainDispatchShape = AtomicReference<SslaLiteDispatchShapeMetrics?>()
    private val cachedDispatchShape = AtomicReference(SslaLiteDispatchShapeMetrics())
    private val steadyBoundary = AtomicReference<SslaLiteSteadyBoundary?>()
    private val drainDispatches = AtomicLong()
    private val protocolViolation = AtomicReference<String?>()
    private val failure = AtomicReference<String?>()
    private val backendCloseSafe = AtomicBoolean(true)

    private val backlogCycleUs = Math.multiplyExact(
        ceilDiv(scheduler.config.tileCount.toLong(), config.topK.toLong()),
        config.microBatchUs
    )
    private val backlogAgeBoundUs = Math.multiplyExact(BACKLOG_BOUND_CYCLES, backlogCycleUs)
    private val pendingEventsBound = Math.multiplyExact(
        BACKLOG_BOUND_CYCLES,
        ceilDiv(
            Math.multiplyExact(config.rateEventsPerSecond, backlogCycleUs),
            MICROS_PER_SECOND
        )
    )
    private val schedulerBacklogTrend = SslaLiteRangeTrendAccumulator(
        startPacket = protocol.steadyStateStartPacket,
        packetCount = protocol.measurementPacketCount,
        allowedGrowth = Math.multiplyExact(2L, maximumPacketEvents)
    )
    private val arrivalQueueTrend = SslaLiteRangeTrendAccumulator(
        startPacket = protocol.steadyStateStartPacket,
        packetCount = protocol.measurementPacketCount,
        allowedGrowth = 2L
    )

    /** False means native work might still be live and backend destruction would be unsafe. */
    val canCloseBackend: Boolean
        get() = backendCloseSafe.get()

    init {
        repeat(protocol.queueCapacityPackets + 2) {
            check(freePackets.offer(EventPacket(maxEventsPerPacket)))
        }
    }

    fun run(): SslaLiteBenchmarkResult {
        val source = config.rawPath?.let {
            RawSpatialSource.load(File(it), scheduler.config)
        } ?: SyntheticSpatialSource(
            config = scheduler.config,
            oracleActiveTileCount = config.syntheticOracleActiveTiles
        )
        // No native dispatch is issued here: STREAM_START must observe the real zero-state path.
        cachedMetrics.set(scheduler.metricsSnapshot())
        cachedDispatchShape.set(scheduler.dispatchShapeSnapshot())
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val appApkSha256 = sha256File(File(context.applicationInfo.sourceDir))
        val testApkSha256 = sha256File(File(instrumentation.context.applicationInfo.sourceDir))
        val outputDirectory = File(requireNotNull(context.getExternalFilesDir(null)), "benchmarks")
        check(outputDirectory.exists() || outputDirectory.mkdirs()) {
            "Cannot create benchmark output directory: ${outputDirectory.absolutePath}"
        }
        val outputFile = File(outputDirectory, "${config.outputName}.jsonl")

        val startNanos = SystemClock.elapsedRealtimeNanos() + START_LEAD_NANOS
        val producer = Thread({ produce(source, startNanos) }, "ssla-benchmark-producer")
        val worker = Thread({ consume(startNanos) }, "ssla-benchmark-worker")

        BufferedWriter(
            OutputStreamWriter(FileOutputStream(outputFile, false), Charsets.UTF_8),
            JSONL_BUFFER_BYTES
        ).use { writer ->
            writeRecord(
                writer,
                "start",
                0L,
                source.description,
                appApkSha256,
                testApkSha256,
                evaluated = false
            )
            backendCloseSafe.set(false)
            worker.start()
            producer.start()
            var nextReportNanos = startNanos + NANOS_PER_SECOND
            val hardDeadlineNanos = startNanos + durationNanos + HARD_TIMEOUT_GRACE_NANOS
            while (producer.isAlive || worker.isAlive) {
                val now = SystemClock.elapsedRealtimeNanos()
                if (now >= hardDeadlineNanos) {
                    failure.compareAndSet(
                        null,
                        "hard timeout after " +
                            "${protocol.totalDurationUs / MICROS_PER_SECOND + HARD_TIMEOUT_GRACE_SECONDS}s"
                    )
                    producer.interrupt()
                    worker.interrupt()
                    break
                }
                if (now >= nextReportNanos) {
                    writeRecord(
                        writer,
                        "sample",
                        (now - startNanos).coerceAtLeast(0L),
                        source.description,
                        appApkSha256,
                        testApkSha256,
                        evaluated = false
                    )
                    nextReportNanos += NANOS_PER_SECOND
                    continue
                }
                LockSupport.parkNanos(
                    minOf(REPORT_POLL_NANOS, (nextReportNanos - now).coerceAtLeast(1L))
                )
            }

            producer.join(THREAD_JOIN_TIMEOUT_MILLIS)
            worker.join(THREAD_JOIN_TIMEOUT_MILLIS)
            if (producer.isAlive || worker.isAlive) {
                failure.compareAndSet(null, "benchmark threads did not terminate after interruption")
                producer.interrupt()
                worker.interrupt()
            }
            if (!worker.isAlive) backendCloseSafe.set(true)
            writeRecord(
                writer,
                "final",
                (SystemClock.elapsedRealtimeNanos() - startNanos).coerceAtLeast(0L),
                source.description,
                appApkSha256,
                testApkSha256,
                evaluated = true
            )
        }

        val phases = phaseSnapshots()
        val beforeDrain = preDrainMetrics.get()
        val metrics = cachedMetrics.get()
        val gates = gatesSnapshot(evaluated = true, phases = phases)
        return SslaLiteBenchmarkResult(
            outputFile = outputFile,
            expectedInputEvents = expectedInputEvents,
            inputEvents = inputEvents.get(),
            acceptedEvents = acceptedEvents.get(),
            processedEvents = processedEvents.get(),
            scheduledBatches = scheduledBatches.get(),
            expectedBatches = totalPacketCount,
            overflowEvents = overflowEvents.get(),
            overflowBatches = overflowBatches.get(),
            producerLateBatches = producerLateBatches.get(),
            preDrainMetrics = beforeDrain,
            schedulerMetrics = metrics,
            streamStart = phases.getValue(SslaLiteBenchmarkPhase.STREAM_START),
            settling = phases.getValue(SslaLiteBenchmarkPhase.SETTLING),
            steadyState = phases.getValue(SslaLiteBenchmarkPhase.STEADY_STATE),
            steadyBoundary = steadyBoundarySnapshot(),
            schedulerBacklogTrend = schedulerBacklogTrend.snapshot(),
            arrivalQueueTrend = arrivalQueueTrend.snapshot(),
            backlogCycleUs = backlogCycleUs,
            backlogAgeBoundUs = backlogAgeBoundUs,
            pendingEventsBound = pendingEventsBound,
            backlogWithinBound = beforeDrain != null && backlogWithinBound(beforeDrain),
            gates = gates,
            backendCloseSafe = backendCloseSafe.get(),
            protocolViolation = protocolViolation.get(),
            failure = failure.get()
        )
    }

    private fun produce(source: SpatialSource, startNanos: Long) {
        try {
            var packetIndex = 0L
            while (
                packetIndex < totalPacketCount &&
                failure.get() == null &&
                !Thread.currentThread().isInterrupted
            ) {
                val phase = protocol.phaseForPacketIndex(packetIndex)
                val phaseMetrics = phaseAccumulators.getValue(phase)
                val packetStartElapsed = packetIndex * packetIntervalNanos
                val packetEndElapsed = packetStartElapsed + packetIntervalNanos
                val scheduledPacketStartNanos = startNanos + packetStartElapsed
                val scheduledPacketEndNanos = startNanos + packetEndElapsed
                val firstEvent = eventsBeforeElapsedNanos(packetStartElapsed)
                val eventCount = Math.toIntExact(
                    eventsBeforeElapsedNanos(packetEndElapsed) - firstEvent
                )

                waitUntil(scheduledPacketStartNanos)
                if (Thread.currentThread().isInterrupted) return
                val packet = freePackets.poll()
                if (packet != null) {
                    check(eventCount <= packet.packedXyp.size)
                    packet.count = eventCount
                    packet.packetIndex = packetIndex
                    packet.phase = phase
                    val fillStartedNanos = SystemClock.elapsedRealtimeNanos()
                    fillPacket(packet, firstEvent, source)
                    producerFill.add(
                        (SystemClock.elapsedRealtimeNanos() - fillStartedNanos).coerceAtLeast(0L)
                    )
                }

                waitUntil(scheduledPacketEndNanos)
                if (Thread.currentThread().isInterrupted) {
                    if (packet != null) check(freePackets.offer(packet))
                    return
                }
                val deliveryNanos = SystemClock.elapsedRealtimeNanos()
                val lagNanos = (deliveryNanos - scheduledPacketEndNanos).coerceAtLeast(0L)
                producerLag.add(lagNanos)
                if (lagNanos > packetIntervalNanos) producerLateBatches.incrementAndGet()
                inputEvents.addAndGet(eventCount.toLong())
                scheduledBatches.incrementAndGet()
                phaseMetrics.inputEvents.addAndGet(eventCount.toLong())
                phaseMetrics.scheduledBatches.incrementAndGet()

                if (packet == null) {
                    recordOverflow(phaseMetrics, eventCount, "free packet pool exhausted")
                } else {
                    packet.publishedNanos = SystemClock.elapsedRealtimeNanos()
                    if (workQueue.offer(packet)) {
                        acceptedEvents.addAndGet(eventCount.toLong())
                        phaseMetrics.acceptedEvents.addAndGet(eventCount.toLong())
                        updateMaximum(maxQueueDepth, workQueue.size)
                        SslaLitePhaseAccumulator.updateMaximum(
                            phaseMetrics.maxArrivalQueueDepthPackets,
                            workQueue.size
                        )
                    } else {
                        recordOverflow(phaseMetrics, eventCount, "bounded arrival queue full")
                        check(freePackets.offer(packet))
                    }
                }
                arrivalQueueTrend.add(packetIndex, workQueue.size.toLong())
                packetIndex++
            }
            if (packetIndex == totalPacketCount && failure.get() == null) {
                val completionLag = (
                    SystemClock.elapsedRealtimeNanos() - (startNanos + durationNanos)
                    ).coerceAtLeast(0L)
                producerCompletionLagNanos.set(completionLag)
                if (completionLag > PRODUCER_COMPLETION_LAG_LIMIT_NANOS) {
                    recordProtocolViolation(
                        "producer finished ${completionLag / NANOS_PER_MILLISECOND}ms " +
                            "behind the requested arrival clock"
                    )
                }
            }
        } catch (error: Throwable) {
            failure.compareAndSet(null, "producer: ${error.javaClass.simpleName}: ${error.message}")
        } finally {
            producerDone.set(true)
        }
    }

    private fun consume(startNanos: Long) {
        try {
            var nextMetricsRefreshNanos = startNanos + NANOS_PER_SECOND
            while (!producerDone.get() || workQueue.isNotEmpty()) {
                if (Thread.currentThread().isInterrupted) return
                val packet = workQueue.poll(WORKER_POLL_MILLIS, TimeUnit.MILLISECONDS) ?: continue
                try {
                    val phaseMetrics = phaseAccumulators.getValue(packet.phase)
                    val consumeStartedNanos = SystemClock.elapsedRealtimeNanos()
                    check(packet.publishedNanos in 1L..consumeStartedNanos) {
                        "packet ${packet.packetIndex} has an invalid publication timestamp"
                    }
                    queueResidence.add(consumeStartedNanos - packet.publishedNanos)
                    if (packet.phase == SslaLiteBenchmarkPhase.STEADY_STATE &&
                        steadyBoundary.get() == null
                    ) {
                        val boundaryMetrics = scheduler.metricsSnapshot()
                        val boundary = SslaLiteSteadyBoundary(
                            captured = true,
                            packetIndex = packet.packetIndex,
                            pendingEventsBeforeFirstOffer = boundaryMetrics.pendingEvents,
                            pendingDirtyTilesBeforeFirstOffer = boundaryMetrics.pendingDirtyTiles,
                            clean = isSslaLiteSteadyBoundaryClean(
                                boundaryMetrics.pendingEvents,
                                boundaryMetrics.pendingDirtyTiles,
                                config.asyncTriggerTiles
                            )
                        )
                        steadyBoundary.compareAndSet(null, boundary)
                    }

                    val offerStartedNanos = SystemClock.elapsedRealtimeNanos()
                    val crossedDeadlineDispatches = scheduler.offer(
                        packet.packedXyp,
                        packet.timestampsUs,
                        packet.count
                    )
                    schedulerOffer.add(
                        (SystemClock.elapsedRealtimeNanos() - offerStartedNanos).coerceAtLeast(0L)
                    )
                    if (!eventDrivenDispatch) {
                        check(crossedDeadlineDispatches.isEmpty()) {
                            "packet ${packet.packetIndex} crossed a scheduler deadline; " +
                                "[start,end) packet phase is inconsistent"
                        }
                    }
                    processedEvents.addAndGet(packet.count.toLong())
                    phaseMetrics.processedEvents.addAndGet(packet.count.toLong())

                    val dispatch = if (eventDrivenDispatch) {
                        // The trigger lives in the scheduler, so a packet can close several
                        // windows or none. Each is recorded on its own; phase attribution is
                        // by oldest source event, which does not assume a fixed period.
                        // Flushing per packet here would put the period straight back in.
                        for (crossed in crossedDeadlineDispatches) {
                            recordDispatch(crossed, startNanos)
                        }
                        crossedDeadlineDispatches.lastOrNull()
                    } else {
                        val periodic = scheduler.flush() ?: scheduler.pendingEventsSnapshot()
                            .takeIf { it > 0L }
                            ?.let { scheduler.drainBacklog(maxDeadlines = 1).singleOrNull() }
                        if (periodic != null) recordDispatch(periodic, startNanos)
                        periodic
                    }

                    val pendingEventsAfter =
                        dispatch?.pendingEventsAfter ?: scheduler.pendingEventsSnapshot()
                    schedulerBacklogTrend.add(packet.packetIndex, pendingEventsAfter)
                    val packetFinishedNanos = SystemClock.elapsedRealtimeNanos()
                    if (packetFinishedNanos >= nextMetricsRefreshNanos) {
                        cachedMetrics.set(scheduler.metricsSnapshot())
                        cachedDispatchShape.set(scheduler.dispatchShapeSnapshot())
                        do {
                            nextMetricsRefreshNanos += NANOS_PER_SECOND
                        } while (nextMetricsRefreshNanos <= packetFinishedNanos)
                    }
                } finally {
                    check(freePackets.offer(packet))
                }
            }

            if (eventDrivenDispatch) {
                // A dispatch may still be in flight; its events are neither pending nor
                // committed until harvested, so conservation is only checkable after this.
                scheduler.completeInFlight()?.let { recordDispatch(it, startNanos) }
            }
            val beforeDrain = scheduler.metricsSnapshot()
            preDrainMetrics.set(beforeDrain)
            cachedMetrics.set(beforeDrain)
            val beforeDrainShape = scheduler.dispatchShapeSnapshot()
            preDrainDispatchShape.set(beforeDrainShape)
            cachedDispatchShape.set(beforeDrainShape)
            val drained = scheduler.drainBacklog()
            drainDispatches.set(drained.size.toLong())
            for (dispatch in drained) {
                check(dispatch.backendResult.success) {
                    dispatch.backendResult.errorMessage ?: "Vulkan backlog drain failed"
                }
            }
            val afterDrain = scheduler.metricsSnapshot()
            cachedMetrics.set(afterDrain)
            cachedDispatchShape.set(scheduler.dispatchShapeSnapshot())
            check(afterDrain.pendingEvents == 0L) {
                "explicit end-of-stream backlog drain did not finish"
            }
        } catch (error: Throwable) {
            cachedMetrics.set(scheduler.metricsSnapshot())
            failure.compareAndSet(null, "worker: ${error.javaClass.simpleName}: ${error.message}")
        }
    }

    private fun recordDispatch(dispatch: SslaLiteDispatchResult, startNanos: Long) {
        val sourcePhase = protocol.phaseForSourceTimestampUs(
            dispatch.oldestSelectedEventTimestampUs
        )
        val phaseMetrics = phaseAccumulators.getValue(sourcePhase)
        phaseMetrics.dispatches.incrementAndGet()
        phaseMetrics.hostLatency.add(dispatch.hostNanos)
        if (dispatch.hostNanos > config.deadlineUs * NANOS_PER_MICROSECOND) {
            phaseMetrics.deadlineMisses.incrementAndGet()
        }
        if (!dispatch.backendResult.success) {
            phaseMetrics.failedDispatches.incrementAndGet()
            error(dispatch.backendResult.errorMessage ?: "Vulkan dispatch failed")
        }
        val oldestSelectedArrivalNanos = startNanos + Math.multiplyExact(
            dispatch.oldestSelectedEventTimestampUs,
            NANOS_PER_MICROSECOND
        )
        val completionNanos = SystemClock.elapsedRealtimeNanos()
        val localHeadLatencyNanos = completionNanos - oldestSelectedArrivalNanos
        check(localHeadLatencyNanos >= 0L) {
            "selected event timestamp is ahead of local-head completion"
        }
        eventToLocalHead.add(localHeadLatencyNanos)
        phaseMetrics.eventToLocalHeadLatency.add(localHeadLatencyNanos)
    }

    private fun fillPacket(packet: EventPacket, firstEvent: Long, source: SpatialSource) {
        fillUniformTimestampsUs(
            output = packet.timestampsUs,
            count = packet.count,
            firstEvent = firstEvent,
            rateEventsPerSecond = config.rateEventsPerSecond
        )
        var eventOrdinal = firstEvent
        for (index in 0 until packet.count) {
            packet.packedXyp[index] = source.packedXyp(eventOrdinal++)
        }
    }

    private fun recordOverflow(
        phase: SslaLitePhaseAccumulator,
        eventCount: Int,
        reason: String
    ) {
        overflowBatches.incrementAndGet()
        overflowEvents.addAndGet(eventCount.toLong())
        phase.overflowBatches.incrementAndGet()
        phase.overflowEvents.addAndGet(eventCount.toLong())
        recordProtocolViolation("$reason; $eventCount events were rejected")
    }

    private fun recordProtocolViolation(message: String) {
        protocolViolation.compareAndSet(null, message)
    }

    private fun phaseSnapshots(): Map<SslaLiteBenchmarkPhase, SslaLitePhaseSnapshot> =
        SslaLiteBenchmarkPhase.entries.associateWith { phase ->
            phaseAccumulators.getValue(phase).snapshot(
                expectedEvents = expectedEventsForPhase(phase),
                expectedBatches = expectedBatchesForPhase(phase)
            )
        }

    private fun gatesSnapshot(
        evaluated: Boolean,
        phases: Map<SslaLiteBenchmarkPhase, SslaLitePhaseSnapshot> = phaseSnapshots()
    ): SslaLiteBenchmarkGates {
        val beforeDrain = preDrainMetrics.get()
        val afterDrain = cachedMetrics.get()
        val stream = phases.getValue(SslaLiteBenchmarkPhase.STREAM_START)
        val steady = phases.getValue(SslaLiteBenchmarkPhase.STEADY_STATE)
        val boundary = steadyBoundarySnapshot()
        val schedulerTrend = schedulerBacklogTrend.snapshot()
        val queueTrend = arrivalQueueTrend.snapshot()
        val streamGate = evaluateSslaLitePhaseGate(
            phaseGateInput(stream, evaluated, false, true, true),
            config.deadlineUs
        )
        val steadyGate = evaluateSslaLitePhaseGate(
            phaseGateInput(
                steady,
                evaluated && boundary.clean,
                true,
                schedulerTrend.withinBound,
                queueTrend.withinBound
            ),
            config.deadlineUs
        )
        val exactEvents = inputEvents.get() == expectedInputEvents
        val exactBatches = scheduledBatches.get() == totalPacketCount
        val allProcessed = acceptedEvents.get() == inputEvents.get() &&
            processedEvents.get() == inputEvents.get()
        val zeroLoss = overflowBatches.get() == 0L &&
            overflowEvents.get() == 0L &&
            afterDrain.failedDispatches == 0L &&
            afterDrain.droppedBatches == 0L &&
            afterDrain.droppedEvents == 0L
        val preDrainConservation = beforeDrain != null &&
            schedulerConservesEvents(beforeDrain, requireEmpty = false)
        val postDrainConservation = schedulerConservesEvents(afterDrain, requireEmpty = true)
        val explicitDrainFinished = afterDrain.pendingEvents == 0L &&
            afterDrain.pendingDirtyTiles == 0
        val failureFree = failure.get() == null && protocolViolation.get() == null
        val integrityPassed = evaluated && exactEvents && exactBatches && allProcessed &&
            zeroLoss && preDrainConservation && postDrainConservation &&
            explicitDrainFinished && failureFree
        val integrity = SslaLiteIntegrityGate(
            evaluated = evaluated,
            exactEventProduction = exactEvents,
            exactBatchProduction = exactBatches,
            allProducedEventsProcessed = allProcessed,
            zeroOverflowDropOrDispatchFailure = zeroLoss,
            preDrainEventConservation = preDrainConservation,
            postDrainEventConservation = postDrainConservation,
            explicitDrainFinished = explicitDrainFinished,
            failureFree = failureFree,
            passed = integrityPassed
        )
        val strictCombinedPassed = integrity.passed && streamGate.passed && steadyGate.passed
        val requestedPassed = requestedSslaLiteGatePassed(
            requiredGate = config.requiredGate,
            integrityGatePassed = integrity.passed,
            streamStartGatePassed = streamGate.passed,
            steadyStateGatePassed = steadyGate.passed
        )
        return SslaLiteBenchmarkGates(
            integrity = integrity,
            streamStart = streamGate,
            steadyState = steadyGate,
            strictCombinedPassed = strictCombinedPassed,
            requestedGate = config.requiredGate,
            requestedGatePassed = requestedPassed
        )
    }

    private fun phaseGateInput(
        snapshot: SslaLitePhaseSnapshot,
        evaluated: Boolean,
        requireTrends: Boolean,
        schedulerTrendWithinBound: Boolean,
        queueTrendWithinBound: Boolean
    ): SslaLitePhaseGateInput = SslaLitePhaseGateInput(
        evaluated = evaluated,
        hostSamples = snapshot.hostLatency.count,
        hostP95Nanos = snapshot.hostLatency.p95Nanos,
        localHeadSamples = snapshot.eventToLocalHeadLatency.count,
        localHeadP95Nanos = snapshot.eventToLocalHeadLatency.p95Nanos,
        expectedEvents = snapshot.expectedEvents,
        inputEvents = snapshot.inputEvents,
        acceptedEvents = snapshot.acceptedEvents,
        processedEvents = snapshot.processedEvents,
        expectedBatches = snapshot.expectedBatches,
        scheduledBatches = snapshot.scheduledBatches,
        overflowEvents = snapshot.overflowEvents,
        overflowBatches = snapshot.overflowBatches,
        failedDispatches = snapshot.failedDispatches,
        schedulerBacklogTrendWithinBound = schedulerTrendWithinBound,
        arrivalQueueTrendWithinBound = queueTrendWithinBound,
        requireTrendChecks = requireTrends
    )

    private fun schedulerConservesEvents(metrics: SslaLiteMetrics, requireEmpty: Boolean): Boolean {
        val validInput = metrics.inputEvents - metrics.invalidCoordinateEvents
        if (validInput < 0L) return false
        val conserved = validInput == metrics.committedEvents + metrics.pendingEvents
        return conserved && (!requireEmpty || metrics.pendingEvents == 0L)
    }

    private fun steadyBoundarySnapshot(): SslaLiteSteadyBoundary =
        steadyBoundary.get() ?: SslaLiteSteadyBoundary(
            captured = false,
            packetIndex = null,
            pendingEventsBeforeFirstOffer = null,
            pendingDirtyTilesBeforeFirstOffer = null,
            clean = false
        )

    private fun backlogWithinBound(metrics: SslaLiteMetrics): Boolean =
        metrics.maxBacklogAgeUs <= backlogAgeBoundUs &&
            metrics.pendingEvents <= pendingEventsBound

    private fun expectedEventsForPhase(phase: SslaLiteBenchmarkPhase): Long =
        Math.multiplyExact(
            config.rateEventsPerSecond,
            when (phase) {
                SslaLiteBenchmarkPhase.STREAM_START -> config.streamStartSeconds
                SslaLiteBenchmarkPhase.SETTLING -> config.settlingSeconds
                SslaLiteBenchmarkPhase.STEADY_STATE -> config.measurementSeconds
            }
        )

    private fun expectedBatchesForPhase(phase: SslaLiteBenchmarkPhase): Long = when (phase) {
        SslaLiteBenchmarkPhase.STREAM_START -> protocol.streamStartPacketCount
        SslaLiteBenchmarkPhase.SETTLING -> protocol.settlingPacketCount
        SslaLiteBenchmarkPhase.STEADY_STATE -> protocol.measurementPacketCount
    }

    private fun writeRecord(
        writer: BufferedWriter,
        recordType: String,
        elapsedNanos: Long,
        sourceDescription: String,
        appApkSha256: String,
        testApkSha256: String,
        evaluated: Boolean
    ) {
        val phases = phaseSnapshots()
        val metrics = cachedMetrics.get()
        val beforeDrain = preDrainMetrics.get()
        val gates = gatesSnapshot(evaluated, phases)
        val battery = BatterySnapshot.read(context)
        val elapsedSeconds = elapsedNanos.toDouble() / NANOS_PER_SECOND
        val json = JSONObject()
            .put("schema", "handyevent.ssla-lite-benchmark.v4")
            .put("recordType", recordType)
            .put("wallClockUnixMs", System.currentTimeMillis())
            .put("elapsedMs", elapsedNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put("buildFingerprint", Build.FINGERPRINT)
            .put("appApkSha256", appApkSha256)
            .put("testApkSha256", testApkSha256)
            .put("source", sourceDescription)
            .put("backendDeviceDescription", backend.deviceDescription)
            .put("protocol", protocolJson())
            .put("wholeRun", wholeRunJson(metrics, elapsedSeconds))
            .put("scheduler", schedulerJson(metrics, beforeDrain))
            .put("dispatchShape", dispatchShapeJson())
            .put("phases", JSONObject()
                .put("stream-start", phaseJson(phases.getValue(SslaLiteBenchmarkPhase.STREAM_START)))
                .put("settling", phaseJson(phases.getValue(SslaLiteBenchmarkPhase.SETTLING)))
                .put("steady-state", phaseJson(phases.getValue(SslaLiteBenchmarkPhase.STEADY_STATE))))
            .put("steadyBoundary", boundaryJson(steadyBoundarySnapshot()))
            .put("trends", JSONObject()
                .put("schedulerPendingEvents", trendJson(schedulerBacklogTrend.snapshot(), "events"))
                .put("arrivalQueueDepth", trendJson(arrivalQueueTrend.snapshot(), "packets")))
            .put("pipelineLatencies", pipelineLatencyJson())
            .put("backlog", JSONObject()
                .put("cycleUs", backlogCycleUs)
                .put("ageBoundUs", backlogAgeBoundUs)
                .put("pendingEventsBound", pendingEventsBound)
                .put("withinBound", beforeDrain != null && backlogWithinBound(beforeDrain)))
            .put("battery", battery.toJson())
            .put("gates", gatesJson(gates))
            .put("strictCombinedGatePassed", gates.strictCombinedPassed)
            .put("requestedGate", gates.requestedGate.wireName)
            .put("requestedGatePassed", gates.requestedGatePassed)
            .putNullable("protocolViolation", protocolViolation.get())
            .putNullable("failure", failure.get())
        writer.write(json.toString())
        writer.newLine()
        writer.flush()
    }

    private fun protocolJson(): JSONObject = JSONObject()
        .put("microBatchUs", config.microBatchUs)
        .put("deadlineUs", config.deadlineUs)
        .put("topK", config.topK)
        .put("rateMev", config.rateMevText)
        .put("streamStartSeconds", config.streamStartSeconds)
        .put("settlingSeconds", config.settlingSeconds)
        .put("measurementSeconds", config.measurementSeconds)
        .put("totalDurationSeconds", protocol.totalDurationUs / MICROS_PER_SECOND)
        .put("queueBufferRequestedUs", config.queueBufferUs)
        .put("queueCapacityPackets", protocol.queueCapacityPackets)
        .put("queueBufferEffectiveUs", protocol.effectiveQueueBufferUs)
        .put("requiredGate", config.requiredGate.wireName)
        .put("phaseAttribution", "oldest-selected-source-event-timestamp")
        .put("stateResetBetweenPhases", false)
        .put("nativeWarmupDispatches", 0)
        .putNullable(
            "syntheticOracleActiveTileCount",
            config.syntheticOracleActiveTiles.takeIf { it > 0 }
        )
        .put("strictValidation", config.strictValidation)
        .put("asyncTriggerTiles", config.asyncTriggerTiles)
        .put("asyncMaxAgeUs", config.asyncMaxAgeUs)
        .put("spinWaitBudgetNs", config.spinWaitBudgetNs)
        .put(
            "dispatchTrigger",
            if (config.asyncTriggerTiles > 0) "event-driven-dirty-tiles-with-age-backstop"
            else "periodic-sensor-time-microbatch"
        )
        .putNullable("rawTimingMode", RAW_TIMING_MODE.takeIf { config.rawPath != null })

    private fun wholeRunJson(metrics: SslaLiteMetrics, elapsedSeconds: Double): JSONObject =
        JSONObject()
            .put("expectedInputEvents", expectedInputEvents)
            .put("inputEvents", inputEvents.get())
            .put("acceptedEvents", acceptedEvents.get())
            .put("processedEvents", processedEvents.get())
            .put("expectedBatches", totalPacketCount)
            .put("scheduledBatches", scheduledBatches.get())
            .put("overflowEvents", overflowEvents.get())
            .put("overflowBatches", overflowBatches.get())
            .put("droppedEvents", overflowEvents.get() + metrics.droppedEvents)
            .put("droppedBatches", overflowBatches.get() + metrics.droppedBatches)
            .put("arrivalQueueDepthPackets", workQueue.size)
            .put("maxArrivalQueueDepthPackets", maxQueueDepth.get())
            .put("producerLateBatches", producerLateBatches.get())
            .put("producerCompletionLagUs", nanosToMicros(producerCompletionLagNanos.get()))
            .put(
                "observedInputRateMev",
                if (elapsedSeconds > 0.0) inputEvents.get() / elapsedSeconds / MICROS_PER_SECOND
                else 0.0
            )
            .put(
                "observedProcessedRateMev",
                if (elapsedSeconds > 0.0) processedEvents.get() / elapsedSeconds / MICROS_PER_SECOND
                else 0.0
            )

    private fun schedulerJson(metrics: SslaLiteMetrics, beforeDrain: SslaLiteMetrics?): JSONObject =
        JSONObject()
            .put("inputEvents", metrics.inputEvents)
            .put("invalidCoordinateEvents", metrics.invalidCoordinateEvents)
            .put("committedEvents", metrics.committedEvents)
            .put("dispatches", metrics.dispatches)
            .put("failedDispatches", metrics.failedDispatches)
            .put("deadlineMisses", metrics.deadlineMisses)
            .put("deadlineUs", config.deadlineUs)
            .put("wholeRunHostP50UsDiagnostic", nanosToMicros(metrics.p50HostNanos))
            .put("wholeRunHostP95UsDiagnostic", nanosToMicros(metrics.p95HostNanos))
            .put("wholeRunHostP99UsDiagnostic", nanosToMicros(metrics.p99HostNanos))
            .put("pendingDirtyTiles", metrics.pendingDirtyTiles)
            .put("pendingEvents", metrics.pendingEvents)
            .put("maxBacklogTiles", metrics.maxBacklogTiles)
            .put("maxBacklogEvents", metrics.maxBacklogEvents)
            .put("maxBacklogAgeUs", metrics.maxBacklogAgeUs)
            .put("gpuTimingSamples", metrics.gpuTimingSamples)
            .put("gpuTotalMs", metrics.totalGpuNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put("selectTotalMs", metrics.totalSelectNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put("expandTotalMs", metrics.totalExpandNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put("sortTotalMs", metrics.totalSortNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put("featureTotalMs", metrics.totalFeatureNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put("featureAllocTotalMs", metrics.totalFeatureAllocNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put("featureLoopTotalMs", metrics.totalFeatureLoopNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put("backendTotalMs", metrics.totalBackendNanos.toDouble() / NANOS_PER_MILLISECOND)
            .put(
                "backendSubmitWaitTotalMs",
                backend.submitWaitNanos.toDouble() / NANOS_PER_MILLISECOND
            )
            .put("drainDispatches", drainDispatches.get())
            .put("postDrainConservation", schedulerConservesEvents(metrics, requireEmpty = true))
            .putNullable("preDrain", beforeDrain?.let { schedulerSnapshotJson(it) })

    private fun schedulerSnapshotJson(metrics: SslaLiteMetrics): JSONObject = JSONObject()
        .put("inputEvents", metrics.inputEvents)
        .put("invalidCoordinateEvents", metrics.invalidCoordinateEvents)
        .put("committedEvents", metrics.committedEvents)
        .put("pendingEvents", metrics.pendingEvents)
        .put("pendingDirtyTiles", metrics.pendingDirtyTiles)
        .put("maxBacklogAgeUs", metrics.maxBacklogAgeUs)
        .put("conservation", schedulerConservesEvents(metrics, requireEmpty = false))

    private fun dispatchShapeJson(): JSONObject {
        val current = cachedDispatchShape.get()
        val beforeDrain = preDrainDispatchShape.get()
        return JSONObject()
            .put("observations", current.observations)
            .put("seedTilesP50", current.p50SeedTiles)
            .put("seedTilesP95", current.p95SeedTiles)
            .put("seedTilesP99", current.p99SeedTiles)
            .put("seedTilesMax", current.maxSeedTiles)
            .put("activeTilesP50", current.p50ActiveTiles)
            .put("activeTilesP95", current.p95ActiveTiles)
            .put("activeTilesP99", current.p99ActiveTiles)
            .put("activeTilesMax", current.maxActiveTiles)
            .putNullable("preDrainObservations", beforeDrain?.observations)
    }

    private fun phaseJson(snapshot: SslaLitePhaseSnapshot): JSONObject = JSONObject()
        .put("sourceTimeRange", phaseRange(snapshot.phase))
        .put("expectedEvents", snapshot.expectedEvents)
        .put("inputEvents", snapshot.inputEvents)
        .put("acceptedEvents", snapshot.acceptedEvents)
        .put("processedEvents", snapshot.processedEvents)
        .put("expectedBatches", snapshot.expectedBatches)
        .put("scheduledBatches", snapshot.scheduledBatches)
        .put("overflowEvents", snapshot.overflowEvents)
        .put("overflowBatches", snapshot.overflowBatches)
        .put("dispatches", snapshot.dispatches)
        .put("failedDispatches", snapshot.failedDispatches)
        .put("deadlineMisses", snapshot.deadlineMisses)
        .put("maxArrivalQueueDepthPackets", snapshot.maxArrivalQueueDepthPackets)
        .put("hostLatency", histogramJson(snapshot.hostLatency))
        .put("eventToLocalHeadLatency", histogramJson(snapshot.eventToLocalHeadLatency))

    private fun phaseRange(phase: SslaLiteBenchmarkPhase): String = when (phase) {
        SslaLiteBenchmarkPhase.STREAM_START -> "[0,${protocol.streamStartUs})us"
        SslaLiteBenchmarkPhase.SETTLING ->
            "[${protocol.streamStartUs},${protocol.steadyStateStartUs})us"
        SslaLiteBenchmarkPhase.STEADY_STATE ->
            "[${protocol.steadyStateStartUs},${protocol.totalDurationUs})us"
    }

    private fun histogramJson(snapshot: SslaLiteHistogramSnapshot): JSONObject = JSONObject()
        .put("definition", SslaLiteLatencyHistogram.DEFINITION)
        .put("count", snapshot.count)
        .put("p50Us", nanosToMicros(snapshot.p50Nanos))
        .put("p95Us", nanosToMicros(snapshot.p95Nanos))
        .put("p99Us", nanosToMicros(snapshot.p99Nanos))
        .put("maxUs", nanosToMicros(snapshot.maxNanos))
        .put("overflowCount", snapshot.overflowCount)

    private fun boundaryJson(boundary: SslaLiteSteadyBoundary): JSONObject = JSONObject()
        .put("captured", boundary.captured)
        .putNullable("packetIndex", boundary.packetIndex)
        .putNullable("pendingEventsBeforeFirstOffer", boundary.pendingEventsBeforeFirstOffer)
        .putNullable(
            "pendingDirtyTilesBeforeFirstOffer",
            boundary.pendingDirtyTilesBeforeFirstOffer
        )
        .put("clean", boundary.clean)

    private fun trendJson(snapshot: SslaLiteTrendSnapshot, unit: String): JSONObject = JSONObject()
        .put("definition", "steady-state-middle=[40%,60%);end=[80%,100%);endMean-middleMean")
        .put("unit", unit)
        .put("startPacket", snapshot.startPacket)
        .put("packetCount", snapshot.packetCount)
        .put("middleSamples", snapshot.middleSamples)
        .put("endSamples", snapshot.endSamples)
        .putNullable("middleMean", snapshot.middleMean)
        .putNullable("endMean", snapshot.endMean)
        .putNullable("growth", snapshot.growth)
        .put("allowedGrowth", snapshot.allowedGrowth)
        .put("withinBound", snapshot.withinBound)

    private fun pipelineLatencyJson(): JSONObject = JSONObject()
        .put("producerFill", histogramJson(producerFill.snapshot()))
        .put("producerLag", histogramJson(producerLag.snapshot()))
        .put("arrivalQueueResidence", histogramJson(queueResidence.snapshot()))
        .put("schedulerOffer", histogramJson(schedulerOffer.snapshot()))
        .put("wholeRunEventToLocalHeadDiagnostic", histogramJson(eventToLocalHead.snapshot()))

    private fun gatesJson(gates: SslaLiteBenchmarkGates): JSONObject = JSONObject()
        .put("integrity", integrityGateJson(gates.integrity))
        .put("stream-start", phaseGateJson(gates.streamStart))
        .put("steady-state", phaseGateJson(gates.steadyState))
        .put("strictCombinedPassed", gates.strictCombinedPassed)
        .put("requested", gates.requestedGate.wireName)
        .put("requestedPassed", gates.requestedGatePassed)

    private fun integrityGateJson(gate: SslaLiteIntegrityGate): JSONObject = JSONObject()
        .put("evaluated", gate.evaluated)
        .put("exactEventProduction", gate.exactEventProduction)
        .put("exactBatchProduction", gate.exactBatchProduction)
        .put("allProducedEventsProcessed", gate.allProducedEventsProcessed)
        .put("zeroOverflowDropOrDispatchFailure", gate.zeroOverflowDropOrDispatchFailure)
        .put("preDrainEventConservation", gate.preDrainEventConservation)
        .put("postDrainEventConservation", gate.postDrainEventConservation)
        .put("explicitDrainFinished", gate.explicitDrainFinished)
        .put("failureFree", gate.failureFree)
        .put("passed", gate.passed)

    private fun phaseGateJson(gate: SslaLitePhaseGate): JSONObject = JSONObject()
        .put("evaluated", gate.evaluated)
        .put("hostP95WithinDeadline", gate.hostP95WithinDeadline)
        .put("localHeadP95Within15Ms", gate.localHeadP95Within15Ms)
        .put("exactEventProduction", gate.exactEventProduction)
        .put("exactBatchProduction", gate.exactBatchProduction)
        .put("allProducedEventsProcessed", gate.allProducedEventsProcessed)
        .put("zeroOverflowOrDispatchFailure", gate.zeroOverflowOrDispatchFailure)
        .put("schedulerBacklogTrendWithinBound", gate.schedulerBacklogTrendWithinBound)
        .put("arrivalQueueTrendWithinBound", gate.arrivalQueueTrendWithinBound)
        .put("passed", gate.passed)

    /** Number of uniform events with timestamp strictly before elapsedNanos. */
    private fun eventsBeforeElapsedNanos(elapsedNanos: Long): Long {
        val seconds = elapsedNanos / NANOS_PER_SECOND
        val remainder = elapsedNanos % NANOS_PER_SECOND
        return Math.addExact(
            Math.multiplyExact(seconds, config.rateEventsPerSecond),
            if (remainder == 0L) 0L else ceilDiv(
                Math.multiplyExact(remainder, config.rateEventsPerSecond),
                NANOS_PER_SECOND
            )
        )
    }

    private fun waitUntil(targetNanos: Long) {
        while (!Thread.currentThread().isInterrupted) {
            val remaining = targetNanos - SystemClock.elapsedRealtimeNanos()
            if (remaining <= 0L) return
            LockSupport.parkNanos(minOf(remaining, PRODUCER_MAX_PARK_NANOS))
        }
    }

    private fun sha256File(file: File): String {
        require(file.isFile && file.canRead()) { "APK is not readable: ${file.absolutePath}" }
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(APK_HASH_BUFFER_BYTES)
        file.inputStream().buffered().use { input ->
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                if (count > 0) digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { byte ->
            "%02x".format(byte.toInt() and 0xFF)
        }
    }

    private interface SpatialSource {
        val description: String
        fun packedXyp(eventOrdinal: Long): Int
    }

    private class SyntheticSpatialSource(
        private val config: SslaLiteConfig,
        oracleActiveTileCount: Int
    ) : SpatialSource {
        private val oracleEnabled = oracleActiveTileCount > 0
        private val activeTileCount = oracleActiveTileCount.takeIf { it > 0 } ?: config.tileCount
        private val oracleActiveTiles = if (oracleEnabled) {
            deterministicTilePermutation(config.tileCount).copyOf(activeTileCount)
        } else {
            IntArray(0)
        }

        init {
            require(activeTileCount in 1..config.tileCount)
        }

        override val description: String = if (!oracleEnabled) {
            "deterministic-synthetic-v1"
        } else {
            "deterministic-controlled-support-oracle-v1:" +
                "N=$activeTileCount:balanced-round-robin:fixed-dispersed-nested-prefix:" +
                "active-set-sha256=${activeSetSha256()}"
        }

        override fun packedXyp(eventOrdinal: Long): Int {
            val mixed = mix64(eventOrdinal)
            if (!oracleEnabled) {
                val x = ((mixed ushr 1) % config.sensorWidth.toLong()).toInt()
                val y = ((mixed ushr 22) % config.sensorHeight.toLong()).toInt()
                return (x shl 11) or (y shl 1) or (mixed and 1L).toInt()
            }
            val activeIndex = (eventOrdinal % activeTileCount).toInt()
            val tileIndex = oracleActiveTiles[activeIndex]
            val tileX = tileIndex % config.tilesX
            val tileY = tileIndex / config.tilesX
            val tileWidth = minOf(config.tileSize, config.sensorWidth - tileX * config.tileSize)
            val tileHeight = minOf(config.tileSize, config.sensorHeight - tileY * config.tileSize)
            val x = tileX * config.tileSize + ((mixed ushr 22) % tileWidth).toInt()
            val y = tileY * config.tileSize + ((mixed ushr 43) % tileHeight).toInt()
            return (x shl 11) or (y shl 1) or (mixed and 1L).toInt()
        }

        private fun activeSetSha256(): String {
            val digest = MessageDigest.getInstance("SHA-256")
            for (tileIndex in oracleActiveTiles) {
                digest.update((tileIndex ushr 24).toByte())
                digest.update((tileIndex ushr 16).toByte())
                digest.update((tileIndex ushr 8).toByte())
                digest.update(tileIndex.toByte())
            }
            return digest.digest().joinToString("") { byte ->
                "%02x".format(byte.toInt() and 0xFF)
            }
        }

        companion object {
            private fun deterministicTilePermutation(tileCount: Int): IntArray {
                val permutation = IntArray(tileCount) { it }
                for (index in permutation.lastIndex downTo 1) {
                    val mixed = mix64(index.toLong() xor ORACLE_TILE_SHUFFLE_SEED)
                    val swapIndex = ((mixed ushr 1) % (index + 1L)).toInt()
                    val swap = permutation[index]
                    permutation[index] = permutation[swapIndex]
                    permutation[swapIndex] = swap
                }
                return permutation
            }

            private fun mix64(value: Long): Long {
                var mixed = value + GOLDEN_GAMMA
                mixed = (mixed xor (mixed ushr 30)) * MIX_MULTIPLIER_1
                mixed = (mixed xor (mixed ushr 27)) * MIX_MULTIPLIER_2
                return mixed xor (mixed ushr 31)
            }
        }
    }

    private class RawSpatialSource(
        private val samples: IntArray,
        rawName: String
    ) : SpatialSource {
        override val description: String = "raw-spatial-retimed:$rawName:${samples.size}events"

        override fun packedXyp(eventOrdinal: Long): Int =
            samples[(eventOrdinal % samples.size).toInt()]

        companion object {
            fun load(file: File, config: SslaLiteConfig): RawSpatialSource {
                require(file.isFile && file.canRead()) {
                    "RAW path is not readable: ${file.absolutePath}"
                }
                val samples = IntArray(RAW_SAMPLE_LIMIT)
                var sampleCount = 0
                val decoder = Evt3Decoder()
                val bytes = ByteArray(RAW_READ_BYTES)
                val decodedXyp = IntArray(RAW_MAX_DECODED_EVENTS)
                val decodedTs = IntArray(RAW_MAX_DECODED_EVENTS)
                RandomAccessFile(file, "r").use { raw ->
                    raw.seek(findRawDataOffset(raw))
                    while (sampleCount < samples.size) {
                        var byteCount = raw.read(bytes)
                        if (byteCount <= 0) break
                        if ((byteCount and 1) != 0) {
                            raw.seek(raw.filePointer - 1L)
                            byteCount--
                        }
                        val decoded = decoder.decode(bytes, byteCount, decodedXyp, decodedTs)
                        for (index in 0 until decoded) {
                            val packed = decodedXyp[index]
                            val x = packed ushr 11
                            val y = (packed ushr 1) and 0x03FF
                            if (x in 0 until config.sensorWidth &&
                                y in 0 until config.sensorHeight
                            ) {
                                samples[sampleCount++] = packed
                                if (sampleCount == samples.size) break
                            }
                        }
                    }
                }
                require(sampleCount > 0) { "RAW file contains no decodable in-range EVT3 events" }
                return RawSpatialSource(samples.copyOf(sampleCount), file.name)
            }

            private fun findRawDataOffset(raw: RandomAccessFile): Long {
                val headerLength = minOf(raw.length(), RAW_HEADER_SCAN_BYTES.toLong()).toInt()
                val header = ByteArray(headerLength)
                raw.seek(0L)
                raw.readFully(header)
                val marker = "% end\n".toByteArray(Charsets.US_ASCII)
                outer@ for (start in 0..header.size - marker.size) {
                    for (index in marker.indices) {
                        if (header[start + index] != marker[index]) continue@outer
                    }
                    return (start + marker.size).toLong()
                }
                return 0L
            }
        }
    }

    private class EventPacket(capacity: Int) {
        val packedXyp = IntArray(capacity)
        val timestampsUs = IntArray(capacity)
        var count: Int = 0
        var packetIndex: Long = 0L
        var phase: SslaLiteBenchmarkPhase = SslaLiteBenchmarkPhase.STREAM_START
        var publishedNanos: Long = 0L
    }

    private data class BatterySnapshot(
        val thermalStatus: Int,
        val thermalStatusName: String,
        val temperatureC: Double?,
        val status: Int,
        val statusName: String,
        val plugged: Int,
        val pluggedName: String,
        val chargingOrFull: Boolean,
        val currentMicroamps: Long?,
        val voltageMillivolts: Int?,
        val terminalPowerProxyMilliwatts: Double?
    ) {
        fun toJson(): JSONObject = JSONObject()
            .put("thermalStatus", thermalStatus)
            .put("thermalStatusName", thermalStatusName)
            .putNullable("temperatureC", temperatureC)
            .put("status", status)
            .put("statusName", statusName)
            .put("plugged", plugged)
            .put("pluggedName", pluggedName)
            .put("chargingOrFull", chargingOrFull)
            .putNullable("terminalCurrentMicroamps", currentMicroamps)
            .putNullable("terminalVoltageMillivolts", voltageMillivolts)
            .putNullable("terminalPowerProxyMilliwatts", terminalPowerProxyMilliwatts)

        companion object {
            fun read(context: Context): BatterySnapshot {
                val power = context.getSystemService(PowerManager::class.java)
                val thermal = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    power?.currentThermalStatus ?: UNKNOWN_THERMAL_STATUS
                } else {
                    UNKNOWN_THERMAL_STATUS
                }
                val batteryManager = context.getSystemService(BatteryManager::class.java)
                val current = batteryManager
                    ?.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
                    ?.takeUnless { it == Long.MIN_VALUE }
                val sticky = context.registerReceiver(
                    null,
                    IntentFilter(Intent.ACTION_BATTERY_CHANGED)
                )
                val temperatureDeciC = sticky
                    ?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
                    ?.takeIf { it >= 0 }
                val status = sticky?.getIntExtra(
                    BatteryManager.EXTRA_STATUS,
                    BatteryManager.BATTERY_STATUS_UNKNOWN
                ) ?: BatteryManager.BATTERY_STATUS_UNKNOWN
                val plugged = sticky?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
                val voltage = sticky?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1)
                    ?.takeIf { it > 0 }
                val terminalPowerProxy = if (current != null && voltage != null) {
                    abs(current.toDouble()) * voltage / 1_000_000.0
                } else {
                    null
                }
                return BatterySnapshot(
                    thermalStatus = thermal,
                    thermalStatusName = thermalStatusName(thermal),
                    temperatureC = temperatureDeciC?.div(10.0),
                    status = status,
                    statusName = batteryStatusName(status),
                    plugged = plugged,
                    pluggedName = batteryPluggedName(plugged),
                    chargingOrFull = status == BatteryManager.BATTERY_STATUS_CHARGING ||
                        status == BatteryManager.BATTERY_STATUS_FULL,
                    currentMicroamps = current,
                    voltageMillivolts = voltage,
                    terminalPowerProxyMilliwatts = terminalPowerProxy
                )
            }

            private fun thermalStatusName(status: Int): String = when (status) {
                PowerManager.THERMAL_STATUS_NONE -> "none"
                PowerManager.THERMAL_STATUS_LIGHT -> "light"
                PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
                PowerManager.THERMAL_STATUS_SEVERE -> "severe"
                PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
                PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
                PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
                else -> "unavailable"
            }

            private fun batteryStatusName(status: Int): String = when (status) {
                BatteryManager.BATTERY_STATUS_CHARGING -> "charging"
                BatteryManager.BATTERY_STATUS_DISCHARGING -> "discharging"
                BatteryManager.BATTERY_STATUS_FULL -> "full"
                BatteryManager.BATTERY_STATUS_NOT_CHARGING -> "not-charging"
                else -> "unknown"
            }

            private fun batteryPluggedName(plugged: Int): String {
                if (plugged == 0) return "battery"
                val sources = ArrayList<String>(4)
                if (plugged and BatteryManager.BATTERY_PLUGGED_AC != 0) sources += "ac"
                if (plugged and BatteryManager.BATTERY_PLUGGED_USB != 0) sources += "usb"
                if (plugged and BatteryManager.BATTERY_PLUGGED_WIRELESS != 0) {
                    sources += "wireless"
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                    plugged and BatteryManager.BATTERY_PLUGGED_DOCK != 0
                ) {
                    sources += "dock"
                }
                return sources.takeIf { it.isNotEmpty() }?.joinToString("+") ?: "unknown"
            }
        }
    }

    companion object {
        private const val NANOS_PER_MICROSECOND = 1_000L
        private const val NANOS_PER_MILLISECOND = 1_000_000L
        private const val NANOS_PER_SECOND = 1_000_000_000L
        private const val START_LEAD_NANOS = 250_000_000L
        private const val REPORT_POLL_NANOS = 50_000_000L
        private const val PRODUCER_MAX_PARK_NANOS = 250_000L
        private const val PRODUCER_COMPLETION_LAG_LIMIT_NANOS = 100_000_000L
        private const val WORKER_POLL_MILLIS = 50L
        private const val THREAD_JOIN_TIMEOUT_MILLIS = 5_000L
        private const val HARD_TIMEOUT_GRACE_SECONDS = 120L
        private const val HARD_TIMEOUT_GRACE_NANOS =
            HARD_TIMEOUT_GRACE_SECONDS * NANOS_PER_SECOND
        private const val EVENT_CAPACITY_HEADROOM = 2L
        private const val BACKLOG_BOUND_CYCLES = 4L
        private const val JSONL_BUFFER_BYTES = 64 * 1_024
        private const val APK_HASH_BUFFER_BYTES = 256 * 1_024
        private const val RAW_SAMPLE_LIMIT = 1_000_000
        private const val RAW_READ_BYTES = 16 * 1_024
        private const val RAW_MAX_DECODED_EVENTS = 150_000
        private const val RAW_HEADER_SCAN_BYTES = 4 * 1_024
        private const val UNKNOWN_THERMAL_STATUS = -1
        private const val RAW_TIMING_MODE = "spatial-only-uniform-retime"
        private const val GOLDEN_GAMMA = -7046029254386353131L
        private const val MIX_MULTIPLIER_1 = -4658895280553007687L
        private const val MIX_MULTIPLIER_2 = -7723592293110705685L
        private const val ORACLE_TILE_SHUFFLE_SEED = 0x53534C414F524143L

        private fun ceilDiv(numerator: Long, denominator: Long): Long =
            1L + (numerator - 1L) / denominator

        private fun updateMaximum(target: AtomicInteger, candidate: Int) {
            var observed = target.get()
            while (candidate > observed && !target.compareAndSet(observed, candidate)) {
                observed = target.get()
            }
        }

        private fun nanosToMicros(nanos: Long): Double =
            nanos.toDouble() / NANOS_PER_MICROSECOND

        private fun JSONObject.putNullable(name: String, value: Any?): JSONObject =
            put(name, value ?: JSONObject.NULL)
    }
}

private const val MICROS_PER_SECOND = 1_000_000L
