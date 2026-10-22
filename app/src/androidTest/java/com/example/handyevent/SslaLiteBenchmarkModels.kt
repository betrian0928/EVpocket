package com.example.handyevent

import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.math.BigDecimal
import java.math.RoundingMode

private const val SCHEDULER_LATENCY_HISTOGRAM_MAX_US = 100_000

/** Parsed, versioned instrumentation contract for the device benchmark. */
internal data class SslaLiteBenchmarkConfig(
    val microBatchUs: Long,
    val deadlineUs: Long,
    val topK: Int,
    val rateEventsPerSecond: Long,
    val rateMevText: String,
    val streamStartSeconds: Long,
    val settlingSeconds: Long,
    val measurementSeconds: Long,
    val queueBufferUs: Long,
    val requiredGate: SslaLiteRequiredGate,
    val sensorWidth: Int,
    val sensorHeight: Int,
    val tileSize: Int,
    val stateChannels: Int,
    val layerCount: Int,
    /** Zero keeps the periodic dispatch trigger; positive makes dispatch event-driven. */
    val asyncTriggerTiles: Int,
    val asyncMaxAgeUs: Long,
    val spinWaitBudgetNs: Long,
    /** Zero selects the full-frame source; positive values enable an oracle sparse surrogate. */
    val syntheticOracleActiveTiles: Int,
    /**
     * False relaxes the backend's per-element upload/readback contract checks. They cost a
     * full scalar pass over the upload on every dispatch, which is measurable at MOS_S
     * shapes, so a throughput run may relax them -- and the JSONL records that it did, since
     * a latency number means something different under each setting.
     */
    val strictValidation: Boolean,
    val rawPath: String?,
    val outputName: String
) {
    /**
     * Single source of truth for the scheduler geometry. Both the harness and the device test
     * need it; building it twice would let their tile counts drift apart silently.
     */
    val schedulerConfig = SslaLiteConfig(
        sensorWidth = sensorWidth,
        sensorHeight = sensorHeight,
        tileSize = tileSize,
        microBatchUs = microBatchUs,
        topK = topK,
        deadlineUs = deadlineUs,
        asyncTriggerTiles = asyncTriggerTiles,
        asyncMaxAgeUs = asyncMaxAgeUs,
        latencyHistogramMaxUs = SCHEDULER_LATENCY_HISTOGRAM_MAX_US
    )

    val protocol = SslaLiteBenchmarkProtocol(
        microBatchUs = microBatchUs,
        deadlineUs = deadlineUs,
        streamStartSeconds = streamStartSeconds,
        settlingSeconds = settlingSeconds,
        measurementSeconds = measurementSeconds,
        queueBufferUs = queueBufferUs
    )

    init {
        // Bounds follow the configured geometry rather than the 80x45 default grid, so a
        // stride-1 patch layout (MOS_S stage 1 needs ~34k active patches) is expressible.
        require(topK in 1..schedulerConfig.tileCount) {
            "topK must be in 1..${schedulerConfig.tileCount} for this geometry"
        }
        require(stateChannels in 1..1_024) { "stateChannels must be in 1..1024" }
        require(layerCount in 1..16) { "layerCount must be in 1..16" }
        require(rateEventsPerSecond in 1L..2_000_000L) {
            "rateMev must resolve to 1..2000000 events/s"
        }
        require(syntheticOracleActiveTiles in 0..schedulerConfig.tileCount) {
            "syntheticOracleActiveTiles must be in 0..${schedulerConfig.tileCount}"
        }
        require(rawPath == null || syntheticOracleActiveTiles == 0) {
            "RAW and synthetic oracle active-tile sources are mutually exclusive"
        }
        require(outputName.matches(Regex("[A-Za-z0-9._-]{1,180}"))) {
            "outputName may contain only A-Z, a-z, 0-9, dot, underscore, and dash"
        }
    }

    companion object {
        fun fromInstrumentationArgs(): SslaLiteBenchmarkConfig {
            val args = InstrumentationRegistry.getArguments()
            require(!args.containsKey("durationSeconds")) {
                "durationSeconds belongs to schema v3; use streamStartSeconds, " +
                    "settlingSeconds, and measurementSeconds"
            }
            require(!args.containsKey("queueCapacity")) {
                "queueCapacity belongs to schema v3; use queueBufferUs"
            }
            val microBatchUs = args.getString("microBatchUs", "1000").toLong()
            val configuredDeadlineUs = args.getString("deadlineUs", "0").toLong()
            val rateText = args.getString("rateMev", "0.5").trim()
            val rate = BigDecimal(rateText)
                .movePointRight(6)
                .setScale(0, RoundingMode.UNNECESSARY)
                .longValueExact()
            return SslaLiteBenchmarkConfig(
                microBatchUs = microBatchUs,
                deadlineUs = configuredDeadlineUs.takeIf { it > 0L } ?: microBatchUs,
                topK = args.getString("topK", "64").toInt(),
                rateEventsPerSecond = rate,
                rateMevText = rateText,
                streamStartSeconds = args.getString("streamStartSeconds", "1").toLong(),
                settlingSeconds = args.getString("settlingSeconds", "9").toLong(),
                measurementSeconds = args.getString("measurementSeconds", "60").toLong(),
                queueBufferUs = args.getString("queueBufferUs", "160000").toLong(),
                requiredGate = SslaLiteRequiredGate.parse(
                    args.getString("requiredGate", "both")
                ),
                sensorWidth = args.getString("sensorWidth", "1280").toInt(),
                sensorHeight = args.getString("sensorHeight", "720").toInt(),
                tileSize = args.getString("tileSize", "16").toInt(),
                stateChannels = args.getString("stateChannels", "32").toInt(),
                layerCount = args.getString("layerCount", "3").toInt(),
                asyncTriggerTiles = args.getString("asyncTriggerTiles", "0").toInt(),
                asyncMaxAgeUs = args.getString("asyncMaxAgeUs", microBatchUs.toString()).toLong(),
                spinWaitBudgetNs = args.getString("spinWaitBudgetNs", "0").toLong(),
                syntheticOracleActiveTiles =
                    args.getString("syntheticOracleActiveTiles", "0").toInt(),
                strictValidation =
                    !args.getString("strictValidation", "true").equals("false", true),
                rawPath = args.getString("rawPath")?.trim()?.takeIf { it.isNotEmpty() },
                outputName = args.getString("outputName", "ssla-lite-benchmark-v4").trim()
            )
        }
    }
}

internal data class SslaLiteSteadyBoundary(
    val captured: Boolean,
    val packetIndex: Long?,
    val pendingEventsBeforeFirstOffer: Long?,
    val pendingDirtyTilesBeforeFirstOffer: Int?,
    val clean: Boolean
)

internal data class SslaLiteIntegrityGate(
    val evaluated: Boolean,
    val exactEventProduction: Boolean,
    val exactBatchProduction: Boolean,
    val allProducedEventsProcessed: Boolean,
    val zeroOverflowDropOrDispatchFailure: Boolean,
    val preDrainEventConservation: Boolean,
    val postDrainEventConservation: Boolean,
    val explicitDrainFinished: Boolean,
    val failureFree: Boolean,
    val passed: Boolean
)

internal data class SslaLiteBenchmarkGates(
    val integrity: SslaLiteIntegrityGate,
    val streamStart: SslaLitePhaseGate,
    val steadyState: SslaLitePhaseGate,
    val strictCombinedPassed: Boolean,
    val requestedGate: SslaLiteRequiredGate,
    val requestedGatePassed: Boolean
)

internal data class SslaLiteBenchmarkResult(
    val outputFile: File,
    val expectedInputEvents: Long,
    val inputEvents: Long,
    val acceptedEvents: Long,
    val processedEvents: Long,
    val scheduledBatches: Long,
    val expectedBatches: Long,
    val overflowEvents: Long,
    val overflowBatches: Long,
    val producerLateBatches: Long,
    val preDrainMetrics: SslaLiteMetrics?,
    val schedulerMetrics: SslaLiteMetrics,
    val streamStart: SslaLitePhaseSnapshot,
    val settling: SslaLitePhaseSnapshot,
    val steadyState: SslaLitePhaseSnapshot,
    val steadyBoundary: SslaLiteSteadyBoundary,
    val schedulerBacklogTrend: SslaLiteTrendSnapshot,
    val arrivalQueueTrend: SslaLiteTrendSnapshot,
    val backlogCycleUs: Long,
    val backlogAgeBoundUs: Long,
    val pendingEventsBound: Long,
    val backlogWithinBound: Boolean,
    val gates: SslaLiteBenchmarkGates,
    /** False means a worker may still be inside the backend, so close must be skipped. */
    val backendCloseSafe: Boolean,
    val protocolViolation: String?,
    val failure: String?
)
