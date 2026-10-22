package com.example.handyevent

import kotlin.math.ceil

/** Output behavior for the RAW-playback feasibility benchmark. */
enum class MlpfPlaybackMode {
    /** Do not execute MLPF. This is the playback-cost baseline. */
    BYPASS,

    /** Execute MLPF and collect metrics, but render every input event. */
    SHADOW,

    /** Execute MLPF and render only events classified as signal. */
    FILTER;

    fun next(): MlpfPlaybackMode = entries[(ordinal + 1) % entries.size]
}

data class MlpfDenoiserMetrics(
    val inputEvents: Long = 0L,
    val acceptedEvents: Long = 0L,
    val rejectedEvents: Long = 0L,
    val invalidCoordinateEvents: Long = 0L,
    val timestampRegressions: Long = 0L,
    val processingNanos: Long = 0L,
    val lastBatchNanos: Long = 0L,
    val maxBatchNanos: Long = 0L,
    val p50BatchNanos: Long = 0L,
    val p95BatchNanos: Long = 0L,
    val observedSensorTimeUs: Long = 0L
) {
    val retentionRatio: Double
        get() = if (inputEvents == 0L) 0.0 else acceptedEvents.toDouble() / inputEvents

    /** Pure denoiser throughput; file IO, pacing, and rendering are excluded. */
    val processingMevPerSecond: Double
        get() = if (processingNanos == 0L) 0.0 else inputEvents * 1_000.0 / processingNanos

    /** Sensor-time covered divided by denoiser compute time. Values >= 1 can keep up. */
    val realtimeFactor: Double
        get() = if (processingNanos == 0L) 0.0
        else observedSensorTimeUs * 1_000.0 / processingNanos
}

/**
 * Stateful, causal, event-by-event port of the 7x7/10-hidden-unit quantized MLPF.
 *
 * This deliberately does not use ONNX Runtime: the network has only 1,001 parameters,
 * while its persistent timestamp/polarity image and per-event neighborhood gather are
 * the operations the phone feasibility test needs to measure. All event processing is
 * allocation-free after construction.
 *
 * Feature order follows the upstream jAER implementation: x is the outer neighborhood
 * loop, y is the inner loop; 49 ages are followed by 49 signed polarities. Every valid
 * input event updates persistent state after classification, including rejected events.
 */
class MlpfEventDenoiser(
    val width: Int,
    val height: Int,
    private val thresholdLogitNumerator128: Int = 0,
    private val nanoTime: () -> Long = System::nanoTime
) {
    companion object {
        private const val PATCH_RADIUS = 3
        private const val PATCH_WIDTH = 7
        private const val PATCH_PIXELS = PATCH_WIDTH * PATCH_WIDTH
        private const val CENTER_PATCH_INDEX = PATCH_PIXELS / 2
        private const val TIMESTAMP_SHIFT = 10
        private const val TAU_TICKS = 64
        private const val NO_TIMESTAMP = Int.MIN_VALUE
        private const val LATENCY_SAMPLE_COUNT = 256
    }

    private val pixelCount: Int
    private val lastTimestampTicks: IntArray
    private val lastPolarity: ByteArray
    private val hiddenAccumulator64 = IntArray(MlpfModelWeights.HIDDEN_COUNT)
    private val batchLatencyNanos = LongArray(LATENCY_SAMPLE_COUNT)

    private var inputEvents = 0L
    private var acceptedEvents = 0L
    private var invalidCoordinateEvents = 0L
    private var timestampRegressions = 0L
    private var processingNanos = 0L
    private var lastBatchNanos = 0L
    private var maxBatchNanos = 0L
    private var latencySamplesWritten = 0L
    private var observedSensorTimeUs = 0L
    private var previousInputTimestampUs = NO_TIMESTAMP

    init {
        require(width > 0 && height > 0) { "Sensor geometry must be positive" }
        val pixels = width.toLong() * height.toLong()
        require(pixels <= Int.MAX_VALUE) { "Sensor geometry is too large" }
        pixelCount = pixels.toInt()
        lastTimestampTicks = IntArray(pixelCount) { NO_TIMESTAMP }
        lastPolarity = ByteArray(pixelCount)
    }

    /** Clears persistent event state and all benchmark counters. */
    @Synchronized
    fun reset() {
        clearPersistentState()
        inputEvents = 0L
        acceptedEvents = 0L
        invalidCoordinateEvents = 0L
        timestampRegressions = 0L
        processingNanos = 0L
        lastBatchNanos = 0L
        maxBatchNanos = 0L
        latencySamplesWritten = 0L
        batchLatencyNanos.fill(0L)
        observedSensorTimeUs = 0L
        previousInputTimestampUs = NO_TIMESTAMP
    }

    /**
     * Processes [count] events in causal array order.
     *
     * When [emitAcceptedOnly] is true, accepted events are compacted in place from
     * [offset] and the returned value is the compacted count. Later, not-yet-processed
     * array elements are never overwritten. In shadow mode the arrays are unchanged.
     */
    @Synchronized
    fun filterInPlace(
        xyp: IntArray,
        timestampsUs: IntArray,
        count: Int,
        offset: Int = 0,
        emitAcceptedOnly: Boolean = true
    ): Int {
        require(offset >= 0 && count >= 0)
        require(offset.toLong() + count <= minOf(xyp.size, timestampsUs.size).toLong())
        if (count == 0) return 0

        val startedNanos = nanoTime()
        var writeIndex = offset
        val end = offset + count
        for (readIndex in offset until end) {
            val packed = xyp[readIndex]
            val timestampUs = timestampsUs[readIndex]
            accountForTimestamp(timestampUs)
            inputEvents++

            val x = packed ushr 11
            val y = (packed ushr 1) and 0x03FF
            if (x !in 0 until width || y !in 0 until height) {
                invalidCoordinateEvents++
                continue
            }

            val currentPolarity = if ((packed and 1) == 1) 1 else -1
            val currentPolarityEighths = if (currentPolarity > 0) 7 else -8
            val currentTick = timestampUs ushr TIMESTAMP_SHIFT
            val logitNumerator = classifyEvent(
                x = x,
                y = y,
                currentTick = currentTick,
                currentPolarityEighths = currentPolarityEighths
            )
            val accepted = logitNumerator >= thresholdLogitNumerator128

            // The original causal filter updates the TPI after classification, even
            // when the current event is rejected as noise.
            val pixelIndex = y * width + x
            lastTimestampTicks[pixelIndex] = currentTick
            lastPolarity[pixelIndex] = currentPolarity.toByte()

            if (accepted) {
                acceptedEvents++
                if (emitAcceptedOnly) {
                    xyp[writeIndex] = packed
                    timestampsUs[writeIndex] = timestampUs
                    writeIndex++
                }
            }
        }

        val elapsedNanos = (nanoTime() - startedNanos).coerceAtLeast(0L)
        processingNanos += elapsedNanos
        lastBatchNanos = elapsedNanos
        maxBatchNanos = maxOf(maxBatchNanos, elapsedNanos)
        batchLatencyNanos[(latencySamplesWritten % LATENCY_SAMPLE_COUNT).toInt()] = elapsedNanos
        latencySamplesWritten++

        return if (emitAcceptedOnly) writeIndex - offset else count
    }

    @Synchronized
    fun metricsSnapshot(): MlpfDenoiserMetrics {
        val sampleCount = minOf(latencySamplesWritten, LATENCY_SAMPLE_COUNT.toLong()).toInt()
        val sortedSamples = LongArray(sampleCount)
        for (index in 0 until sampleCount) sortedSamples[index] = batchLatencyNanos[index]
        sortedSamples.sort()

        return MlpfDenoiserMetrics(
            inputEvents = inputEvents,
            acceptedEvents = acceptedEvents,
            rejectedEvents = inputEvents - acceptedEvents - invalidCoordinateEvents,
            invalidCoordinateEvents = invalidCoordinateEvents,
            timestampRegressions = timestampRegressions,
            processingNanos = processingNanos,
            lastBatchNanos = lastBatchNanos,
            maxBatchNanos = maxBatchNanos,
            p50BatchNanos = percentile(sortedSamples, 0.50),
            p95BatchNanos = percentile(sortedSamples, 0.95),
            observedSensorTimeUs = observedSensorTimeUs
        )
    }

    /** Visible to unit tests so the packed official weights have reference-vector coverage. */
    internal fun classifyQuantizedFeatures(inputEighths: IntArray): Int {
        require(inputEighths.size == MlpfModelWeights.INPUT_COUNT)
        initializeHiddenAccumulators()
        for (inputIndex in inputEighths.indices) {
            addFeature(inputIndex, inputEighths[inputIndex])
        }
        return finishOutputLogitNumerator128()
    }

    private fun classifyEvent(
        x: Int,
        y: Int,
        currentTick: Int,
        currentPolarityEighths: Int
    ): Int {
        initializeHiddenAccumulators()
        var patchIndex = 0
        for (dx in -PATCH_RADIUS..PATCH_RADIUS) {
            val patchX = x + dx
            for (dy in -PATCH_RADIUS..PATCH_RADIUS) {
                val patchY = y + dy
                var ageEighths = 0
                var polarityEighths = 0

                if (patchX in 0 until width && patchY in 0 until height) {
                    val stateIndex = patchY * width + patchX
                    val previousTick = lastTimestampTicks[stateIndex]
                    val deltaTicks = if (previousTick == NO_TIMESTAMP) Long.MAX_VALUE
                    else currentTick.toLong() - previousTick.toLong()
                    val recent = deltaTicks in 0 until TAU_TICKS.toLong()
                    if (recent) {
                        ageEighths = quantizeAgeToSignedEighths(deltaTicks.toInt())
                        polarityEighths = when {
                            patchIndex == CENTER_PATCH_INDEX -> currentPolarityEighths
                            lastPolarity[stateIndex] > 0 -> 7
                            lastPolarity[stateIndex] < 0 -> -8
                            else -> 0
                        }
                    } else if (patchIndex == CENTER_PATCH_INDEX) {
                        polarityEighths = currentPolarityEighths
                    }
                }

                addFeature(patchIndex, ageEighths)
                addFeature(PATCH_PIXELS + patchIndex, polarityEighths)
                patchIndex++
            }
        }
        return finishOutputLogitNumerator128()
    }

    private fun initializeHiddenAccumulators() {
        for (hidden in 0 until MlpfModelWeights.HIDDEN_COUNT) {
            // bias/8 expressed using the dense accumulator's /64 scale.
            hiddenAccumulator64[hidden] = MlpfModelWeights.hiddenBiasEighths[hidden] * 8
        }
    }

    private fun addFeature(inputIndex: Int, valueEighths: Int) {
        if (valueEighths == 0) return
        val start = MlpfModelWeights.inputEdgeOffsets[inputIndex]
        val end = MlpfModelWeights.inputEdgeOffsets[inputIndex + 1]
        for (edge in start until end) {
            val hidden = MlpfModelWeights.hiddenIndices[edge].toInt()
            hiddenAccumulator64[hidden] +=
                valueEighths * MlpfModelWeights.hiddenWeightEighths[edge].toInt()
        }
    }

    private fun finishOutputLogitNumerator128(): Int {
        // quantized_relu(4, 0): unsigned sixteenths, clipped to [0, 15/16].
        var outputNumerator128 = MlpfModelWeights.OUTPUT_BIAS_EIGHTHS * 16
        for (hidden in 0 until MlpfModelWeights.HIDDEN_COUNT) {
            val accumulator = hiddenAccumulator64[hidden]
            val hiddenSixteenths = if (accumulator <= 0) 0
            else roundHalfEvenPositive(accumulator, 4).coerceAtMost(15)
            outputNumerator128 +=
                hiddenSixteenths * MlpfModelWeights.outputWeightEighths[hidden]
        }
        return outputNumerator128
    }

    private fun quantizeAgeToSignedEighths(deltaTicks: Int): Int {
        // QKeras quantized_bits(4, 0): round to 1/8, with +1 clipped to +7/8.
        val numerator = (TAU_TICKS - deltaTicks) * 8
        return roundHalfEvenPositive(numerator, TAU_TICKS).coerceIn(0, 7)
    }

    private fun accountForTimestamp(timestampUs: Int) {
        val previous = previousInputTimestampUs
        if (previous != NO_TIMESTAMP) {
            if (timestampUs < previous) {
                // Decoder/file rewind or signed-Int wrap: never let future state leak
                // into an earlier causal segment.
                clearPersistentState()
                timestampRegressions++
            } else {
                observedSensorTimeUs += timestampUs.toLong() - previous.toLong()
            }
        }
        previousInputTimestampUs = timestampUs
    }

    private fun clearPersistentState() {
        lastTimestampTicks.fill(NO_TIMESTAMP)
        lastPolarity.fill(0)
        hiddenAccumulator64.fill(0)
    }

    private fun percentile(sorted: LongArray, fraction: Double): Long {
        if (sorted.isEmpty()) return 0L
        val rank = ceil(fraction * sorted.size).toInt().coerceIn(1, sorted.size)
        return sorted[rank - 1]
    }

    /** TensorFlow round semantics for non-negative rational values: ties to even. */
    private fun roundHalfEvenPositive(numerator: Int, denominator: Int): Int {
        require(numerator >= 0 && denominator > 0)
        val quotient = numerator / denominator
        val remainderTwice = (numerator % denominator) * 2
        return when {
            remainderTwice < denominator -> quotient
            remainderTwice > denominator -> quotient + 1
            quotient and 1 == 0 -> quotient
            else -> quotient + 1
        }
    }
}
