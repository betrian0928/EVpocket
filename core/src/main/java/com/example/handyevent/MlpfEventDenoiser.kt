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
 *
 * A verdict is read off tables rather than by running the sparse first layer edge by edge (2026-12-11). A patch
 * pixel feeds the network two features, its age (eighths 0..7) and its polarity (+7 or -8 eighths), so the pair
 * takes 16 values and its whole contribution to the ten hidden sums can be tabulated per patch position. The ten
 * sums ride in three Longs, four 16-bit lanes each, every lane offset by 2^15 so that none borrows from the next
 * (a sum stays within ±6,500). The integers are the network's own: [classifyQuantizedFeatures] still runs it edge
 * by edge, the tests compare the two on random surfaces, and the s4 verdict cache rebuilt this way equals the old
 * one byte for byte. Each pixel's surface word is `tick shl 1 or polarityBit` (bit set = ON), one load a neighbour.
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
        private const val TAU_SHIFT = 6
        private const val TAU_TICKS = 1 shl TAU_SHIFT
        private const val NO_TIMESTAMP = Int.MIN_VALUE
        private const val LATENCY_SAMPLE_COUNT = 256

        /** The surface word of a pixel without an event. Valid words are `tick shl 1 or bit`, below 2^23. */
        private const val EMPTY = Int.MIN_VALUE

        /** Table entries per patch position: (age eighths 0..7) shl 1 or polarity bit. */
        private const val CODES = 16

        /** Longs per table entry: hidden sums 0-3, 4-7 and 8-9, 16 bits each. */
        private const val WORDS = 3

        /** Every lane holds its sum plus this, so lanes never borrow; [hidden] takes it off again. */
        private const val LANE_OFFSET = 0x8000

        /** Hidden sums (in 1/64) at or above this saturate the 4-bit ReLU at 15/16 (62/4 rounds to 16, clipped). */
        private const val RELU_SATURATION = 63

        /**
         * Events older than this cannot influence a verdict: [TAU_TICKS] ticks of 2^[TIMESTAMP_SHIFT] µs
         * plus one tick of phase. A cold surface fed this much history equals an uninterrupted one,
         * which is what lets a seek and the PC reproduce the stream's verdicts exactly.
         */
        const val MEMORY_US = (TAU_TICKS + 1).toLong() * (1L shl TIMESTAMP_SHIFT)

        /** A neighbour's age code ([CODES] index without the polarity bit) by its age in ticks, 0 until [TAU_TICKS]. */
        private val AGE_CODE = IntArray(TAU_TICKS) { d -> quantizeAgeToSignedEighths(d) shl 1 }

        /**
         * Contribution of one patch pixel to the packed hidden sums, at `((q * CODES) + code) * WORDS`, where q numbers
         * the patch row by row (`(dy + 3) * 7 + dx + 3`, the order the surface is read in) and code is the pixel's
         * age code plus its polarity bit.
         */
        private val CONTRIBUTION = LongArray(PATCH_PIXELS * CODES * WORDS)

        /** The hidden biases (bias/8 on the sums' /64 scale) and the lane offsets, packed like a contribution. */
        private val INITIAL = LongArray(WORDS)

        /** Quantized ReLU times the output weight: `[h * (RELU_SATURATION + 1) + clampedSum]`, in 1/128. */
        private val HIDDEN_OUTPUT = IntArray(MlpfModelWeights.HIDDEN_COUNT * (RELU_SATURATION + 1))

        init {
            val sums = IntArray(MlpfModelWeights.HIDDEN_COUNT)
            for (q in 0 until PATCH_PIXELS) {
                // The network numbers the patch column by column (x outer, y inner); q runs row by row.
                val feature = (q % PATCH_WIDTH) * PATCH_WIDTH + q / PATCH_WIDTH
                for (code in 0 until CODES) {
                    sums.fill(0)
                    addEdges(feature, code shr 1, sums)
                    addEdges(PATCH_PIXELS + feature, if (code and 1 == 1) 7 else -8, sums)
                    pack(sums, 0, CONTRIBUTION, (q * CODES + code) * WORDS)
                }
            }
            for (h in sums.indices) sums[h] = MlpfModelWeights.hiddenBiasEighths[h] * 8
            pack(sums, LANE_OFFSET, INITIAL, 0)
            for (h in 0 until MlpfModelWeights.HIDDEN_COUNT) {
                for (sum in 0..RELU_SATURATION) {
                    val sixteenths = if (sum <= 0) 0 else roundHalfEvenPositive(sum, 4).coerceAtMost(15)
                    HIDDEN_OUTPUT[h * (RELU_SATURATION + 1) + sum] = sixteenths * MlpfModelWeights.outputWeightEighths[h]
                }
            }
        }

        private fun addEdges(input: Int, valueEighths: Int, sums: IntArray) {
            for (edge in MlpfModelWeights.inputEdgeOffsets[input] until MlpfModelWeights.inputEdgeOffsets[input + 1]) {
                sums[MlpfModelWeights.hiddenIndices[edge].toInt()] += valueEighths * MlpfModelWeights.hiddenWeightEighths[edge].toInt()
            }
        }

        /** [sums] (+ [offset] each) into [WORDS] Longs at [at]: hidden unit 4k + j in bits 16j of word k. */
        private fun pack(sums: IntArray, offset: Int, out: LongArray, at: Int) {
            for (k in 0 until WORDS) {
                var word = 0L
                for (j in 3 downTo 0) {
                    val h = 4 * k + j
                    word = (word shl 16) + (if (h < sums.size) sums[h] + offset else 0)
                }
                out[at + k] = word
            }
        }

        private fun quantizeAgeToSignedEighths(deltaTicks: Int): Int {
            // QKeras quantized_bits(4, 0): round to 1/8, with +1 clipped to +7/8.
            val numerator = (TAU_TICKS - deltaTicks) * 8
            return roundHalfEvenPositive(numerator, TAU_TICKS).coerceIn(0, 7)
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

    private val pixelCount: Int

    /** Per pixel `lastTick shl 1 or lastPolarityBit`, or [EMPTY]. */
    private val surface: IntArray
    private val hiddenAccumulator64 = IntArray(MlpfModelWeights.HIDDEN_COUNT)
    private val batchLatencyNanos = LongArray(LATENCY_SAMPLE_COUNT)

    // The shared tables, read through instance fields in the per-event path.
    private val contribution = CONTRIBUTION
    private val ageCode = AGE_CODE
    private val hiddenOutput = HIDDEN_OUTPUT
    private val initial0 = INITIAL[0]
    private val initial1 = INITIAL[1]
    private val initial2 = INITIAL[2]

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
        surface = IntArray(pixelCount) { EMPTY }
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

            val polarityBit = packed and 1
            val currentTick = timestampUs ushr TIMESTAMP_SHIFT
            val logitNumerator = classifyEvent(x, y, currentTick, polarityBit)
            val accepted = logitNumerator >= thresholdLogitNumerator128

            // The original causal filter updates the TPI after classification, even
            // when the current event is rejected as noise.
            surface[y * width + x] = (currentTick shl 1) or polarityBit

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

    /**
     * Layer-assigner API, one event at a time and outside the benchmark counters: the logit (in
     * 1/128) of an event against the current surface, which [absorb] then updates. The caller
     * keeps `x < width`, `y < height` and stream order, and owns this instance: unlike
     * [filterInPlace] these two are not synchronized, and a timestamp regression does not clear
     * the surface (an older neighbour is simply not "recent").
     */
    fun logitNumerator128(x: Int, y: Int, polarity: Int, timestampUs: Int): Int =
        classifyEvent(x, y, timestampUs ushr TIMESTAMP_SHIFT, if (polarity == 1) 1 else 0)

    fun absorb(x: Int, y: Int, polarity: Int, timestampUs: Int) {
        surface[y * width + x] = ((timestampUs ushr TIMESTAMP_SHIFT) shl 1) or (if (polarity == 1) 1 else 0)
    }

    /**
     * Neighbours of ([x], [y]) within [radius] (centre excluded) whose last event is at most [dtTicks]
     * surface ticks (2^[TIMESTAMP_SHIFT] µs) older than [timestampUs]: the background-activity
     * filter's support, read from the surface the MLPF verdict uses, so both noise models share it.
     */
    fun neighbourSupport(x: Int, y: Int, timestampUs: Int, radius: Int, dtTicks: Int): Int {
        val tick = timestampUs ushr TIMESTAMP_SHIFT
        var n = 0
        for (dy in -radius..radius) {
            val py = y + dy
            if (py < 0 || py >= height) continue
            val row = py * width
            for (dx in -radius..radius) {
                if (dx == 0 && dy == 0) continue
                val px = x + dx
                if (px < 0 || px >= width) continue
                val word = surface[row + px]
                if (word == EMPTY) continue
                val delta = tick - (word shr 1)
                if (delta >= 0 && delta <= dtTicks) n++
            }
        }
        return n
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

    /**
     * The logit numerator of an event at ([x], [y]) (inside the sensor) against the surface, from the tables: the
     * centre pixel always contributes (its polarity is the event's own, its age that of its last event if recent,
     * else 0); any other patch pixel contributes when its last event is under [TAU_TICKS] ticks old, else not at all
     * (both features 0, as is a pixel outside the sensor).
     */
    private fun classifyEvent(x: Int, y: Int, tick: Int, polarityBit: Int): Int {
        val surface = surface
        val table = contribution
        val ageCode = ageCode
        val w = width
        val centreAge = tick - (surface[y * w + x] shr 1)
        var e = (CENTER_PATCH_INDEX * CODES + (if (centreAge ushr TAU_SHIFT == 0) ageCode[centreAge] else 0) + polarityBit) * WORDS
        var w0 = initial0 + table[e]
        var w1 = initial1 + table[e + 1]
        var w2 = initial2 + table[e + 2]
        if (x >= PATCH_RADIUS && y >= PATCH_RADIUS && x < w - PATCH_RADIUS && y < height - PATCH_RADIUS) {
            var row = (y - PATCH_RADIUS) * w + x - PATCH_RADIUS
            var q = 0
            for (r in 0 until PATCH_WIDTH) {
                for (c in 0 until PATCH_WIDTH) {
                    val word = surface[row + c]
                    val age = tick - (word shr 1)
                    if (age ushr TAU_SHIFT == 0 && q != CENTER_PATCH_INDEX) {
                        e = (q * CODES + ageCode[age] + (word and 1)) * WORDS
                        w0 += table[e]
                        w1 += table[e + 1]
                        w2 += table[e + 2]
                    }
                    q++
                }
                row += w
            }
        } else {
            var q = 0
            for (dy in -PATCH_RADIUS..PATCH_RADIUS) {
                val py = y + dy
                for (dx in -PATCH_RADIUS..PATCH_RADIUS) {
                    val px = x + dx
                    if (q != CENTER_PATCH_INDEX && py >= 0 && py < height && px >= 0 && px < w) {
                        val word = surface[py * w + px]
                        val age = tick - (word shr 1)
                        if (age ushr TAU_SHIFT == 0) {
                            e = (q * CODES + ageCode[age] + (word and 1)) * WORDS
                            w0 += table[e]
                            w1 += table[e + 1]
                            w2 += table[e + 2]
                        }
                    }
                    q++
                }
            }
        }
        return MlpfModelWeights.OUTPUT_BIAS_EIGHTHS * 16 +
            hidden(w0, 0, 0) + hidden(w0, 16, 1) + hidden(w0, 32, 2) + hidden(w0, 48, 3) +
            hidden(w1, 0, 4) + hidden(w1, 16, 5) + hidden(w1, 32, 6) + hidden(w1, 48, 7) +
            hidden(w2, 0, 8) + hidden(w2, 16, 9)
    }

    /** Hidden unit [h]'s term of the output (1/128), its sum read from the lane of [word] at [shift]. */
    private fun hidden(word: Long, shift: Int, h: Int): Int {
        var sum = ((word ushr shift).toInt() and 0xFFFF) - LANE_OFFSET
        if (sum < 0) sum = 0 else if (sum > RELU_SATURATION) sum = RELU_SATURATION
        return hiddenOutput[h * (RELU_SATURATION + 1) + sum]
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
        surface.fill(EMPTY)
        hiddenAccumulator64.fill(0)
    }

    private fun percentile(sorted: LongArray, fraction: Double): Long {
        if (sorted.isEmpty()) return 0L
        val rank = ceil(fraction * sorted.size).toInt().coerceIn(1, sorted.size)
        return sorted[rank - 1]
    }
}
