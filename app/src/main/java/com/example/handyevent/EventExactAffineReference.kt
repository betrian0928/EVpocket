package com.example.handyevent

import kotlin.math.exp
import kotlin.math.ln1p
import kotlin.math.tanh

/**
 * Pure-JVM contract for the event-exact state cell proposed after SSLA-lite.
 *
 * This file is intentionally independent of the live scheduler, Vulkan backend, JNI, and the
 * existing SSLA-lite weight layout. It is a numerical reference for a future GPU segmented-scan
 * kernel, not a fallback inference path.
 *
 * Timestamps in this reference are already-unwrapped, non-decreasing [Long] microseconds. Every
 * state carries an explicit first-valid bit, so the first event anchors its clock rather than
 * decaying from an arbitrary sensor epoch. Raw sensor-counter wrap still belongs in the ingest
 * contract. The router is kept in [EventExactCausalRouterReference] so state algebra and routing
 * policy can be verified independently before they are fused on GPU.
 */
internal class EventExactAffineConfig(
    val stateCount: Int,
    val channels: Int,
    logDecayRates: FloatArray,
    /** Unit used to convert event timestamp deltas into the time scale learned by the cell. */
    val timeUnitUs: Long = 1_000_000L
) {
    val logDecayRates: FloatArray = logDecayRates.copyOf()

    init {
        require(stateCount > 0) { "stateCount must be positive" }
        require(channels > 0) { "channels must be positive" }
        require(logDecayRates.size == channels) {
            "logDecayRates must contain one value per channel"
        }
        require(logDecayRates.all(Float::isFinite)) {
            "logDecayRates contains NaN or infinity"
        }
        require(timeUnitUs > 0L) { "timeUnitUs must be positive" }
    }
}

/** Network-produced parameters for one event, before the bounded state update. */
internal data class EventExactAffineInput(
    val sequenceId: Long,
    val stateId: Int,
    val timestampUs: Long,
    /** Multiplicative content gate. Continuous-time decay is applied in addition to this gate. */
    val retentionLogits: FloatArray,
    /** Converted to the bounded proposal u by tanh. */
    val proposalLogits: FloatArray
)

/** One diagonal affine state transform S' = scale * S + bias. */
internal class EventExactAffineTransform private constructor(
    scale: FloatArray,
    bias: FloatArray
) {
    val scale: FloatArray = scale.copyOf()
    val bias: FloatArray = bias.copyOf()
    val channels: Int get() = scale.size

    init {
        require(scale.isNotEmpty()) { "transform must have at least one channel" }
        require(scale.size == bias.size) { "scale and bias shapes differ" }
        require(scale.all(Float::isFinite) && bias.all(Float::isFinite)) {
            "transform contains NaN or infinity"
        }
    }

    fun apply(state: FloatArray): FloatArray {
        require(state.size == channels) { "state shape does not match transform" }
        require(state.all(Float::isFinite)) { "state contains NaN or infinity" }
        return FloatArray(channels) { channel ->
            scale[channel] * state[channel] + bias[channel]
        }
    }

    /**
     * Returns the transform obtained by applying this transform and then [later].
     *
     * If this is (A1, B1) and later is (A2, B2), the result is
     * (A2*A1, A2*B1+B2). This operation is associative and is therefore suitable for a
     * segmented prefix scan.
     */
    fun then(later: EventExactAffineTransform): EventExactAffineTransform {
        require(later.channels == channels) { "transform shapes differ" }
        val composedScale = FloatArray(channels)
        val composedBias = FloatArray(channels)
        for (channel in 0 until channels) {
            composedScale[channel] = later.scale[channel] * scale[channel]
            composedBias[channel] = later.scale[channel] * bias[channel] + later.bias[channel]
        }
        return of(composedScale, composedBias)
    }

    companion object {
        fun of(scale: FloatArray, bias: FloatArray): EventExactAffineTransform =
            EventExactAffineTransform(scale, bias)
    }
}

/** Persistent states plus the last event time of every state. */
internal class EventExactAffineSnapshot private constructor(
    val stateCount: Int,
    val channels: Int,
    internal val stateStorage: FloatArray,
    internal val lastTimestampStorage: LongArray,
    internal val timestampValidStorage: BooleanArray,
    val lastSequenceId: Long,
    val lastGlobalTimestampUs: Long?
) {
    fun state(stateId: Int): FloatArray {
        require(stateId in 0 until stateCount) { "stateId is outside the snapshot" }
        val offset = stateId * channels
        return stateStorage.copyOfRange(offset, offset + channels)
    }

    fun lastTimestampUs(stateId: Int): Long? {
        require(stateId in 0 until stateCount) { "stateId is outside the snapshot" }
        return if (timestampValidStorage[stateId]) lastTimestampStorage[stateId] else null
    }

    companion object {
        fun initial(
            config: EventExactAffineConfig,
            initialTimestampUs: Long? = null,
            states: FloatArray = FloatArray(config.stateCount * config.channels)
        ): EventExactAffineSnapshot {
            require(initialTimestampUs == null || initialTimestampUs >= 0L) {
                "initialTimestampUs must be non-negative"
            }
            require(states.size == config.stateCount * config.channels) {
                "initial state shape does not match the configuration"
            }
            require(states.all(Float::isFinite)) { "initial state contains NaN or infinity" }
            return EventExactAffineSnapshot(
                stateCount = config.stateCount,
                channels = config.channels,
                stateStorage = states.copyOf(),
                lastTimestampStorage = LongArray(config.stateCount) { initialTimestampUs ?: 0L },
                timestampValidStorage = BooleanArray(config.stateCount) {
                    initialTimestampUs != null
                },
                lastSequenceId = -1L,
                lastGlobalTimestampUs = initialTimestampUs
            )
        }

        internal fun fromStorage(
            config: EventExactAffineConfig,
            states: FloatArray,
            lastTimestampsUs: LongArray,
            timestampValid: BooleanArray,
            lastSequenceId: Long,
            lastGlobalTimestampUs: Long?
        ): EventExactAffineSnapshot = EventExactAffineSnapshot(
            stateCount = config.stateCount,
            channels = config.channels,
            stateStorage = states.copyOf(),
            lastTimestampStorage = lastTimestampsUs.copyOf(),
            timestampValidStorage = timestampValid.copyOf(),
            lastSequenceId = lastSequenceId,
            lastGlobalTimestampUs = lastGlobalTimestampUs
        )
    }
}

internal data class EventExactAffineOutput(
    val sequenceId: Long,
    val stateId: Int,
    val timestampUs: Long,
    val state: FloatArray
)

internal data class EventExactAffineTrace(
    val finalSnapshot: EventExactAffineSnapshot,
    /** Per-event states in the same order as the input event stream. */
    val outputs: List<EventExactAffineOutput>
)

/** Scalar reference paths for serial event execution and state-segmented prefix execution. */
internal object EventExactAffineReference {
    /** Strict global-order reference: every event is consumed once in source order. */
    fun executeSerial(
        config: EventExactAffineConfig,
        initial: EventExactAffineSnapshot,
        events: List<EventExactAffineInput>
    ): EventExactAffineTrace {
        validateRun(config, initial, events)
        val states = initial.stateStorage.copyOf()
        val lastTimestamps = initial.lastTimestampStorage.copyOf()
        val timestampValid = initial.timestampValidStorage.copyOf()
        val outputs = ArrayList<EventExactAffineOutput>(events.size)

        for (event in events) {
            val state = stateAt(states, event.stateId, config.channels)
            val transform = transformFor(
                config = config,
                event = event,
                previousTimestampUs = if (timestampValid[event.stateId]) {
                    lastTimestamps[event.stateId]
                } else {
                    event.timestampUs
                }
            )
            val next = transform.apply(state)
            putState(states, event.stateId, config.channels, next)
            lastTimestamps[event.stateId] = event.timestampUs
            timestampValid[event.stateId] = true
            outputs += event.output(next)
        }
        return EventExactAffineTrace(
            finalSnapshot = EventExactAffineSnapshot.fromStorage(
                config = config,
                states = states,
                lastTimestampsUs = lastTimestamps,
                timestampValid = timestampValid,
                lastSequenceId = events.lastOrNull()?.sequenceId ?: initial.lastSequenceId,
                lastGlobalTimestampUs = events.lastOrNull()?.timestampUs ?:
                    initial.lastGlobalTimestampUs
            ),
            outputs = outputs
        )
    }

    /**
     * Groups events by state without reordering events inside a state, then runs an inclusive
     * affine prefix scan for every independent state. Results are scattered back to source order.
     * This is the CPU model of the intended GPU group/segmented-scan/scatter execution.
     */
    fun executeSegmented(
        config: EventExactAffineConfig,
        initial: EventExactAffineSnapshot,
        events: List<EventExactAffineInput>
    ): EventExactAffineTrace {
        validateRun(config, initial, events)
        val indicesByState = Array(config.stateCount) { ArrayList<Int>() }
        for (index in events.indices) {
            indicesByState[events[index].stateId] += index
        }

        val states = initial.stateStorage.copyOf()
        val lastTimestamps = initial.lastTimestampStorage.copyOf()
        val timestampValid = initial.timestampValidStorage.copyOf()
        val outputStates = arrayOfNulls<FloatArray>(events.size)
        for (stateId in indicesByState.indices) {
            val indices = indicesByState[stateId]
            if (indices.isEmpty()) continue

            var previousTimestampUs = if (timestampValid[stateId]) {
                lastTimestamps[stateId]
            } else {
                events[indices.first()].timestampUs
            }
            val transforms = ArrayList<EventExactAffineTransform>(indices.size)
            for (eventIndex in indices) {
                val event = events[eventIndex]
                transforms += transformFor(config, event, previousTimestampUs)
                previousTimestampUs = event.timestampUs
            }
            val initialState = stateAt(states, stateId, config.channels)
            val prefixes = inclusiveScan(transforms)
            for (localIndex in indices.indices) {
                outputStates[indices[localIndex]] = prefixes[localIndex].apply(initialState)
            }
            putState(states, stateId, config.channels, outputStates[indices.last()]!!)
            lastTimestamps[stateId] = events[indices.last()].timestampUs
            timestampValid[stateId] = true
        }

        val outputs = events.indices.map { index -> events[index].output(outputStates[index]!!) }
        return EventExactAffineTrace(
            finalSnapshot = EventExactAffineSnapshot.fromStorage(
                config = config,
                states = states,
                lastTimestampsUs = lastTimestamps,
                timestampValid = timestampValid,
                lastSequenceId = events.lastOrNull()?.sequenceId ?: initial.lastSequenceId,
                lastGlobalTimestampUs = events.lastOrNull()?.timestampUs ?:
                    initial.lastGlobalTimestampUs
            ),
            outputs = outputs
        )
    }

    /** Sequential implementation of an inclusive scan; [then] makes a parallel tree equivalent. */
    fun inclusiveScan(
        transforms: List<EventExactAffineTransform>
    ): List<EventExactAffineTransform> {
        if (transforms.isEmpty()) return emptyList()
        val prefixes = ArrayList<EventExactAffineTransform>(transforms.size)
        var prefix = transforms.first()
        prefixes += prefix
        for (index in 1 until transforms.size) {
            prefix = prefix.then(transforms[index])
            prefixes += prefix
        }
        return prefixes
    }

    /** Builds the per-event affine pair from elapsed real time and network logits. */
    fun transformFor(
        config: EventExactAffineConfig,
        event: EventExactAffineInput,
        previousTimestampUs: Long
    ): EventExactAffineTransform {
        validateEvent(config, event)
        require(previousTimestampUs >= 0L) { "previousTimestampUs must be non-negative" }
        require(event.timestampUs >= previousTimestampUs) {
            "state ${event.stateId} timestamp moved backwards"
        }
        val elapsed = (event.timestampUs - previousTimestampUs).toDouble() /
            config.timeUnitUs.toDouble()
        val scale = FloatArray(config.channels)
        val bias = FloatArray(config.channels)
        for (channel in 0 until config.channels) {
            val decayRate = softplus(config.logDecayRates[channel].toDouble())
            val temporalRetention = exp(-decayRate * elapsed)
            val contentRetention = sigmoid(event.retentionLogits[channel].toDouble())
            val a = (temporalRetention * contentRetention).coerceIn(0.0, 1.0).toFloat()
            val u = tanh(event.proposalLogits[channel].toDouble()).toFloat()
            scale[channel] = a
            bias[channel] = (1f - a) * u
        }
        return EventExactAffineTransform.of(scale, bias)
    }

    private fun validateRun(
        config: EventExactAffineConfig,
        initial: EventExactAffineSnapshot,
        events: List<EventExactAffineInput>
    ) {
        require(initial.stateCount == config.stateCount && initial.channels == config.channels) {
            "initial snapshot shape does not match the configuration"
        }
        var previousSequence = initial.lastSequenceId
        var previousTimestamp = initial.lastGlobalTimestampUs
        for (event in events) {
            validateEvent(config, event)
            require(event.sequenceId > previousSequence) {
                "sequenceId must be strictly increasing in source order"
            }
            require(previousTimestamp == null || event.timestampUs >= previousTimestamp) {
                "event timestamps must be non-decreasing in source order"
            }
            require(
                !initial.timestampValidStorage[event.stateId] ||
                    event.timestampUs >= initial.lastTimestampStorage[event.stateId]
            ) {
                "event predates the initial state timestamp"
            }
            previousSequence = event.sequenceId
            previousTimestamp = event.timestampUs
        }
    }

    private fun validateEvent(config: EventExactAffineConfig, event: EventExactAffineInput) {
        require(event.sequenceId >= 0L) { "sequenceId must be non-negative" }
        require(event.stateId in 0 until config.stateCount) { "stateId is outside the configuration" }
        require(event.timestampUs >= 0L) { "timestampUs must be non-negative" }
        require(event.retentionLogits.size == config.channels) {
            "retentionLogits must contain one value per channel"
        }
        require(event.proposalLogits.size == config.channels) {
            "proposalLogits must contain one value per channel"
        }
        require(event.retentionLogits.all(Float::isFinite)) {
            "retentionLogits contains NaN or infinity"
        }
        require(event.proposalLogits.all(Float::isFinite)) {
            "proposalLogits contains NaN or infinity"
        }
    }

    private fun stateAt(states: FloatArray, stateId: Int, channels: Int): FloatArray {
        val offset = stateId * channels
        return states.copyOfRange(offset, offset + channels)
    }

    private fun putState(
        states: FloatArray,
        stateId: Int,
        channels: Int,
        value: FloatArray
    ) {
        value.copyInto(states, destinationOffset = stateId * channels)
    }

    private fun EventExactAffineInput.output(state: FloatArray): EventExactAffineOutput =
        EventExactAffineOutput(
            sequenceId = sequenceId,
            stateId = stateId,
            timestampUs = timestampUs,
            state = state.copyOf()
        )

    private fun sigmoid(value: Double): Double = when {
        value >= 0.0 -> 1.0 / (1.0 + exp(-value))
        else -> {
            val expValue = exp(value)
            expValue / (1.0 + expValue)
        }
    }

    private fun softplus(value: Double): Double = when {
        value > 20.0 -> value
        value < -20.0 -> exp(value)
        else -> ln1p(exp(value))
    }
}
