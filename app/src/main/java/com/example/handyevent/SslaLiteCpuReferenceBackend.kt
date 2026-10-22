package com.example.handyevent

import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Scalar reference for the exact random-weight Vulkan shader contract.
 *
 * Mirrors `ssla_lite_tile.comp` step for step: per layer an input projection (layer 0) or
 * the previous layer's output, q/v/g projections, the element-wise persistent recurrence
 * `S = clamp(sigmoid(g) * S + v, -8, 8)`, `o = q * S`, an output projection with residual,
 * and LayerNorm. Weight generation order and scales must match the native side exactly.
 * This backend exists for device parity/reset/persistence checks; it is never a
 * throughput fallback.
 */
class SslaLiteCpuReferenceBackend(
    private val config: SslaLiteConfig = SslaLiteConfig(),
    weightSeed: Int = SslaLiteVulkanBackend.DEFAULT_WEIGHT_SEED,
    private val stateChannels: Int = SslaLiteVulkanBackend.STATE_CHANNELS,
    private val layerCount: Int = SslaLiteVulkanBackend.LAYER_COUNT
) : SslaLiteBackend {
    override val name: String = "cpu-reference"

    // Weight layout, identical to the shader:
    // [Win h*F][per layer Wq|Wv|Wg|Wo h*h][per layer gamma h | beta h][headW 5h][headB 5]
    private val featureCount = SslaLiteDispatchDescriptor.FEATURE_COUNT
    private val winSize = stateChannels * featureCount
    private val matrixWeightCount = layerCount * 4 * stateChannels * stateChannels
    private val normBase = winSize + matrixWeightCount
    private val normCount = layerCount * 2 * stateChannels
    private val headWeightBase = normBase + normCount
    private val headBiasBase =
        headWeightBase + SslaLiteBackendResult.HEAD_OUTPUT_COUNT * stateChannels
    private val weightCount = headBiasBase + SslaLiteBackendResult.HEAD_OUTPUT_COUNT

    private val weights = FloatArray(weightCount)
    private val state = FloatArray(layerCount * config.tileCount * stateChannels)

    init {
        require(stateChannels in 1..MAX_CHANNELS) { "stateChannels must be in 1..$MAX_CHANNELS" }
        require(layerCount in 1..16) { "layerCount must be in 1..16" }
        initializeWeights(weightSeed)
    }

    @Synchronized
    override fun execute(descriptor: SslaLiteDispatchDescriptor): SslaLiteBackendResult {
        require(
            descriptor.features.size ==
                descriptor.activeCount * SslaLiteDispatchDescriptor.FEATURE_COUNT
        )
        val seenTiles = BooleanArray(config.tileCount)
        for (tileIndex in descriptor.activeTileIndices) {
            require(tileIndex in 0 until config.tileCount) {
                "Tile $tileIndex is outside configured geometry"
            }
            require(!seenTiles[tileIndex]) {
                "Active tile $tileIndex occurs more than once"
            }
            seenTiles[tileIndex] = true
        }
        require(descriptor.features.all(Float::isFinite)) {
            "Input feature contains NaN or infinity"
        }

        val outputs = FloatArray(
            descriptor.activeCount * SslaLiteBackendResult.HEAD_OUTPUT_COUNT
        )
        val x = FloatArray(stateChannels)
        val o = FloatArray(stateChannels)
        val y = FloatArray(stateChannels)
        for (activeIndex in descriptor.activeTileIndices.indices) {
            val tileIndex = descriptor.activeTileIndices[activeIndex]
            for (layer in 0 until layerCount) {
                // 1. x: input projection at layer 0, previous layer's output otherwise
                //    (y still holds it; ping-pong buffers are unnecessary on the CPU).
                if (layer == 0) {
                    for (c in 0 until stateChannels) {
                        var acc = 0f
                        val base = c * featureCount
                        for (i in 0 until featureCount) {
                            acc += weights[base + i] *
                                descriptor.features[activeIndex * featureCount + i]
                        }
                        x[c] = acc
                    }
                } else {
                    y.copyInto(x)
                }
                // 2. q/v/g, recurrence, o = q * S
                for (c in 0 until stateChannels) {
                    val qBase = matBase(layer, 0) + c * stateChannels
                    val vBase = matBase(layer, 1) + c * stateChannels
                    val gBase = matBase(layer, 2) + c * stateChannels
                    var q = 0f
                    var v = 0f
                    var g = 0f
                    for (i in 0 until stateChannels) {
                        val xi = x[i]
                        q += weights[qBase + i] * xi
                        v += weights[vBase + i] * xi
                        g += weights[gBase + i] * xi
                    }
                    val stateIndex =
                        (layer * config.tileCount + tileIndex) * stateChannels + c
                    val nextState = (sigmoid(g) * state[stateIndex] + v)
                        .coerceIn(-STATE_CLAMP, STATE_CLAMP)
                    state[stateIndex] = nextState
                    o[c] = q * nextState
                }
                // 3. y = Wo o + x
                for (c in 0 until stateChannels) {
                    val oBase = matBase(layer, 3) + c * stateChannels
                    var acc = 0f
                    for (i in 0 until stateChannels) {
                        acc += weights[oBase + i] * o[i]
                    }
                    y[c] = acc + x[c]
                }
                // 4. LayerNorm
                var mean = 0f
                for (c in 0 until stateChannels) mean += y[c]
                mean /= stateChannels
                var variance = 0f
                for (c in 0 until stateChannels) {
                    val d = y[c] - mean
                    variance += d * d
                }
                variance /= stateChannels
                val invStd = 1f / sqrt(variance + NORM_EPSILON)
                val gammaBase = normBase + layer * 2 * stateChannels
                for (c in 0 until stateChannels) {
                    y[c] = weights[gammaBase + c] * (y[c] - mean) * invStd +
                        weights[gammaBase + stateChannels + c]
                }
            }
            runHead(activeIndex, y, outputs)
        }
        return SslaLiteBackendResult.success(
            backendName = name,
            activeTileCount = descriptor.activeCount,
            headOutputs = outputs
        )
    }

    @Synchronized
    override fun reset() {
        state.fill(0f)
    }

    /** Number of weights this shape expects, in the kernel's layout order. */
    val expectedWeightCount: Int get() = weightCount

    /**
     * Loads a trained checkpoint in the kernel's layout order, quantising to binary16 the
     * way the GPU stores it. A length mismatch is rejected rather than padded: a silently
     * truncated upload would run and produce plausible nonsense.
     */
    @Synchronized
    fun loadWeights(source: FloatArray) {
        require(source.size == weightCount) {
            "weight array length ${source.size} does not match this shape's $weightCount"
        }
        require(source.all(Float::isFinite)) { "uploaded weight contains NaN or infinity" }
        for (index in source.indices) {
            weights[index] = SslaLiteFp16.quantize(source[index])
        }
        state.fill(0f)
    }

    private fun runHead(activeIndex: Int, finalOutput: FloatArray, outputs: FloatArray) {
        val outputOffset = activeIndex * SslaLiteBackendResult.HEAD_OUTPUT_COUNT
        for (headChannel in 0 until SslaLiteBackendResult.HEAD_OUTPUT_COUNT) {
            var value = weights[headBiasBase + headChannel]
            val weightOffset = headWeightBase + headChannel * stateChannels
            for (channel in 0 until stateChannels) {
                value += weights[weightOffset + channel] * finalOutput[channel]
            }
            outputs[outputOffset + headChannel] =
                if (headChannel == 0) sigmoid(value) else value
        }
    }

    private fun initializeWeights(weightSeed: Int) {
        var randomState = if (weightSeed == 0) NON_ZERO_FALLBACK else weightSeed
        fun nextValue(): Float {
            randomState = randomState xor (randomState shl 13)
            randomState = randomState xor (randomState ushr 17)
            randomState = randomState xor (randomState shl 5)
            val centered = (randomState and 0xFFFF) - 32768
            return centered.toFloat() / 32768f
        }

        for (index in 0 until normBase) {
            weights[index] = nextValue() * WEIGHT_SCALE
        }
        for (index in 0 until normCount) {
            weights[normBase + index] =
                if (index % (2 * stateChannels) < stateChannels) {
                    1f + nextValue() * NORM_SCALE
                } else {
                    nextValue() * NORM_SCALE
                }
        }
        for (index in headWeightBase until weights.size) {
            weights[index] = nextValue() * WEIGHT_SCALE
        }
        // The kernel stores weights as binary16. Quantise here too, or parity would be
        // comparing against values the GPU never sees.
        for (index in weights.indices) {
            weights[index] = SslaLiteFp16.quantize(weights[index])
        }
    }

    private fun sigmoid(value: Float): Float {
        val clipped = value.coerceIn(-SIGMOID_CLAMP, SIGMOID_CLAMP)
        return (1.0 / (1.0 + exp(-clipped.toDouble()))).toFloat()
    }

    private fun matBase(layer: Int, kind: Int): Int =
        winSize + (layer * 4 + kind) * stateChannels * stateChannels

    companion object {
        private const val MAX_CHANNELS = 128
        private const val NON_ZERO_FALLBACK = 0x6D2B79F5
        private const val WEIGHT_SCALE = 0.075f
        private const val NORM_SCALE = 0.05f
        private const val NORM_EPSILON = 1e-5f
        private const val SIGMOID_CLAMP = 10f
        private const val STATE_CLAMP = 8f
    }
}
