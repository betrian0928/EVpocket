package com.example.handyevent

/**
 * Quantized parameters from SensorsINI/dnd_hls model
 * `hls4ml_model_generation/0316_soft_4bit_alpha1_sigmoid.h5`.
 *
 * Upstream source: https://github.com/SensorsINI/dnd_hls
 * Upstream model SHA-256: 730945c9b1bdca187a0dca436ac69088eec660adf0bd2bbc86879722633838e6
 * Upstream license: CERN-OHL-W-2.0
 *
 * Modification notice (2026-08-23): the 4-bit row-major fc1 tensor is packed as
 * signed hexadecimal nibbles, then expanded into sparse row offsets at startup.
 * Numeric parameter values are unchanged.
 */
internal object MlpfModelWeights {
    const val INPUT_COUNT = 98
    const val HIDDEN_COUNT = 10
    const val MODEL_SHA256 =
        "730945c9b1bdca187a0dca436ac69088eec660adf0bd2bbc86879722633838e6"

    /** Biases and weights are signed integer multiples of 1/8. */
    val hiddenBiasEighths = intArrayOf(-3, 3, -2, 4, -3, 4, 3, -3, 4, -2)
    val outputWeightEighths = intArrayOf(7, -7, 5, -5, 5, -7, -8, 5, -8, 4)
    const val OUTPUT_BIAS_EIGHTHS = -2

    val inputEdgeOffsets: IntArray
    val hiddenIndices: ByteArray
    val hiddenWeightEighths: ByteArray

    init {
        val dense = decodeSignedNibbles(HIDDEN_WEIGHT_NIBBLES)
        require(dense.size == INPUT_COUNT * HIDDEN_COUNT)

        inputEdgeOffsets = IntArray(INPUT_COUNT + 1)
        var nonZeroCount = 0
        for (input in 0 until INPUT_COUNT) {
            inputEdgeOffsets[input] = nonZeroCount
            val rowStart = input * HIDDEN_COUNT
            for (hidden in 0 until HIDDEN_COUNT) {
                if (dense[rowStart + hidden].toInt() != 0) nonZeroCount++
            }
        }
        inputEdgeOffsets[INPUT_COUNT] = nonZeroCount

        hiddenIndices = ByteArray(nonZeroCount)
        hiddenWeightEighths = ByteArray(nonZeroCount)
        var edge = 0
        for (input in 0 until INPUT_COUNT) {
            val rowStart = input * HIDDEN_COUNT
            for (hidden in 0 until HIDDEN_COUNT) {
                val weight = dense[rowStart + hidden]
                if (weight.toInt() == 0) continue
                hiddenIndices[edge] = hidden.toByte()
                hiddenWeightEighths[edge] = weight
                edge++
            }
        }
        check(nonZeroCount == 589) { "Unexpected MLPF sparsity: $nonZeroCount non-zero weights" }
    }

    private fun decodeSignedNibbles(encoded: String): ByteArray {
        val result = ByteArray(encoded.length)
        for (index in encoded.indices) {
            val nibble = Character.digit(encoded[index], 16)
            require(nibble >= 0) { "Invalid weight nibble at $index" }
            result[index] = (if (nibble >= 8) nibble - 16 else nibble).toByte()
        }
        return result
    }

    private const val HIDDEN_WEIGHT_NIBBLES =
        "1100000e010ff10ff021200e10000f1e20001003001f10021101011d00000f00010e00021f01f0f0f0120101ef012f3f1012" +
        "0f201fe1f10f0f0ff0e1011ff1f0001100ff00001f0e1200000f110e10f11f1f01e1e12f2e2de2e21f0e21f2f020f11f01ff" +
        "1f011f011010110ef0121f001ff1012f3e2ef2e2d2e3d43f5d101d1ff3f31e011fe003000f1001d0ff010e1100101f10ff10" +
        "2f1f20f0002e1f2ef3042f0f1ee100010f010ff1f00f0d0100000000e110011f010ff01f011f0100203ff101e0201000f10f" +
        "f0111f1f00f1ff000fe001f00101ef00f01110f100200101f101001e02f2211fe00100f0ff2f01121f21f10f0f0ff1f10fef" +
        "0100ff0000001100100111f00ffff0ff000f0fe0f0f10e0100010000f0101ff01000110000110100101ff0f11101ff0ff010" +
        "000110010000010200f1f02fff00100f10000f01f00f0ff10f000201f0ef03f10fe0ef01210fff000f0110f11000001f1ff0" +
        "01111f00f101ff0ff1f001f21ef0001b1e146141021ff0e0f000000f00f01101110f00110f110f00f11eff0100000300ff00" +
        "11021e0efff1f00ee010010000f110f000ff000000001020f00f0e01f20000110f100001fe11f1ff000001e0f001110111f0" +
        "1ff21f0010f01f00f11110021f1ff0f0f000f10101111f0f00f0100f1001011111f011f0ff0f01f0"
}
