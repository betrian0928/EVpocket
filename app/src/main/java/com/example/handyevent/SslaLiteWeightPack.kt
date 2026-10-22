package com.example.handyevent

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Parsed SSLW v1 weight pack, the hand-off format from MOS_S-lite training
 * (mos_lite/export_lite_weights.py) to the on-device kernel.
 *
 * Every structural mismatch is a hard error. A pack that half-loads would run and produce
 * plausible nonsense with nothing to say the weights are not the ones that were trained.
 */
class SslaLiteWeightPack private constructor(val stages: List<Stage>) {

    class Stage(
        val tileSize: Int,
        val hiddenSize: Int,
        val layerCount: Int,
        val weights: FloatArray
    )

    companion object {
        const val MAGIC = 0x53534C57
        const val VERSION = 1
        const val FILE_NAME = "mos_lite_weights.bin"
        private const val MAX_STAGES = 16
        private const val MAX_WEIGHTS_PER_STAGE = 8_000_000

        fun parse(bytes: ByteArray): SslaLiteWeightPack {
            val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(buffer.remaining() >= 12) { "weight pack truncated before header" }
            val magic = buffer.int
            require(magic == MAGIC) { "not a weight pack (magic 0x%08X)".format(magic) }
            val version = buffer.int
            require(version == VERSION) { "unsupported weight pack version $version" }
            val stageCount = buffer.int
            require(stageCount in 1..MAX_STAGES) { "implausible stage count $stageCount" }
            require(buffer.remaining() >= stageCount * 16) { "stage table truncated" }

            class Header(val tile: Int, val hidden: Int, val layers: Int, val count: Int)
            val headers = ArrayList<Header>(stageCount)
            var totalWeights = 0L
            repeat(stageCount) {
                val tile = buffer.int
                val hidden = buffer.int
                val layers = buffer.int
                val count = buffer.int
                require(tile in 1..1024 && hidden in 1..1024 && layers in 1..16) {
                    "implausible stage header tile=$tile hidden=$hidden layers=$layers"
                }
                require(count in 1..MAX_WEIGHTS_PER_STAGE) { "implausible weight count $count" }
                headers.add(Header(tile, hidden, layers, count))
                totalWeights += count
            }
            require(buffer.remaining().toLong() == totalWeights * 4L) {
                "payload is ${buffer.remaining()} bytes, header promises ${totalWeights * 4}"
            }

            val stages = headers.map { header ->
                val weights = FloatArray(header.count)
                buffer.asFloatBuffer().get(weights, 0, header.count)
                buffer.position(buffer.position() + header.count * 4)
                for (value in weights) {
                    require(value.isFinite()) { "weight pack contains a non-finite value" }
                }
                Stage(header.tile, header.hidden, header.layers, weights)
            }
            return SslaLiteWeightPack(stages)
        }

        fun tryLoad(file: File): SslaLiteWeightPack? {
            if (!file.isFile) return null
            return parse(file.readBytes())
        }
    }
}
