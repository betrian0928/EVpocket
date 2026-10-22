package com.example.handyevent

import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln

class SslaLiteWeightPackTest {
    private fun pack(vararg stages: Triple<Int, Int, FloatArray>): ByteArray {
        val total = stages.sumOf { it.third.size }
        val buffer = ByteBuffer.allocate(12 + stages.size * 16 + total * 4)
            .order(ByteOrder.LITTLE_ENDIAN)
        buffer.putInt(SslaLiteWeightPack.MAGIC).putInt(SslaLiteWeightPack.VERSION)
        buffer.putInt(stages.size)
        for ((tile, hidden, weights) in stages) {
            buffer.putInt(tile).putInt(hidden).putInt(2).putInt(weights.size)
        }
        for ((_, _, weights) in stages) for (value in weights) buffer.putFloat(value)
        return buffer.array()
    }

    @Test
    fun `a valid pack parses with its structure intact`() {
        val parsed = SslaLiteWeightPack.parse(
            pack(
                Triple(4, 12, FloatArray(10) { it * 0.5f }),
                Triple(8, 24, FloatArray(3) { -it.toFloat() })
            )
        )
        assertEquals(2, parsed.stages.size)
        assertEquals(4, parsed.stages[0].tileSize)
        assertEquals(24, parsed.stages[1].hiddenSize)
        assertEquals(4.5f, parsed.stages[0].weights[9], 0f)
        assertEquals(-2f, parsed.stages[1].weights[2], 0f)
    }

    @Test
    fun `corruption is rejected, never repaired`() {
        val good = pack(Triple(4, 12, FloatArray(8) { 1f }))
        val badMagic = good.copyOf().also { it[0] = 0 }
        assertThrows(IllegalArgumentException::class.java) {
            SslaLiteWeightPack.parse(badMagic)
        }
        val truncated = good.copyOf(good.size - 4)
        assertThrows(IllegalArgumentException::class.java) {
            SslaLiteWeightPack.parse(truncated)
        }
        val nan = pack(Triple(4, 12, FloatArray(8) { if (it == 3) Float.NaN else 1f }))
        assertThrows(IllegalArgumentException::class.java) {
            SslaLiteWeightPack.parse(nan)
        }
    }

    @Test
    fun `detection decode inverts the training targets`() {
        // train_lite: tx = (cx - (tileX + 0.5) * T) / T ; logw = ln(w / T)
        val tile = 16
        val tilesX = 22
        val cx = 175.5f; val cy = 124f; val w = 65f; val h = 154f
        val tileX = (cx / tile).toInt(); val tileY = (cy / tile).toInt()
        val tileIndex = tileY * tilesX + tileX
        val tx = (cx - (tileX + 0.5f) * tile) / tile
        val ty = (cy - (tileY + 0.5f) * tile) / tile
        val detection = SslaLiteLiveEngine.decodeDetection(
            tileIndex, tilesX, tile, tx, ty, ln(w / tile), ln(h / tile),
            score = 0.9f, sensorWidth = 346, sensorHeight = 260
        )
        assertEquals(cx, (detection.box.x1 + detection.box.x2) / 2f, 1e-3f)
        assertEquals(cy, (detection.box.y1 + detection.box.y2) / 2f, 1e-3f)
        assertEquals(w, detection.box.x2 - detection.box.x1, 1e-3f)
        assertEquals(h, detection.box.y2 - detection.box.y1, 1e-3f)
    }

    @Test
    fun `nms keeps the strongest of overlapping boxes`() {
        fun det(score: Float, x: Float) = AlgorithmDetection(
            0, "person", score, AlgorithmBox(x, 10f, x + 50f, 110f)
        )
        val kept = SslaLiteLiveEngine.nonMaxSuppress(
            listOf(det(0.6f, 100f), det(0.9f, 105f), det(0.5f, 300f))
        )
        assertEquals(2, kept.size)
        assertEquals(0.9f, kept[0].score, 0f)
        assertTrue(kept.any { abs(it.box.x1 - 300f) < 1e-3f })
        // Guard the exp clamp: absurd log extents must not explode the box.
        val clamped = SslaLiteLiveEngine.decodeDetection(
            0, 10, 4, 0f, 0f, 50f, 50f, 0.9f, 346, 260
        )
        assertTrue(clamped.box.x2 <= 346f && clamped.box.y2 <= 260f)
    }
}
