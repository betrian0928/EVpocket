package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class EventPersonPostprocessorTest {
    private fun predictions(vararg boxes: FloatArray) = Array(5) { c -> FloatArray(boxes.size) { boxes[it][c] } }

    @Test fun highestScoreAfterTheFirst300AnchorsIsNotLost() {
        val raw = Array(5) { FloatArray(301) }
        for (i in 0..300) {
            raw[0][i] = 192f; raw[1][i] = 320f; raw[2][i] = 60f; raw[3][i] = 120f
            raw[4][i] = if (i == 300) 0.99f else 0.31f
        }
        val actual = EventPersonPostprocessor.decode(raw)
        assertEquals(1, actual.size)
        assertEquals(0.99f, actual.single().score, 0f)
    }

    @Test fun boxesReturnToEventSensorCoordinatesAndStayInsideItsImage() {
        val raw = predictions(floatArrayOf(192f, 320f, 384f, 216f, 0.9f))
        val box = EventPersonPostprocessor.decode(raw).single().box
        assertEquals(0f, box.x1, 0f); assertEquals(0f, box.y1, 0f)
        assertEquals(1280f, box.x2, 0.001f); assertEquals(720f, box.y2, 0.001f)
    }

    @Test fun paddingOnlyAndNonpositiveBoxesAreDiscarded() {
        val raw = predictions(floatArrayOf(100f, 100f, 20f, 30f, 0.9f),
            floatArrayOf(100f, 300f, -1f, 20f, 0.9f), floatArrayOf(100f, 300f, 20f, 0f, 0.9f))
        assertTrue(EventPersonPostprocessor.decode(raw).isEmpty())
    }

    @Test fun greedyNmsKeepsDisjointBoxesAndHasStableAnchorTies() {
        val raw = predictions(floatArrayOf(100f, 300f, 20f, 20f, 0.8f),
            floatArrayOf(101f, 300f, 20f, 20f, 0.8f), floatArrayOf(300f, 300f, 20f, 20f, 0.8f))
        val actual = EventPersonPostprocessor.decode(raw)
        assertEquals(2, actual.size)
        assertEquals(90f / 0.3f, actual[0].box.x1, 0.001f)
        assertEquals(290f / 0.3f, actual[1].box.x1, 0.001f)
    }

    @Test fun malformedAndNonfiniteOutputsFailInsteadOfBecomingQuietDetections() {
        assertThrows(IllegalArgumentException::class.java) { EventPersonPostprocessor.decode(Array(4) { FloatArray(1) }) }
        val raw = predictions(floatArrayOf(100f, 300f, 20f, 20f, 0.9f))
        raw[4][0] = Float.NaN
        assertThrows(IllegalArgumentException::class.java) { EventPersonPostprocessor.decode(raw) }
        raw[4][0] = 1.1f
        assertThrows(IllegalArgumentException::class.java) { EventPersonPostprocessor.decode(raw) }
        raw[4][0] = 0.9f
        assertEquals(1, EventPersonPostprocessor.decode(raw).size)
    }

    @Test fun thresholdIsInclusiveAndDecodingDoesNotMutateRawValues() {
        val raw = predictions(floatArrayOf(100f, 300f, 20f, 20f, 0.3f))
        val before = raw.map { it.copyOf() }
        assertEquals(1, EventPersonPostprocessor.decode(raw).size)
        for (c in raw.indices) assertArrayEquals(before[c], raw[c], 0f)
        assertTrue(EventPersonPostprocessor.decode(Array(5) { FloatArray(0) }).isEmpty())
    }

    @Test fun measuredSigmoidRoundoffIsBoundedAndDoesNotRelaxDetectionThreshold() {
        val raw = predictions(floatArrayOf(100f, 300f, 20f, 20f, -5.9604645e-8f))
        assertTrue(EventPersonPostprocessor.decode(raw).isEmpty())
        raw[4][0] = 1f + Math.ulp(1f)
        assertEquals(1f, EventPersonPostprocessor.decode(raw).single().score, 0f)
        raw[4][0] = 1f + 2 * Math.ulp(1f)
        assertThrows(IllegalArgumentException::class.java) { EventPersonPostprocessor.decode(raw) }
        raw[4][0] = -2 * Math.ulp(1f)
        assertThrows(IllegalArgumentException::class.java) { EventPersonPostprocessor.decode(raw) }
    }
}
