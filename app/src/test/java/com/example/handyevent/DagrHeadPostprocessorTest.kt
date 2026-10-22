package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class DagrHeadPostprocessorTest {
    private fun scale(
        cls: FloatArray = floatArrayOf(0f, 0f),
        reg: FloatArray = floatArrayOf(.5f, .5f, 0f, 0f),
        obj: FloatArray = floatArrayOf(0f),
    ) = DagrHeadScale(1, 1, 8, 2, cls, reg, obj)

    @Test fun decodeUsesGridStrideAndLeavesCoordinatesUnclipped() {
        val s = DagrHeadScale(1, 2, 8, 2, floatArrayOf(0f, 0f, -1f, -1f),
            floatArrayOf(0f, .5f, 0f, .5f, 0f, 0f, 0f, 0f), floatArrayOf(0f, 0f))
        val detections = DagrHeadPostprocessor.decode(listOf(s), 16, 8, filtering = false)
        assertEquals(2, detections.size)
        assertEquals(-4f, detections[0].x1, 0f)
        assertEquals(-4f, detections[0].y1, 0f)
        assertEquals(8f, detections[1].x1, 0f)
        assertEquals(16f, detections[1].x2, 0f)
        assertEquals(.25f, detections[0].score, 0f)
    }

    @Test fun preservesUpstreamSquaredClassConfidenceMask() {
        val s = scale()
        assertTrue(DagrHeadPostprocessor.decode(listOf(s), 8, 8, confidenceThreshold = .2f).isEmpty())
        assertEquals(1, DagrHeadPostprocessor.decode(listOf(s), 8, 8, confidenceThreshold = .125f).size)
        assertEquals(1, DagrHeadPostprocessor.decode(listOf(s), 8, 8, confidenceThreshold = 1f, filtering = false).size)
    }

    @Test fun fusesAllThreeRawMapsWithoutMutatingInputs() {
        val a = scale(floatArrayOf(1f, -1f), floatArrayOf(.25f, .25f, 0f, 0f), floatArrayOf(1f))
        val b = scale(floatArrayOf(-1f, 1f), floatArrayOf(.25f, .25f, 0f, 0f), floatArrayOf(-1f))
        val fused = DagrHeadPostprocessor.fuseAligned(a, b)
        val d = DagrHeadPostprocessor.decode(listOf(fused), 8, 8).single()
        assertEquals(.25f, d.score, 0f)
        assertEquals(0f, d.x1, 0f)
        assertEquals(8f, d.x2, 0f)
        assertEquals(1f, a.cls[0], 0f)
        assertEquals(-1f, b.obj[0], 0f)
    }

    @Test fun nmsSuppressesOverlappingSameClassAcrossScales() {
        val a = scale(floatArrayOf(2f, -2f))
        val b = scale(floatArrayOf(1f, -2f))
        val c = scale(floatArrayOf(-2f, 2f))
        val detections = DagrHeadPostprocessor.decode(listOf(a, b, c), 8, 8)
        assertEquals(listOf(0, 2), detections.map { it.anchorIndex })
        assertEquals(listOf(0, 1), detections.map { it.classId })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonFiniteLogits() { scale(obj = floatArrayOf(Float.NaN)) }

    @Test fun preservesCoordinateOffsetNmsForOutOfFrameBoxes() {
        val a = scale(floatArrayOf(2f, -2f))
        val b = scale(floatArrayOf(-2f, 1f), floatArrayOf(-.625f, -.625f, 0f, 0f))
        // Class1's [-9,-9,-1,-1] gets offset9 and overlaps class0's [0,0,8,8].
        val detections = DagrHeadPostprocessor.decode(listOf(a, b), 8, 8)
        assertEquals(listOf(0), detections.map { it.anchorIndex })
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsBoxOverflow() {
        DagrHeadPostprocessor.decode(listOf(scale(reg = floatArrayOf(0f, 0f, 1000f, 0f))), 8, 8)
    }
}
