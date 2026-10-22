package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression for the field failure "Listener crashed: length=300000; index=-2": the
 * thinning phase is carried across batches, and when the thermal governor shrinks the
 * stride a stale phase made the first index negative on the decode thread, every batch.
 */
class SslaLiteThinningTest {
    @Test
    fun `the exact field failure - stride shrinks below the carried phase`() {
        // Old stride 100 left phase 52; the governor drops the stride to 50.
        val (first, next) = SslaLiteLiveEngine.thinStep(phase = 52, stride = 50, count = 1000)
        assertTrue("first index must never be negative, was $first", first >= 0)
        assertTrue(next in 0 until 50)
    }

    @Test
    fun `indices stay in range and uniformly spaced across stride changes`() {
        var phase = 0
        var stride = 1
        val strides = intArrayOf(1, 100, 100, 37, 300, 7, 1, 250, 3)
        for ((batch, newStride) in strides.withIndex()) {
            stride = newStride
            val count = 500 + batch * 37
            val (first, next) = SslaLiteLiveEngine.thinStep(phase, stride, count)
            if (stride > 1) {
                assertTrue("batch $batch first=$first", first >= 0)
                // Every picked index is in range and consecutive picks are stride apart.
                var index = first
                var previous = -1
                while (index < count) {
                    assertTrue(index in 0 until count)
                    if (previous >= 0) assertEquals(stride, index - previous)
                    previous = index
                    index += stride
                }
                assertTrue(next in 0 until stride)
            } else {
                assertEquals(0, first)
            }
            phase = next
        }
    }

    @Test
    fun `phase continuity keeps global spacing across batch boundaries`() {
        // With a constant stride, the gap across a batch boundary must also equal the
        // stride: the last pick of batch N and the first of batch N+1 are stride apart
        // in the concatenated stream.
        val stride = 7
        var phase = 0
        var globalOffset = 0
        val picks = mutableListOf<Int>()
        for (count in intArrayOf(23, 5, 40, 7, 61)) {
            val (first, next) = SslaLiteLiveEngine.thinStep(phase, stride, count)
            var index = first
            while (index < count) {
                picks.add(globalOffset + index)
                index += stride
            }
            phase = next
            globalOffset += count
        }
        for (i in 1 until picks.size) {
            assertEquals("gap at pick $i", stride, picks[i] - picks[i - 1])
        }
    }
}
