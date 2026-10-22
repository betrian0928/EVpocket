package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class EventPreviewCadenceTest {
    @org.junit.Test fun `thermal low FPS does not impose a four hundred millisecond trail`() {
        org.junit.Assert.assertEquals(50, previewAccumulationWindowMs(10, 200_000.0, true))
        org.junit.Assert.assertEquals(400, previewAccumulationWindowMs(10, 200_000.0, false))
        org.junit.Assert.assertEquals(500, previewAccumulationWindowMs(500, 200_000.0, true))
        org.junit.Assert.assertEquals(34, previewAccumulationWindowMs(10, 16_666.667, false))
    }
    @Test fun healthyThermalPacingDoesNotLookLikeOverload() {
        for (target in listOf(5f, 15f, 30f, 60f)) {
            val health = assessPreviewCadence(target, 1_000f / target, target, 10_000)
            assertFalse("target=$target", health.overloaded)
            assertTrue("target=$target", health.comfortablyStable)
        }
    }

    @Test fun actualFrameRateAndGapFailuresStillReducePreviewWork() {
        assertTrue(assessPreviewCadence(5f, 70f, 15f, 10_000).overloaded)
        assertTrue(assessPreviewCadence(5f, 400f, 5f, 10_000).overloaded)
        assertTrue(assessPreviewCadence(15f, 70f, 15f, 300_000).overloaded)
    }

    @Test fun sixtyHzThresholdsRetainOriginalBehavior() {
        assertTrue(assessPreviewCadence(54.9f, 20f, 60f, 10_000).overloaded)
        assertTrue(assessPreviewCadence(60f, 28.1f, 60f, 10_000).overloaded)
        val marginal = assessPreviewCadence(57f, 25f, 60f, 10_000)
        assertFalse(marginal.overloaded)
        assertFalse(marginal.comfortablyStable)
        assertTrue(assessPreviewCadence(58f, 23.9f, 60f, 10_000).comfortablyStable)
    }
}
