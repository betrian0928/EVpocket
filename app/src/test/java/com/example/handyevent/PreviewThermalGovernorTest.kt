package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class PreviewThermalGovernorTest {
    @Test fun severeKeepsPreviewWhileCriticalSleepsCamera() {
        val g = PreviewThermalGovernor()
        val severe = g.update(3, 0)
        assertFalse(severe.inferencePaused)
        assertFalse(severe.cameraPaused)
        assertEquals(10, severe.eventFps)
        assertEquals(15, severe.cameraFps)
        assertTrue(g.update(4, 1).cameraPaused)
        assertTrue(g.update(4, 2).inferencePaused)
    }
    @Test fun stableModerateRecoversWithoutWaitingForLight() {
        val g = PreviewThermalGovernor()
        g.update(3, 0)
        assertEquals(3, g.update(2, 100).tier)
        assertEquals(3, g.update(2, 10_099).tier)
        val recovered = g.update(2, 10_100)
        assertFalse(recovered.inferencePaused)
        assertEquals(15, recovered.eventFps)
    }
    @Test fun reheatingRestartsRecoveryAndCriticalCannotReopenAtSevere() {
        val g = PreviewThermalGovernor()
        g.update(4, 0)
        assertTrue(g.update(3, 100_000).cameraPaused)
        g.update(2, 100_001)
        g.update(3, 109_999)
        assertTrue(g.update(2, 120_000).cameraPaused)
        assertFalse(g.update(2, 130_000).cameraPaused)
    }
    @Test fun recoveryCannotUndoManualPause() {
        val g = PreviewThermalGovernor()
        val state = ConsumerSuspensionState()
        state.setManual(true)
        state.setThermal(g.update(3, 0).inferencePaused)
        state.setThermal(g.update(2, 1).inferencePaused)
        state.setThermal(g.update(2, 10_001).inferencePaused)
        assertTrue(state.pausedManually)
        assertTrue(state.paused)
        assertFalse(state.pausedByThermal)
    }
    @Test fun monotonicClockRegressionCannotPrematurelyRecover() {
        val g = PreviewThermalGovernor()
        g.update(3, 30_000)
        g.update(2, 40_000)
        assertEquals(3, g.update(2, 100).tier)
        assertEquals(3, g.update(2, 10_099).tier)
        assertEquals(2, g.update(2, 10_100).tier)
    }
}
