package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class ConsumerSuspensionStateTest {
    @Test fun coolingCannotResumeACalibrationPause() {
        val state = ConsumerSuspensionState()
        assertTrue(state.setManual(true))
        assertTrue(state.setThermal(true))
        assertTrue(state.setThermal(false))
        assertFalse(state.pausedByThermal)
        assertTrue(state.paused)
        assertFalse(state.setManual(false))
    }

    @Test fun closingCalibrationCannotOverrideThermalPause() {
        val state = ConsumerSuspensionState()
        assertTrue(state.setThermal(true))
        assertTrue(state.setManual(true))
        assertTrue(state.setManual(false))
        assertTrue(state.pausedByThermal)
        assertFalse(state.setThermal(false))
        assertFalse(state.paused)
    }
}
