package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class CameraThermalControllerTest {
    @Test fun normalTargetPrefersSupportedFixedThirty() {
        assertEquals(range(30, 30), chooseThermalFpsRange(
            listOf(range(15, 30), range(30, 30), range(30, 60)), 30))
    }

    @Test fun warmTargetActuallyCapsAtFifteenWhenSupported() {
        assertEquals(range(15, 15), chooseThermalFpsRange(
            listOf(range(7, 15), range(15, 15), range(15, 30), range(30, 30)), 15))
    }

    @Test fun picksHighestAvailableCapBelowTarget() {
        assertEquals(range(10, 10), chooseThermalFpsRange(
            listOf(range(5, 5), range(5, 10), range(10, 10), range(15, 30)), 15))
    }

    @Test fun unsupportedFifteenDoesNotInventFixedFifteen() {
        assertEquals(range(15, 30), chooseThermalFpsRange(
            listOf(range(7, 30), range(15, 30), range(30, 30), range(30, 60)), 15))
    }

    @Test fun fallbackKeepsTargetInRangeIfPossible() {
        assertEquals(range(7, 30), chooseThermalFpsRange(
            listOf(range(7, 30), range(15, 30), range(30, 30)), 10))
        assertEquals(range(15, 30), chooseThermalFpsRange(
            listOf(range(15, 30), range(30, 30)), 10))
    }

    @Test fun invalidCapabilitiesNeverBecomeCaptureRequests() {
        assertNull(chooseThermalFpsRange(emptyList(), 15))
        assertNull(chooseThermalFpsRange(listOf(range(0, 15), range(30, 15)), 15))
    }

    @Test(expected = IllegalArgumentException::class)
    fun zeroTargetIsRejected() {
        chooseThermalFpsRange(listOf(range(15, 15)), 0)
    }

    @Test fun newestRequestSupersedesOutOfOrderCompletion() {
        val gate = CameraThermalRequestGate()
        val normal = gate.begin()
        val warm = gate.begin()
        assertFalse(gate.accepts(normal))
        assertTrue(gate.accepts(warm))
    }

    @Test fun closeOrRebindRejectsOldFutureEvenBeforeNextRequest() {
        val gate = CameraThermalRequestGate()
        val oldBinding = gate.begin()
        gate.invalidate()
        assertFalse(gate.accepts(oldBinding))
        val newBinding = gate.begin()
        assertTrue(gate.accepts(newBinding))
        assertFalse(gate.accepts(oldBinding))
    }

    private fun range(lower: Int, upper: Int) = CameraThermalFpsRange(lower, upper)
}
