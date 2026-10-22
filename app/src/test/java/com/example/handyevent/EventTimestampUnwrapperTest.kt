package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class EventTimestampUnwrapperTest {
    @Test fun signedIntBoundaryKeepsTimeIncreasing() {
        val clock = EventTimestampUnwrapper().also { it.reset(1) }
        assertEquals(2_147_483_647L, clock.unwrap(Int.MAX_VALUE, 1))
        assertEquals(2_147_483_648L, clock.unwrap(Int.MIN_VALUE, 1))
        assertEquals(2_147_483_650L, clock.unwrap(Int.MIN_VALUE + 2, 1))
    }

    @Test fun unsigned32WrapIsExtendedAndEqualTimestampsAreAllowed() {
        val clock = EventTimestampUnwrapper().also { it.reset(1) }
        assertEquals(4_294_967_295L, clock.unwrap(-1, 1))
        assertEquals(4_294_967_296L, clock.unwrap(0, 1))
        assertEquals(4_294_967_296L, clock.unwrap(0, 1))
        assertEquals(4_294_967_301L, clock.unwrap(5, 1))
    }

    @Test fun backwardsOrAmbiguousHalfCycleDoesNotPoisonTheNextTimestamp() {
        val clock = EventTimestampUnwrapper().also { it.reset(1) }
        assertEquals(100L, clock.unwrap(100, 1))
        assertNull(clock.unwrap(99, 1))
        assertNull(clock.unwrap((100L + (1L shl 31)).toInt(), 1))
        assertEquals(101L, clock.unwrap(101, 1))
    }

    @Test fun resetNeedsExplicitGenerationAndDoesNotReuseThePreviousEpoch() {
        val clock = EventTimestampUnwrapper()
        assertNull(clock.unwrap(0, 1))
        clock.reset(1)
        clock.unwrap(-1, 1)
        clock.unwrap(0, 1)
        assertNull(clock.unwrap(1, 2))
        clock.reset(2)
        assertNull(clock.unwrap(2, 1))
        assertEquals(1L, clock.unwrap(1, 2))
    }
}
