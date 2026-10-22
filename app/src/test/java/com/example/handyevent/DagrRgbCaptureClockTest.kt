package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class DagrRgbCaptureClockTest {
    @Test fun deliveryDelayIsRemovedDespiteDifferentHostAndBootClockOrigins() {
        assertEquals(900_000_000L,DagrRgbCaptureClock.toHostNs(RgbTimestampSource.REALTIME,
            4_900_000_000L,1_000_000_000L,5_000_000_000L))
    }
    @Test fun unknownAndFutureTimestampsNeverBecomeClaimedCaptureTimes() {
        assertNull(DagrRgbCaptureClock.toHostNs(RgbTimestampSource.UNKNOWN,100,200,200))
        assertNull(DagrRgbCaptureClock.toHostNs(RgbTimestampSource.REALTIME,201,200,200))
    }
    @Test fun oldCaptureDoesNotBecomeFreshJustBecauseItsCallbackArrivedNow() {
        assertEquals(1_000_000_000L,DagrRgbCaptureClock.toHostNs(RgbTimestampSource.REALTIME,
            7_000_000_000L,4_000_000_000L,10_000_000_000L))
    }
}
