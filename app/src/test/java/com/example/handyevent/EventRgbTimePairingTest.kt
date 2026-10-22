package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class EventRgbTimePairingTest {
    private val anchor = 10_000_000_000L
    private fun relation(error: Long = 0L) = EventRgbClockRelation(1, 2,
        1_000_000, anchor, 950_000, 1_100_000, error, "test measured anchor")
    private fun frame(offsetNs: Long, generation: Long = 2,
        source: RgbTimestampSource = RgbTimestampSource.REALTIME, width: Int = 1) =
        OwnedRgbFrame.takeOwnership(ByteArray(width * 3), width, 1, width, 1, 0, 0,
            0, anchor + offsetNs, source, generation)
    private fun buffer(maxFrames: Int = 8, maxBytes: Long = 1024,
        maxAge: Long = 100_000_000, maxSkew: Long = 20_000_000) =
        EventRgbTimePairing(maxFrames, maxBytes, maxAge, maxSkew).also {
            it.reset(1, 2); it.setClockRelation(relation())
        }
    private fun window(reference: Long = 1_000_000, generation: Long = 1) =
        EventWindowTime(generation, 999_900, 1_050_000, reference)

    @Test fun explicitWindowReferenceSelectsStartImageRatherThanNextImage() {
        val buffer = buffer()
        val first = frame(0)
        buffer.offer(first)
        buffer.offer(frame(50_000_000))
        assertSame(first, buffer.select(window(), anchor + 60_000_000).match!!.frame)
        assertEquals(anchor + 50_000_000,
            buffer.select(window(1_050_000), anchor + 60_000_000).match!!.frame.timestampNs)
    }

    @Test fun unknownClockAndUnmeasuredRelationsNeverProduceAPair() {
        val buffer = buffer()
        assertEquals(EventRgbTimePairing.Admission.UNKNOWN_CLOCK,
            buffer.offer(frame(0, source = RgbTimestampSource.UNKNOWN)))
        buffer.offer(frame(0))
        buffer.setClockRelation(null)
        assertEquals(EventRgbTimePairing.Unpaired.NO_CLOCK_RELATION,
            buffer.select(window(), anchor).unpaired)
    }

    @Test fun uncertaintyMustFitTogetherWithObservedSkew() {
        val buffer = buffer(maxSkew = 20)
        buffer.offer(frame(12))
        buffer.setClockRelation(relation(8))
        assertEquals(20L, buffer.select(window(), anchor + 20).match!!.worstCaseSkewNs)
        buffer.setClockRelation(relation(9))
        assertEquals(EventRgbTimePairing.Unpaired.EXCESSIVE_SKEW,
            buffer.select(window(), anchor + 20).unpaired)
        buffer.setClockRelation(relation(21))
        assertEquals(EventRgbTimePairing.Unpaired.CLOCK_UNCERTAIN,
            buffer.select(window(), anchor + 20).unpaired)
    }

    @Test fun fullWindowMustStayInsideTheMeasuredValidityInterval() {
        val buffer = buffer()
        buffer.offer(frame(0))
        val expired = EventWindowTime(1, 999_900, 1_100_001, 1_000_000)
        assertEquals(EventRgbTimePairing.Unpaired.OUTSIDE_CLOCK_VALIDITY,
            buffer.select(expired, anchor).unpaired)
    }

    @Test fun lateAndFutureFramesCannotBecomeFreshMatches() {
        val buffer = buffer(maxAge = 100, maxSkew = 1000)
        buffer.offer(frame(0))
        assertNotNull(buffer.select(window(), anchor + 100).match)
        assertEquals(EventRgbTimePairing.Unpaired.NO_FRESH_FRAME,
            buffer.select(window(), anchor + 101).unpaired)
        assertEquals(0L, buffer.retainedBytes())
        buffer.offer(frame(200))
        assertEquals(EventRgbTimePairing.Unpaired.NO_FRESH_FRAME,
            buffer.select(window(), anchor + 101).unpaired)
    }

    @Test fun boundedCountAndBytesEvictOldestWithoutChangingHeldPixels() {
        val buffer = buffer(maxFrames = 2, maxBytes = 9, maxSkew = 10)
        val held = frame(0, width = 2)
        buffer.offer(held)
        val selected = buffer.select(window(), anchor).match!!
        val pixels = held.copyRgbBytes()
        buffer.offer(frame(1, width = 2))
        assertEquals(6L, buffer.retainedBytes())
        buffer.offer(frame(2))
        assertEquals(9L, buffer.retainedBytes())
        buffer.offer(frame(3))
        assertEquals(6L, buffer.retainedBytes())
        assertEquals(anchor + 2, buffer.select(window(), anchor + 5).match!!.frame.timestampNs)
        assertArrayEquals(pixels, selected.frame.copyRgbBytes())
        assertEquals(EventRgbTimePairing.Admission.TOO_LARGE, buffer.offer(frame(4, width = 4)))
        assertEquals(6L, buffer.retainedBytes())
    }

    @Test fun reconnectRejectsOldFramesWindowsRelationsAndInFlightResults() {
        val buffer = buffer()
        buffer.offer(frame(0))
        val selected = buffer.select(window(), anchor).match!!
        assertTrue(buffer.isCurrent(selected))
        assertFalse(this.buffer().isCurrent(selected))
        buffer.reset(3, 4)
        assertFalse(buffer.isCurrent(selected))
        assertEquals(0L, buffer.retainedBytes())
        assertEquals(EventRgbTimePairing.Admission.WRONG_GENERATION, buffer.offer(frame(1)))
        assertEquals(EventRgbTimePairing.Unpaired.WRONG_GENERATION,
            buffer.select(window(), anchor).unpaired)
        assertThrows(IllegalArgumentException::class.java) { buffer.setClockRelation(relation()) }
        assertEquals(EventRgbTimePairing.Unpaired.NO_CLOCK_RELATION,
            buffer.select(window(generation = 3), anchor).unpaired)
    }

    @Test fun changingClockMeasurementInvalidatesWorkAlreadySelected() {
        val buffer = buffer()
        buffer.offer(frame(0))
        val selected = buffer.select(window(), anchor).match!!
        buffer.setClockRelation(relation())
        assertFalse(buffer.isCurrent(selected))
        assertTrue(buffer.isCurrent(buffer.select(window(), anchor).match!!))
    }

    @Test fun resultDeadlineIsCheckedEvenWhenItsStreamGenerationIsStillCurrent() {
        val buffer = buffer()
        buffer.offer(frame(0))
        val selected = buffer.select(window(), anchor).match!!
        assertTrue(buffer.canPublish(selected, anchor + 100, 100))
        assertFalse(buffer.canPublish(selected, anchor + 101, 100))
        assertTrue(buffer.isCurrent(selected))
        assertFalse(buffer.canPublish(selected, anchor - 1, 100))
        buffer.setClockRelation(null)
        assertFalse(buffer.canPublish(selected, anchor, 100))
    }

    @Test fun equalDistancePrefersEarlierAndDuplicateOrReorderedFramesAreRejected() {
        val buffer = buffer()
        buffer.offer(frame(-10))
        buffer.offer(frame(10))
        assertEquals(EventRgbTimePairing.Admission.OUT_OF_ORDER, buffer.offer(frame(10)))
        assertEquals(EventRgbTimePairing.Admission.OUT_OF_ORDER, buffer.offer(frame(9)))
        assertEquals(anchor - 10, buffer.select(window(), anchor + 15).match!!.frame.timestampNs)
    }

    @Test fun anchoredMappingPreservesLongTimestampsAndRationalClockDrift() {
        val clock = relation().copy(eventAnchorUs = 41_675_400_198L,
            validFromEventUs = 41_675_000_000L, validUntilEventUs = 41_680_000_000L,
            rateNumerator = 1_000_001, rateDenominator = 1000)
        assertEquals(anchor, clock.toPhoneNs(clock.eventAnchorUs))
        assertEquals(anchor + 1_000_001_000, clock.toPhoneNs(clock.eventAnchorUs + 1_000_000))
        assertEquals(anchor - 100_000_100, clock.toPhoneNs(clock.eventAnchorUs - 100_000))
        assertEquals(1L, clock.totalErrorNs)
    }

    @Test fun invalidMetadataAndOverflowCannotTurnIntoAMatchingTimestamp() {
        assertThrows(IllegalArgumentException::class.java) { relation().copy(rateDenominator = 0) }
        assertThrows(IllegalArgumentException::class.java) { relation().copy(measurementErrorNs = -1) }
        assertThrows(IllegalArgumentException::class.java) { EventWindowTime(1, 10, 20, 21) }
        assertNull(relation().toPhoneNs(1_100_001))
        val buffer = buffer()
        buffer.setClockRelation(relation().copy(phoneAnchorNs = Long.MAX_VALUE))
        assertEquals(EventRgbTimePairing.Unpaired.CLOCK_OVERFLOW,
            buffer.select(window(1_000_001), anchor).unpaired)
    }
}
