package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class DagrLiveMetadataTest {
    private class Fixture : AutoCloseable {
        var events = EventSourceState(1, true, SensorGeometry(1280, 720))
        var images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val allowed = AtomicBoolean(true)
        val session = DagrLiveSession({ error("No model should load for metadata") }, { events }, { images },
            canProcess = allowed::get)
        fun metadata(t: Long, generation: Long = images.generation) = RgbDetectionObservation(generation, t,
            images.timestampSource, SensorGeometry(2, 2), emptyList(), 0)
        fun frame(t: Long, width: Int = 2) = OwnedRgbFrame.takeOwnership(ByteArray(width * 2 * 3),
            width, 2, width, 2, 0, 0, 0, t, images.timestampSource, images.generation)
        fun roi() = DagrLiveRoi(CommonViewRoi(images.generation, events.generation, SensorGeometry(2, 2),
            events.geometry!!, AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0)
        override fun close() { session.close(); assertTrue(session.awaitClosed(5, TimeUnit.SECONDS)) }
    }

    @Test fun firstAlignmentUsesMetadataAndLateMetadataCannotRejectSameFrameColor() {
        Fixture().use { f ->
            assertEquals(DagrRgbDemand.METADATA, f.session.rgbDemand())
            assertTrue(f.session.offerRgbMetadata(f.metadata(100)))
            assertEquals(100L, f.session.snapshot().rgb?.timestampNs)
            assertEquals("dagr_waiting_for_roi", f.session.snapshot().event?.algorithmId)
            assertEquals(0L, f.session.inputStats().rgbBytesBuffered)
            f.session.setRoi(f.roi())
            assertEquals(DagrRgbDemand.COLOR, f.session.rgbDemand())
            // An old listener snapshot may still deliver metadata before this frame's color.
            assertFalse(f.session.offerRgbMetadata(f.metadata(101)))
            assertTrue(f.session.offerRgb(f.frame(101)))
            assertEquals(1, f.session.inputStats().rgbFramesBuffered)
            assertFalse(f.session.offerRgb(f.frame(101)))
            f.session.setRoi(null)
            assertEquals(DagrRgbDemand.METADATA, f.session.rgbDemand())
            assertTrue(f.session.offerRgbMetadata(f.metadata(102)))
            assertEquals(0, f.session.inputStats().rgbFramesBuffered)
        }
    }

    @Test fun metadataRejectsWrongSourceAndTimestampWithoutAdvancingAdmission() {
        Fixture().use { f ->
            assertTrue(f.session.offerRgbMetadata(f.metadata(10)))
            assertFalse(f.session.offerRgbMetadata(f.metadata(10)))
            assertFalse(f.session.offerRgbMetadata(f.metadata(9)))
            assertFalse(f.session.offerRgbMetadata(f.metadata(11, generation = 7)))
            assertFalse(f.session.offerRgbMetadata(f.metadata(11).copy(timestampSource = RgbTimestampSource.UNKNOWN)))
            assertEquals(10L, f.session.snapshot().rgb?.timestampNs)
            assertTrue(f.session.offerRgbMetadata(f.metadata(11)))
            assertEquals(11L, f.session.snapshot().rgb?.timestampNs)
            assertEquals(0, f.session.inputStats().rgbFramesBuffered)
        }
    }

    @Test fun pauseSourceChangeGeometryMismatchAndCloseUpdateDemand() {
        Fixture().use { f ->
            f.session.setRoi(f.roi())
            assertEquals(DagrRgbDemand.COLOR, f.session.rgbDemand())
            f.allowed.set(false)
            assertEquals(DagrRgbDemand.NONE, f.session.rgbDemand())
            assertFalse(f.session.offerRgbMetadata(f.metadata(1)))
            assertFalse(f.session.offerRgb(f.frame(1)))
            f.allowed.set(true)
            assertEquals("pause keeps the same-source ROI", DagrRgbDemand.COLOR, f.session.rgbDemand())
            assertTrue(f.session.offerRgb(f.frame(2, width = 3)))
            assertEquals(DagrRgbDemand.METADATA, f.session.rgbDemand())
            f.session.setRoi(f.roi())
            f.images = f.images.copy(generation = 3)
            assertEquals(DagrRgbDemand.METADATA, f.session.rgbDemand())
            assertFalse(f.session.offerRgbMetadata(f.metadata(3, generation = 2)))
            assertTrue(f.session.offerRgbMetadata(f.metadata(3)))
            f.events = f.events.copy(active = false)
            assertEquals(DagrRgbDemand.NONE, f.session.rgbDemand())
            assertFalse(f.session.offerRgbMetadata(f.metadata(4)))
            f.session.close()
            assertEquals(DagrRgbDemand.NONE, f.session.rgbDemand())
            assertFalse(f.session.offerRgbMetadata(f.metadata(5)))
            assertFalse(f.session.offerRgb(f.frame(5)))
        }
    }
}
