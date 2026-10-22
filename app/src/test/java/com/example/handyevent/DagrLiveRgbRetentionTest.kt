package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class DagrLiveRgbRetentionTest {
    private class Fixture(val width: Int = 2, val height: Int = 2) : AutoCloseable {
        val events = EventSourceState(1, true, SensorGeometry(1280, 720))
        val images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val allowed = AtomicBoolean(true)
        val captures = AtomicInteger()
        val session = DagrLiveSession({ error("Metadata must not load a model") }, { events }, { images },
            canProcess = allowed::get, captureHostNs = { frame, _ -> captures.incrementAndGet(); frame.timestampNs })
        fun frame(t: Long, w: Int = width, h: Int = height, generation: Long = 2) =
            OwnedRgbFrame.takeOwnership(ByteArray(w * h * 3), w, h, w, h, 0, 0, 0, t,
                RgbTimestampSource.REALTIME, generation)
        fun roi() = DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(width, height), events.geometry!!,
            AlgorithmBox(0f, 0f, width.toFloat(), height.toFloat()), AlgorithmBox(0f, 0f, 1280f, 720f)), 0)
        override fun close() {
            session.close(); assertTrue(session.awaitClosed(5, TimeUnit.SECONDS))
        }
    }

    @Test fun beforeRoiOnlyMetadataSurvivesAndTimestampAdmissionStillWorks() {
        Fixture().use { f ->
            for (i in 1L..20L) assertTrue(f.session.offerRgb(f.frame(i)))
            assertEquals(0, f.session.inputStats().rgbFramesBuffered)
            assertEquals(0L, f.session.inputStats().rgbBytesBuffered)
            assertEquals(0, f.captures.get())
            assertEquals(20L, f.session.snapshot().rgb?.timestampNs)
            assertEquals("dagr_waiting_for_roi", f.session.snapshot().event?.algorithmId)
            assertFalse(f.session.offerRgb(f.frame(20)))
            assertFalse(f.session.offerRgb(f.frame(19)))
            assertFalse(f.session.offerRgb(f.frame(21, generation = 3)))
            assertEquals(20L, f.session.snapshot().rgb?.timestampNs)
            f.session.setRoi(f.roi())
            // The original revision invalidation resets timestamp admission as well as history.
            assertTrue(f.session.offerRgb(f.frame(1)))
            assertEquals(1, f.session.inputStats().rgbFramesBuffered)
            assertEquals(12L, f.session.inputStats().rgbBytesBuffered)
            assertEquals(1, f.captures.get())
        }
    }

    @Test fun activeRoiKeepsOriginalFrameAndByteBounds() {
        for ((width, expectedFrames) in listOf(2 to 8, 1024 to 5)) Fixture(width, width).use { f ->
            f.session.setRoi(f.roi())
            for (i in 1L..10L) assertTrue(f.session.offerRgb(f.frame(i)))
            assertEquals(expectedFrames, f.session.inputStats().rgbFramesBuffered)
            assertEquals(expectedFrames.toLong() * width * width * 3, f.session.inputStats().rgbBytesBuffered)
            assertEquals(10, f.captures.get())
            assertEquals(10L, f.session.snapshot().rgb?.timestampNs)
            assertFalse(f.session.offerRgb(f.frame(9)))
            assertEquals(expectedFrames, f.session.inputStats().rgbFramesBuffered)
        }
    }

    @Test fun roiClearGeometryMismatchAndPauseReleasePairingHistory() {
        Fixture().use { f ->
            f.session.setRoi(f.roi()); assertTrue(f.session.offerRgb(f.frame(1)))
            f.session.setRoi(null)
            assertTrue(f.session.offerRgb(f.frame(2)))
            assertEquals(0L, f.session.inputStats().rgbBytesBuffered)
            f.session.setRoi(f.roi()); assertTrue(f.session.offerRgb(f.frame(3)))
            // Changed RGB geometry invalidates the ROI, so the mismatching frame is metadata only.
            assertTrue(f.session.offerRgb(f.frame(4, w = 3)))
            assertTrue(f.session.snapshot().message.contains("未推理"))
            assertEquals(0, f.session.inputStats().rgbFramesBuffered)
            assertEquals(0L, f.session.inputStats().rgbBytesBuffered)
            f.session.setRoi(f.roi()); assertTrue(f.session.offerRgb(f.frame(5)))
            f.allowed.set(false)
            assertTrue(f.session.snapshot().message.contains("暂停"))
            assertEquals(0L, f.session.inputStats().rgbBytesBuffered)
            assertFalse(f.session.offerRgb(f.frame(6)))
            f.allowed.set(true)
            assertTrue(f.session.offerRgb(f.frame(7)))
            assertEquals(1, f.session.inputStats().rgbFramesBuffered)
            f.session.close()
            assertEquals(0L, f.session.inputStats().rgbBytesBuffered)
        }
    }
}
