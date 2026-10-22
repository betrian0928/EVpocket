package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/** Clear during a pause must invalidate the ROI even though the pause masks its status text. */
class DagrLivePausedRoiClearTest {
    @Test fun clearingDuringPauseRejectsInFlightPublicationAndFreshEventsAfterResume() {
        val events = EventSourceState(1, true, SensorGeometry(1280, 720))
        val images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val allowed = AtomicBoolean(true)
        val loads = AtomicInteger()
        val eventStarted = CountDownLatch(1)
        val releaseEvent = CountDownLatch(1)
        val frameTimestamp = AtomicLong(1_000_000_000L)
        val session = DagrLiveSession({
            loads.incrementAndGet()
            object : DagrLiveStagedInference {
                override fun prepareRgb(work: DagrLiveWork): DagrLiveRgbStage {
                    val input = DagrImageInput(FloatArray(0),
                        DagrImageTransform.fromFrame(work.frame, DagrImageRoi(0, 0, 2, 2), 320, 215),
                        work.frame.timestampNs, work.frame.timestampSource, 0L)
                    return DagrLiveRgbStage(work, input, DagrRgbResult(emptyList(), emptyList(), 0, 0, 0, 0), 1, 2, 3)
                }
                override fun processEvents(stage: DagrLiveRgbStage): DagrLiveResult {
                    eventStarted.countDown()
                    check(releaseEvent.await(5, TimeUnit.SECONDS))
                    val work = stage.work
                    return DagrLiveResult(RgbDetectionObservation(2, work.frame.timestampNs, images.timestampSource,
                        SensorGeometry(2, 2), emptyList(), 1),
                        AlgorithmFrame("paused_clear_stale_result", 1, work.window.startUs, work.window.endUs,
                            events.geometry!!, emptyList(), 1), 1, 1, 1)
                }
                override fun close() {}
            }
        }, { events }, { images }, canProcess = allowed::get, nanoTime = { 1_000_000_000L })
        fun frame() = OwnedRgbFrame.takeOwnership(ByteArray(12), 2, 2, 2, 2, 0, 0, 0,
            frameTimestamp.incrementAndGet(), RgbTimestampSource.REALTIME, 2)
        try {
            session.setRoi(DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(2, 2), events.geometry!!,
                AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0))
            assertTrue(session.offerRgb(frame()))
            assertTrue(session.offerEvents(intArrayOf(1, 1), intArrayOf(0, 50_000), 2, events))
            assertTrue("Event stage is in flight", eventStarted.await(5, TimeUnit.SECONDS))

            allowed.set(false)
            assertTrue(session.snapshot().message.contains("暂停"))
            session.setRoi(null)
            val paused = session.snapshot()
            assertTrue("Pause legitimately masks the no-ROI status", paused.message.contains("暂停"))
            assertNull(paused.rgb)
            assertNull(paused.event)

            // Resume while the old event stage is still blocked: absence of outputs alone must
            // not substitute for checking that a fresh frame cannot admit new event work.
            allowed.set(true)
            assertTrue(session.offerRgb(frame()))
            assertFalse("Cleared ROI survives resume", session.offerEvents(intArrayOf(1, 1), intArrayOf(100_000, 150_000), 2, events))
            assertTrue(session.snapshot().message.contains("未推理"))
            releaseEvent.countDown()
            val until = System.nanoTime() + 5_000_000_000L
            while (session.inputStats().windowsProcessed < 1 && System.nanoTime() < until) {
                assertNotEquals("Old event output cannot publish after resume", "paused_clear_stale_result", session.snapshot().event?.algorithmId)
                Thread.sleep(2)
            }
            // windowsProcessed increments after processEvents has returned and the revision
            // publication gate has run, so this assertion does not race the stale result.
            assertEquals("Old event stage completed", 1L, session.inputStats().windowsProcessed)
            val resumed = session.snapshot()
            assertTrue(resumed.message.contains("未推理"))
            assertEquals("dagr_waiting_for_roi", resumed.event?.algorithmId)
            assertFalse(session.offerEvents(intArrayOf(1), intArrayOf(200_000), 1, events))
            assertEquals("No extra model load", 1, loads.get())
        } finally {
            releaseEvent.countDown()
            session.close()
            assertTrue(session.awaitClosed(5, TimeUnit.SECONDS))
        }
    }
}
