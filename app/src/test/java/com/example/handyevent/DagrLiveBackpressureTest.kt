package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class DagrLiveBackpressureTest {
    private class Fixture(candidate: Boolean) : AutoCloseable {
        val clock = AtomicLong(1_000_000_000L)
        val timer = DagrLiveCooldownTest.Timer(clock)
        val allowed = AtomicBoolean(true)
        val events = EventSourceState(1, true, SensorGeometry(1280, 720))
        val images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val prepared = LinkedBlockingQueue<Long>()
        val processing = LinkedBlockingQueue<Long>()
        val inputDone = LinkedBlockingQueue<String>()
        val release = List(8) { CountDownLatch(1) }
        val session = DagrLiveSession({ object : DagrLiveStagedInference {
            override fun prepareRgb(work: DagrLiveWork): DagrLiveRgbStage {
                prepared.add(work.window.startUs)
                val input = DagrImageInput(FloatArray(0), DagrImageTransform.fromFrame(work.frame,
                    DagrImageRoi(0, 0, 2, 2), 320, 215), work.frame.timestampNs, work.frame.timestampSource, 0)
                return DagrLiveRgbStage(work, input, DagrRgbResult(emptyList(), emptyList(), 0, 0, 0, 0),
                    clock.get(), clock.get(), clock.get())
            }
            override fun processEvents(stage: DagrLiveRgbStage): DagrLiveResult {
                val work = stage.work
                processing.add(work.window.startUs)
                check(release[(work.window.startUs / 50_000).toInt()].await(5, TimeUnit.SECONDS))
                return DagrLiveResult(RgbDetectionObservation(2, work.frame.timestampNs,
                    images.timestampSource, SensorGeometry(2, 2), emptyList(), 1),
                    AlgorithmFrame("backpressure_test", 1, work.window.startUs, work.window.endUs,
                        events.geometry!!, emptyList(), 1), 1, 1, 1)
            }
            override fun close() {}
        } }, { events }, { images }, canProcess = allowed::get, nanoTime = clock::get,
            logger = inputDone::add, statsLogIntervalNs = 0, rgbWorker = timer, rgbBackpressure = candidate)
        init {
            session.setRoi(DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(2, 2), events.geometry!!,
                AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0))
            image()
        }
        fun image() = assertTrue(session.offerRgb(OwnedRgbFrame.takeOwnership(ByteArray(12), 2, 2, 2, 2,
            0, 0, 0, clock.get(), RgbTimestampSource.REALTIME, 2)))
        fun batch(vararg t: Int) {
            assertTrue(session.offerEvents(IntArray(t.size) { 1 }, t, t.size, events))
            assertNotNull(inputDone.poll(5, TimeUnit.SECONDS))
        }
        fun waitUntil(predicate: () -> Boolean) {
            val end = System.nanoTime() + 5_000_000_000L
            while (!predicate() && System.nanoTime() < end) Thread.sleep(2)
            assertTrue(predicate())
        }
        fun blockEventAndFillStage() {
            batch(0, 50_000); timer.fire()
            assertEquals(0L, prepared.poll(5, TimeUnit.SECONDS))
            assertEquals(0L, processing.poll(5, TimeUnit.SECONDS))
            batch(100_000); timer.fire()
            assertEquals(50_000L, prepared.poll(5, TimeUnit.SECONDS))
            assertTrue(processing.isEmpty())
        }
        override fun close() {
            session.close(); release.forEach { it.countDown() }
            assertTrue(session.awaitClosed(5, TimeUnit.SECONDS)); timer.shutdownNow()
        }
    }

    @Test fun referenceReplacesComputedStagesWhileCandidateReplacesOnlyUncomputedPending() {
        for (candidate in listOf(false, true)) Fixture(candidate).use { f ->
            f.blockEventAndFillStage()
            for (endUs in listOf(150_000, 200_000)) {
                f.batch(endUs)
                if (!candidate) {
                    f.timer.fire()
                    assertEquals((endUs - 50_000).toLong(), f.prepared.poll(5, TimeUnit.SECONDS))
                } else assertTrue("full stage must not schedule repeated RGB work", f.timer.wakes.isEmpty())
            }
            val blocked = f.session.inputStats()
            assertEquals(candidate, blocked.rgbBackpressureEnabled)
            assertEquals(if (candidate) 2L else 4L, blocked.rgbStagesPrepared)
            assertEquals(if (candidate) 0L else 2L, blocked.stagedReplaced)
            assertEquals(if (candidate) 1L else 2L, blocked.windowsReplaced)
            assertTrue(blocked.toJson().contains("\"rgbBackpressureEnabled\":$candidate"))
            f.release[0].countDown()
            assertEquals(if (candidate) 50_000L else 150_000L, f.processing.poll(5, TimeUnit.SECONDS))
            if (candidate) {
                // As soon as stage 50k is taken, prepare the latest pending 150k while it runs.
                f.timer.fire()
                assertEquals(150_000L, f.prepared.poll(5, TimeUnit.SECONDS))
                assertTrue(f.processing.isEmpty())
                f.release[1].countDown()
                assertEquals(150_000L, f.processing.poll(5, TimeUnit.SECONDS))
            }
            f.release[3].countDown()
            f.waitUntil { f.session.inputStats().windowsProcessed == if (candidate) 3L else 2L }
            assertEquals(150_000L, f.session.snapshot().event?.windowStartTimestampUs)
            assertEquals(0L, f.session.inputStats().windowsStale)
        }
    }

    @Test fun bothPreparedAndPendingWindowsStillExpireAtExistingAdmissionLimit() {
        Fixture(true).use { f ->
            f.blockEventAndFillStage(); f.batch(150_000)
            f.clock.addAndGet(500_000_001L)
            f.release[0].countDown()
            f.waitUntil { f.session.inputStats().windowsStale == 1L }
            f.timer.fire() // Pending was also received before the 500 ms limit.
            assertEquals(2L, f.session.inputStats().windowsStale)
            assertTrue(f.prepared.isEmpty()); assertTrue(f.processing.isEmpty())
            assertEquals(2L, f.session.inputStats().rgbStagesPrepared)
            f.image(); f.batch(200_000); f.timer.fire()
            assertEquals(150_000L, f.prepared.poll(5, TimeUnit.SECONDS))
            assertEquals(150_000L, f.processing.poll(5, TimeUnit.SECONDS))
            f.release[3].countDown()
            f.waitUntil { f.session.inputStats().windowsProcessed == 2L }
        }
    }

    @Test fun pauseClearsFilledStageAndPendingWithoutPublishingOrBlockingResume() {
        Fixture(true).use { f ->
            f.blockEventAndFillStage(); f.batch(150_000)
            f.allowed.set(false)
            assertTrue(f.session.snapshot().message.contains("暂停"))
            f.release[0].countDown()
            f.waitUntil { f.session.inputStats().windowsProcessed == 1L }
            assertNull(f.session.snapshot().event)
            assertTrue(f.timer.wakes.isEmpty()); assertTrue(f.processing.isEmpty())
            f.allowed.set(true); f.session.snapshot()
            f.clock.incrementAndGet(); f.image(); f.batch(150_000, 200_000); f.timer.fire()
            assertEquals(150_000L, f.prepared.poll(5, TimeUnit.SECONDS))
            assertEquals(150_000L, f.processing.poll(5, TimeUnit.SECONDS))
            f.release[3].countDown()
            f.waitUntil { f.session.inputStats().windowsProcessed == 2L }
            assertEquals(150_000L, f.session.snapshot().event?.windowStartTimestampUs)
        }
    }

    @Test fun closeWithFullStageAndPendingWaitsOnlyForInFlightWork() {
        Fixture(true).use { f ->
            f.blockEventAndFillStage(); f.batch(150_000)
            f.session.close()
            assertFalse("in-flight event still owns the processor", f.session.awaitClosed(0, TimeUnit.SECONDS))
            f.release[0].countDown()
            assertTrue(f.session.awaitClosed(5, TimeUnit.SECONDS))
            assertTrue(f.prepared.isEmpty()); assertTrue(f.processing.isEmpty()); assertTrue(f.timer.wakes.isEmpty())
            assertEquals(2L, f.session.inputStats().rgbStagesPrepared)
            assertNull(f.session.snapshot().event)
        }
    }
}
