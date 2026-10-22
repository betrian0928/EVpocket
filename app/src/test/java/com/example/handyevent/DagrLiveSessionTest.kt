package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class DagrLiveSessionTest {
    private class Fixture : AutoCloseable {
        @Volatile var events = EventSourceState(1, true, SensorGeometry(1280, 720))
        @Volatile var images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        @Volatile var allowed = true
        val loads = AtomicInteger()
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        val closed = CountDownLatch(1)
        val session = DagrLiveSession({
            loads.incrementAndGet()
            object : DagrLiveInference {
                override fun process(work: DagrLiveWork): DagrLiveResult {
                    started.countDown(); check(release.await(5, TimeUnit.SECONDS))
                    return DagrLiveResult(RgbDetectionObservation(2, work.frame.timestampNs, images.timestampSource,
                        SensorGeometry(2, 2), emptyList(), 1), AlgorithmFrame("actual_fake_for_lifecycle", 1,
                        work.window.startUs, work.window.endUs, events.geometry!!, emptyList(), 1), 1, 1, 1)
                }
                override fun close() { closed.countDown() }
            }
        }, { events }, { images }, { allowed })
        fun frame(generation: Long = 2) = OwnedRgbFrame.takeOwnership(ByteArray(12), 2, 2, 2, 2, 0, 0,
            0, System.nanoTime(), RgbTimestampSource.REALTIME, generation)
        fun ready() {
            session.setRoi(DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(2, 2), events.geometry!!,
                AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0))
            assertTrue(session.offerRgb(frame()))
            assertTrue(session.offerEvents(intArrayOf(1, 1), intArrayOf(0, 50_000), 2, events))
            assertTrue(started.await(5, TimeUnit.SECONDS))
        }
        override fun close() { release.countDown(); session.close(); assertTrue(session.awaitClosed(5, TimeUnit.SECONDS)) }
    }
    @Test fun noRoiNeverLoadsEitherModelAndMetadataIsNotADetection() {
        Fixture().use { f ->
            assertTrue(f.session.offerRgb(f.frame()))
            assertFalse(f.session.offerEvents(intArrayOf(1), intArrayOf(1), 1, f.events))
            assertEquals(0, f.loads.get())
            assertEquals("dagr_waiting_for_roi", f.session.snapshot().event!!.algorithmId)
            assertTrue(f.session.snapshot().message.contains("未推理"))
        }
    }
    @Test fun disconnectDuringInferenceSuppressesResultAndClosesOnlyAfterInference() {
        Fixture().use { f ->
            f.ready(); f.events = f.events.copy(active = false)
            assertNull(f.session.snapshot().event)
            f.session.close()
            assertFalse(f.closed.await(50, TimeUnit.MILLISECONDS))
            f.release.countDown(); assertTrue(f.session.awaitClosed(5, TimeUnit.SECONDS))
            assertNull(f.session.snapshot().event)
            assertEquals(1, f.loads.get())
        }
    }
    @Test fun roiClearPauseAndWrongSourcesRejectWorkWithoutStalePublication() {
        Fixture().use { f ->
            assertFalse(f.session.offerRgb(f.frame(7)))
            f.ready(); f.session.setRoi(null)
            f.release.countDown()
            assertTrue(f.session.snapshot().message.contains("未推理"))
            f.allowed = false
            assertFalse(f.session.offerRgb(f.frame()))
            assertTrue(f.session.snapshot().message.contains("暂停"))
            f.allowed = true
            assertFalse(f.session.offerEvents(intArrayOf(1), intArrayOf(1), 1, f.events))
        }
    }
    @Test fun thermalPauseKeepsRoiButRejectsOldWorkAndResumesWithFreshWindow() {
        Fixture().use { f ->
            f.ready(); f.allowed=false
            assertTrue(f.session.snapshot().message.contains("暂停"))
            assertFalse(f.session.offerEvents(intArrayOf(1),intArrayOf(70_000),1,f.events))
            f.release.countDown()
            assertNull(f.session.snapshot().event)
            f.allowed=true
            assertTrue(f.session.offerRgb(f.frame()))
            assertTrue(f.session.offerEvents(intArrayOf(1,1),intArrayOf(100_000,150_000),2,f.events))
            val end=System.nanoTime()+5_000_000_000L
            while (f.session.snapshot().event?.algorithmId!="actual_fake_for_lifecycle" && System.nanoTime()<end) Thread.sleep(5)
            assertEquals(100_000L,f.session.snapshot().event!!.windowStartTimestampUs)
            assertEquals(1,f.loads.get())
        }
    }
    @Test fun inputStatsAttributeDropsReplacementsAndLogLines() {
        val logs = java.util.concurrent.CopyOnWriteArrayList<String>()
        val events = EventSourceState(1, true, SensorGeometry(1280, 720))
        val images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val started = CountDownLatch(1); val release = CountDownLatch(1)
        val session = DagrLiveSession({ object : DagrLiveInference {
            override fun process(work: DagrLiveWork): DagrLiveResult {
                started.countDown(); check(release.await(5, TimeUnit.SECONDS))
                return DagrLiveResult(RgbDetectionObservation(2, work.frame.timestampNs, images.timestampSource,
                    SensorGeometry(2, 2), emptyList(), 1), AlgorithmFrame("stats_test", 1, work.window.startUs,
                    work.window.endUs, events.geometry!!, emptyList(), 1), 1, 1, 1)
            }
            override fun close() {}
        } }, { events }, { images }, logger = logs::add, statsLogIntervalNs = 0L)
        try {
            session.setRoi(DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(2, 2), events.geometry!!,
                AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0))
            assertTrue(session.offerRgb(OwnedRgbFrame.takeOwnership(ByteArray(12), 2, 2, 2, 2, 0, 0, 0,
                System.nanoTime(), RgbTimestampSource.REALTIME, 2)))
            // Malformed batch, then a window that occupies the inference slot.
            assertFalse(session.offerEvents(IntArray(1), IntArray(1), 0, events))
            assertTrue(session.offerEvents(intArrayOf(1, 1), intArrayOf(0, 50_000), 2, events))
            assertTrue(started.await(5, TimeUnit.SECONDS))
            // Each further event closes one window while inference blocks: four more windows, of
            // which the first fills the empty pending slot and the other three replace it.
            assertTrue(session.offerEvents(intArrayOf(1, 1), intArrayOf(100_000, 150_000), 2, events))
            assertTrue(session.offerEvents(intArrayOf(1, 1), intArrayOf(200_000, 250_000), 2, events))
            val end = System.nanoTime() + 5_000_000_000L
            while (session.inputStats().windowsReplaced < 3 && System.nanoTime() < end) Thread.sleep(2)
            val stats = session.inputStats()
            assertEquals(4L, stats.batchesOffered); assertEquals(3L, stats.batchesAccepted); assertEquals(1L, stats.batchesRejected)
            assertEquals(0L, stats.batchesDroppedByCount + stats.batchesDroppedByEvents)
            assertEquals(2, stats.maxBatchEvents); assertTrue(stats.queuedBatchesHighWater >= 1)
            assertEquals(3L, stats.windowsReplaced); assertEquals(5L, stats.windowsCompleted)
            assertEquals(stats.windowsCompleted, stats.builder.windowsEmitted)
            assertTrue(stats.workerBusyNs > 0 && stats.offerNs > 0 && stats.queueLatencyMaxNs >= 0)
            assertTrue(logs.isNotEmpty() && logs.all { it.startsWith("DAGR_LIVE_INPUT_JSON {") && it.endsWith("}") })
            assertTrue(logs.last().contains("\"windowsReplaced\":3"))
            release.countDown()
            val done = System.nanoTime() + 5_000_000_000L
            while (session.inputStats().windowsProcessed < 1 && System.nanoTime() < done) Thread.sleep(2)
            assertTrue(session.inputStats().windowsProcessed >= 1)
        } finally { release.countDown(); session.close(); assertTrue(session.awaitClosed(5, TimeUnit.SECONDS)) }
    }
    @Test fun usbSizedBurstsAreQueuedNotDroppedWhileInferenceIsBusy() {
        Fixture().use { f ->
            f.ready()
            // 200 batches of 2,000 events arrive faster than the input worker drains them. The
            // former 64-batch limit discarded most of one 128 KiB USB transfer in this situation.
            var t = 100_000
            repeat(200) {
                assertTrue(f.session.offerEvents(IntArray(2000) { 1 }, IntArray(2000) { i -> t + i }, 2000, f.events))
                t += 2000
            }
            val end = System.nanoTime() + 10_000_000_000L
            while (f.session.inputStats().builder.eventsOffered < 400_002 && System.nanoTime() < end) Thread.sleep(2)
            val stats = f.session.inputStats()
            assertEquals(400_002L, stats.builder.eventsOffered)
            assertEquals(0L, stats.batchesDroppedByCount + stats.batchesDroppedByEvents + stats.eventsDropped)
            assertEquals(201L, stats.batchesAccepted)
            assertEquals(400_002L, stats.builder.eventsInRoi)
            // [0,50k) [50k,100k) then seven full 50k-node windows; [450k,500k) is still open.
            assertEquals(9L, stats.windowsCompleted); assertEquals(50_000, stats.builder.maxWindowNodes)
            assertTrue(stats.queuedEventsHighWater in 2000..400_000)
        }
    }
    @Test fun closeWhileABatchIsInFlightReleasesTheWorker() {
        Fixture().use { f ->
            f.ready()
            val big = IntArray(300_000) { 1 }
            assertTrue(f.session.offerEvents(big, IntArray(300_000) { 100_000 + it }, 300_000, f.events))
            assertTrue(f.session.offerEvents(big, IntArray(300_000) { 400_000 + it }, 300_000, f.events))
            f.session.close()
            f.release.countDown()
            assertTrue(f.session.awaitClosed(5, TimeUnit.SECONDS))
            assertNull(f.session.snapshot().event)
            assertTrue(f.session.inputStats().builder.eventsOffered <= 600_002)
        }
    }
    @Test fun rgbStageOfTheNextWindowOverlapsTheEventStageOfThePreviousOne() {
        val events = EventSourceState(1, true, SensorGeometry(1280, 720))
        val images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val rgbStarted = java.util.concurrent.LinkedBlockingQueue<Long>()
        val eventStarted = java.util.concurrent.LinkedBlockingQueue<Long>()
        val releaseEvents = CountDownLatch(1)
        val threads = java.util.concurrent.ConcurrentHashMap<String, String>()
        val session = DagrLiveSession({ object : DagrLiveStagedInference {
            override fun prepareRgb(work: DagrLiveWork): DagrLiveRgbStage {
                threads["rgb"] = Thread.currentThread().name; rgbStarted.put(work.window.startUs)
                val input = DagrImageInput(FloatArray(0), DagrImageTransform.fromFrame(work.frame, DagrImageRoi(0, 0, 2, 2), 320, 215),
                    work.frame.timestampNs, work.frame.timestampSource, 0L)
                return DagrLiveRgbStage(work, input, DagrRgbResult(emptyList(), emptyList(), 0, 0, 0, 0), 1, 2, 3)
            }
            override fun processEvents(stage: DagrLiveRgbStage): DagrLiveResult {
                threads["event"] = Thread.currentThread().name; eventStarted.put(stage.work.window.startUs)
                check(releaseEvents.await(5, TimeUnit.SECONDS))
                val w = stage.work
                return DagrLiveResult(RgbDetectionObservation(2, w.frame.timestampNs, images.timestampSource,
                    SensorGeometry(2, 2), emptyList(), 1), AlgorithmFrame("staged", 1, w.window.startUs, w.window.endUs,
                    events.geometry!!, emptyList(), 1), 1, 1, 1)
            }
            override fun close() {}
        } }, { events }, { images })
        try {
            session.setRoi(DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(2, 2), events.geometry!!,
                AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0))
            assertTrue(session.offerRgb(OwnedRgbFrame.takeOwnership(ByteArray(12), 2, 2, 2, 2, 0, 0, 0,
                System.nanoTime(), RgbTimestampSource.REALTIME, 2)))
            assertTrue(session.offerEvents(intArrayOf(1, 1), intArrayOf(0, 50_000), 2, events))
            assertEquals(0L, rgbStarted.poll(5, TimeUnit.SECONDS)); assertEquals(0L, eventStarted.poll(5, TimeUnit.SECONDS))
            // Window [50k,100k) closes while the event stage of window 0 is blocked: its RGB stage must run now.
            assertTrue(session.offerEvents(intArrayOf(1), intArrayOf(100_000), 1, events))
            assertEquals(50_000L, rgbStarted.poll(5, TimeUnit.SECONDS))
            assertTrue("event stage still blocked", eventStarted.isEmpty())
            assertNotEquals(threads["rgb"], threads["event"])
            releaseEvents.countDown()
            assertEquals(50_000L, eventStarted.poll(5, TimeUnit.SECONDS))
            val end = System.nanoTime() + 5_000_000_000L
            while (session.inputStats().windowsProcessed < 2 && System.nanoTime() < end) Thread.sleep(2)
            assertEquals(2L, session.inputStats().windowsProcessed)
            assertEquals(50_000L, session.snapshot().event!!.windowStartTimestampUs)
        } finally { releaseEvents.countDown(); session.close(); assertTrue(session.awaitClosed(5, TimeUnit.SECONDS)) }
    }
    @Test fun pairingSelectsCaptureTimeInsteadOfDelayedCallbackTime() {
        val clock=java.util.concurrent.atomic.AtomicLong(950_000_000L)
        val chosen=java.util.concurrent.atomic.AtomicLong(-1)
        val done=CountDownLatch(1)
        val events=EventSourceState(1,true,SensorGeometry(1280,720))
        val images=RgbSourceState(2,true,RgbTimestampSource.REALTIME)
        val session=DagrLiveSession({ object : DagrLiveInference {
            override fun process(work:DagrLiveWork):DagrLiveResult {
                chosen.set(work.frame.timestampNs); done.countDown()
                return DagrLiveResult(RgbDetectionObservation(2,work.frame.timestampNs,images.timestampSource,
                    SensorGeometry(2,2),emptyList(),1),AlgorithmFrame("clock_test",1,0,50_000,
                    events.geometry!!,emptyList(),1),1,1,1)
            }
            override fun close() {}
        } },{events},{images},nanoTime=clock::get,captureHostNs={frame,_->frame.timestampNs})
        try {
            session.setRoi(DagrLiveRoi(CommonViewRoi(2,1,SensorGeometry(2,2),events.geometry!!,
                AlgorithmBox(0f,0f,2f,2f),AlgorithmBox(0f,0f,1280f,720f)),0))
            fun frame(t:Long)=OwnedRgbFrame.takeOwnership(ByteArray(12),2,2,2,2,0,0,0,t,RgbTimestampSource.REALTIME,2)
            assertTrue(session.offerRgb(frame(750_000_000L)))
            clock.set(990_000_000L); assertTrue(session.offerRgb(frame(940_000_000L)))
            clock.set(1_000_000_000L)
            assertTrue(session.offerEvents(intArrayOf(1,1),intArrayOf(0,50_000),2,events))
            assertTrue(done.await(5,TimeUnit.SECONDS))
            assertEquals(940_000_000L,chosen.get())
        } finally { session.close(); assertTrue(session.awaitClosed(5,TimeUnit.SECONDS)) }
    }
}
