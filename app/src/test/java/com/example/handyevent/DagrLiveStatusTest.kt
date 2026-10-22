package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/** Uses a controlled clock and actual worker completion, not sleep-based expiry guesses. */
class DagrLiveStatusTest {
    private class Fixture : AutoCloseable {
        val clock = AtomicLong(1_000_000_000L)
        val allowed = AtomicBoolean(true)
        var events = EventSourceState(1, true, SensorGeometry(1280, 720))
        val rgb = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val batchesDone = LinkedBlockingQueue<String>()
        val processing = CountDownLatch(1)
        val release = CountDownLatch(1)
        private var imageTimestamp = 0L
        val session = DagrLiveSession({ object : DagrLiveInference {
            override fun process(work: DagrLiveWork): DagrLiveResult {
                processing.countDown()
                check(release.await(5, TimeUnit.SECONDS))
                return DagrLiveResult(RgbDetectionObservation(2, work.frame.timestampNs,
                    RgbTimestampSource.REALTIME, SensorGeometry(2, 2), emptyList(), 1),
                    AlgorithmFrame("status_test", work.window.generation, work.window.startUs,
                        work.window.endUs, SensorGeometry(1280, 720), emptyList(), 1), 1, 1, 1)
            }
            override fun close() {}
        } }, { events }, { rgb }, canProcess = allowed::get, nanoTime = clock::get,
            logger = batchesDone::add, statsLogIntervalNs = 0L)
        init { setRoi() }
        fun setRoi() = session.setRoi(DagrLiveRoi(CommonViewRoi(2, events.generation,
            SensorGeometry(2, 2), events.geometry!!, AlgorithmBox(0f, 0f, 2f, 2f),
            AlgorithmBox(0f, 0f, 1280f, 720f)), 0))
        fun image() = assertTrue(session.offerRgb(OwnedRgbFrame.takeOwnership(ByteArray(12),
            2, 2, 2, 2, 0, 0, 0, ++imageTimestamp, RgbTimestampSource.REALTIME, 2)))
        fun batch(t: IntArray) {
            assertTrue(session.offerEvents(IntArray(t.size) { 1 }, t, t.size, events))
            assertNotNull("input worker finished batch and status publication", batchesDone.poll(5, TimeUnit.SECONDS))
        }
        fun overflow() = batch(IntArray(150_002) { if (it == 150_001) 50_000 else 0 })
        fun awaitResult() {
            release.countDown()
            val deadline = System.nanoTime() + 5_000_000_000L
            while (session.inputStats().windowsProcessed == 0L && System.nanoTime() < deadline) Thread.sleep(2)
            assertTrue(session.inputStats().windowsProcessed > 0L)
        }
        fun message() = session.snapshot().message
        override fun close() {
            release.countDown(); session.close()
            assertTrue(session.awaitClosed(5, TimeUnit.SECONDS))
        }
    }

    @Test fun overflowIsRecentEvidenceAndSuccessfulZeroDetectionThenExpiryAreDistinct() {
        Fixture().use { f ->
            f.image(); f.overflow()
            assertTrue(f.message().contains("近期超量窗口已整窗拒绝"))
            assertEquals(1L, f.session.inputStats().builder.windowsRejected)
            assertEquals(AlgorithmPhase.LOADING, f.session.snapshot().phase)
            f.batch(intArrayOf(100_000))
            f.awaitResult()
            assertEquals(AlgorithmPhase.RUNNING, f.session.snapshot().phase)
            assertTrue(f.message().contains("本窗未检测到目标"))
            assertFalse(f.message().contains("整窗拒绝"))
            assertEquals("status_test", f.session.snapshot().event?.algorithmId)
            f.clock.addAndGet(1_000_000_001L)
            assertTrue(f.message().contains("上次结果已过期"))
            assertTrue(f.message().contains("等待新事件数据"))
            assertFalse(f.message().contains("近期超量"))
            assertNotEquals("expired detection must not be displayed", "status_test", f.session.snapshot().event?.algorithmId)
        }
    }

    @Test fun repeatedOverloadRefreshesReasonButOldCumulativeCountCannotKeepItAlive() {
        Fixture().use { f ->
            f.overflow()
            f.clock.addAndGet(900_000_000L)
            f.batch(IntArray(150_002) { if (it == 150_001) 100_000 else 50_000 })
            f.clock.addAndGet(900_000_000L)
            assertTrue(f.message().contains("近期超量窗口已整窗拒绝"))
            f.clock.addAndGet(100_000_001L)
            assertTrue(f.message().contains("等待新事件数据"))
            assertFalse(f.message().contains("近期超量"))
            assertEquals(2L, f.session.inputStats().builder.windowsRejected)
        }
    }

    @Test fun pauseAndSourceRevisionClearOldIssuesWhileKeepingCumulativeMetrics() {
        Fixture().use { f ->
            f.overflow()
            f.allowed.set(false)
            assertTrue(f.message().contains("暂停"))
            assertNull(f.session.snapshot().event)
            f.allowed.set(true)
            assertTrue(f.message().contains("等待新事件数据"))
            assertFalse(f.message().contains("近期超量"))
            f.overflow()
            f.events = f.events.copy(generation = 3)
            assertTrue(f.message().contains("未推理"))
            f.setRoi()
            assertTrue(f.message().contains("等待新事件数据"))
            assertFalse(f.message().contains("近期超量"))
            assertEquals(2L, f.session.inputStats().builder.windowsRejected)
        }
    }

    @Test fun missingRgbAndInferenceInFlightAreNotReportedAsModelZeroDetections() {
        Fixture().use { f ->
            f.batch(intArrayOf(0, 50_000))
            assertTrue(f.message().contains("缺少匹配的 RGB 帧"))
            assertEquals(1L, f.session.inputStats().windowsNoImage)
            assertFalse(f.message().contains("本窗未检测到目标"))
            f.clock.addAndGet(1_000_000_001L)
            f.image()
            f.batch(intArrayOf(100_000))
            assertTrue(f.processing.await(5, TimeUnit.SECONDS))
            assertTrue(f.message().contains("正在加载/推理"))
            assertEquals(AlgorithmPhase.LOADING, f.session.snapshot().phase)
            f.awaitResult()
            assertTrue(f.message().contains("本窗未检测到目标"))
        }
    }

    @Test fun malformedBatchAndBackwardTimestampExposeInputGapWithoutChangingCounters() {
        Fixture().use { f ->
            assertFalse(f.session.offerEvents(intArrayOf(1), intArrayOf(0), 0, f.events))
            assertTrue(f.message().contains("事件输入有缺口"))
            f.clock.addAndGet(1_000_000_001L)
            f.batch(intArrayOf(100, 99, 50_100))
            assertTrue(f.message().contains("事件输入有缺口"))
            assertEquals(1L, f.session.inputStats().batchesRejected)
            assertEquals(1L, f.session.inputStats().builder.invalidTimestamps)
            assertEquals(0L, f.session.inputStats().builder.windowsRejected)
            f.clock.addAndGet(1_000_000_001L)
            assertFalse(f.message().contains("事件输入有缺口"))
        }
    }
}
