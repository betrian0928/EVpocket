package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class IndependentCameraSessionTest {
    private fun frame(timestamp: Long, generation: Long = 1, width: Int = 1) =
        OwnedRgbFrame.takeOwnership(ByteArray(width * 3), width, 1, width, 1, 0, 0, 0,
            timestamp, RgbTimestampSource.UNKNOWN, generation)

    private fun observation(frame: OwnedRgbFrame) = RgbDetectionObservation(frame.streamGeneration,
        frame.timestampNs, frame.timestampSource, SensorGeometry(frame.sourceWidth, frame.sourceHeight),
        emptyList(), 1)

    private fun eventFrame(revision: Long) = AlgorithmFrame("fake", revision, 10, 20,
        SensorGeometry(1280, 720), emptyList(), 1)

    private class FakeEvent(
        private val consume: (IntArray, IntArray, Int, Long) -> Unit = { _, _, _, _ -> },
    ) : EventAlgorithmProcessor {
        override fun processEvents(xyp: IntArray, timestamps: IntArray, count: Int, streamGeneration: Long) =
            consume(xyp, timestamps, count, streamGeneration)
        override fun reset() = Unit
        override fun metricsSnapshot() = AlgorithmEngineMetrics()
        override fun close() = Unit
    }

    private fun rgb(action: (OwnedRgbFrame) -> RgbDetectionObservation = ::observation) =
        object : RgbObservationProcessor {
            override fun process(frame: OwnedRgbFrame) = action(frame)
            override fun close() = Unit
        }

    private fun awaitCondition(condition: () -> Boolean) {
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        while (!condition()) {
            if (System.nanoTime() >= deadline) fail("Timed out waiting for worker state")
            Thread.sleep(5)
        }
    }

    private fun running(session: IndependentCameraSession) = awaitCondition {
        session.state.value.rgbPhase == AlgorithmPhase.RUNNING &&
            session.state.value.eventPhase == AlgorithmPhase.RUNNING
    }

    private fun shutdown(session: IndependentCameraSession) {
        session.close()
        assertTrue("Owned workers did not close", session.awaitClosed(5, TimeUnit.SECONDS))
    }

    @Test fun rgbRejectsOlderInFlightInputAndKeepsOnlyNewestPendingFrame() {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val processed = Collections.synchronizedList(mutableListOf<Long>())
        val session = IndependentCameraSession({ rgb {
            processed.add(it.timestampNs)
            if (it.timestampNs == 100L) { entered.countDown(); check(release.await(5, TimeUnit.SECONDS)) }
            observation(it)
        } }, { _, _ -> FakeEvent() }, maxRgbBytes = 3)
        try {
            session.resetStreams(7, 1)
            running(session)
            assertTrue(session.offerRgb(frame(100)))
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            assertFalse(session.offerRgb(frame(99)))
            assertFalse(session.offerRgb(frame(100)))
            assertFalse(session.offerRgb(frame(200, generation = 2)))
            assertFalse(session.offerRgb(frame(200, width = 2)))
            assertTrue(session.offerRgb(frame(200)))
            assertTrue(session.offerRgb(frame(300)))
            assertEquals(1L, session.state.value.rgbReplaced)
            release.countDown()
            awaitCondition { session.state.value.rgb?.timestampNs == 300L }
            assertEquals(listOf(100L, 300L), processed.toList())
        } finally { release.countDown(); shutdown(session) }
    }

    @Test fun eventMailboxCopiesBorrowedArraysAndDoesNotOverwriteProcessingSlot() {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val processed = Collections.synchronizedList(mutableListOf<Pair<Int, Int>>())
        val session = IndependentCameraSession({ rgb() }, { _, _ -> FakeEvent { xyp, ts, _, _ ->
            if (processed.isEmpty()) { entered.countDown(); check(release.await(5, TimeUnit.SECONDS)) }
            processed.add(xyp[0] to ts[0])
        } }, eventCapacity = 2)
        try {
            session.resetStreams(7, 1)
            running(session)
            val borrowedX = intArrayOf(7)
            val borrowedT = intArrayOf(70)
            assertTrue(session.offerEvents(borrowedX, borrowedT, 1, 7))
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            borrowedX[0] = 999
            borrowedT[0] = 999
            assertTrue(session.offerEvents(intArrayOf(20), intArrayOf(200), 1, 7))
            assertTrue(session.offerEvents(intArrayOf(30), intArrayOf(300), 1, 7))
            assertFalse(session.offerEvents(intArrayOf(1), intArrayOf(1), 2, 7))
            assertFalse(session.offerEvents(IntArray(3), IntArray(3), 3, 7))
            assertFalse(session.offerEvents(intArrayOf(1), intArrayOf(1), 1, 6))
            assertEquals(1L, session.state.value.eventReplaced)
            release.countDown()
            awaitCondition { session.state.value.eventBatchesProcessed == 2L }
            assertEquals(listOf(7 to 70, 30 to 300), processed.toList())
        } finally { release.countDown(); shutdown(session) }
    }

    @Test fun resetDuringInferenceDiscardsOldResultsAndAcceptsNewClockEpoch() {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val sink = AtomicReference<(AlgorithmFrame) -> Unit>()
        val failureSink = AtomicReference<(Long, Throwable) -> Unit>()
        val session = IndependentCameraSession({ rgb {
            if (it.streamGeneration == 1L) { entered.countDown(); check(release.await(5, TimeUnit.SECONDS)) }
            observation(it)
        } }, { result, failure -> sink.set(result); failureSink.set(failure); FakeEvent() })
        try {
            session.resetStreams(7, 1)
            running(session)
            val previousRevision = session.state.value.revision
            sink.get()(eventFrame(previousRevision))
            assertEquals(7L, session.state.value.event!!.streamGeneration)
            assertTrue(session.offerRgb(frame(100)))
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            session.resetStreams(8, 2)
            assertNull(session.state.value.event)
            assertNull(session.state.value.rgb)
            sink.get()(eventFrame(previousRevision))
            failureSink.get()(previousRevision, IllegalStateException("old failure"))
            assertNull(session.state.value.event)
            assertNull(session.state.value.eventError)
            assertFalse(session.offerRgb(frame(200)))
            assertTrue(session.offerRgb(frame(1, 2)))
            release.countDown()
            running(session)
            awaitCondition { session.state.value.rgb?.streamGeneration == 2L }
            assertEquals(1L, session.state.value.rgb!!.timestampNs)
            sink.get()(eventFrame(session.state.value.revision))
            assertEquals(8L, session.state.value.event!!.streamGeneration)
        } finally { release.countDown(); shutdown(session) }
    }

    @Test fun resetDuringModelLoadInitializesOnlyCurrentStreamBeforeProcessing() {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val factoryCalls = AtomicInteger()
        val session = IndependentCameraSession({
            factoryCalls.incrementAndGet()
            entered.countDown()
            check(release.await(5, TimeUnit.SECONDS))
            rgb()
        }, { _, _ -> FakeEvent() })
        try {
            session.resetStreams(7, 1)
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            assertTrue(session.offerRgb(frame(100)))
            session.resetStreams(8, 2)
            assertTrue(session.offerRgb(frame(1, 2)))
            release.countDown()
            running(session)
            awaitCondition { session.state.value.rgb != null }
            assertEquals(2L, session.state.value.rgb!!.streamGeneration)
            assertEquals(1, factoryCalls.get())
        } finally { release.countDown(); shutdown(session) }
    }

    @Test fun branchFailureClearsOnlyItsOwnOutputAndStopsAdmission() {
        val sink = AtomicReference<(AlgorithmFrame) -> Unit>()
        val session = IndependentCameraSession({ rgb { error("inference failed") } },
            { result, _ -> sink.set(result); FakeEvent() })
        try {
            session.resetStreams(7, 1)
            running(session)
            sink.get()(eventFrame(session.state.value.revision))
            assertTrue(session.offerRgb(frame(1)))
            awaitCondition { session.state.value.rgbPhase == AlgorithmPhase.ERROR }
            assertNull(session.state.value.rgb)
            assertTrue(session.state.value.rgbError!!.contains("inference failed"))
            assertEquals(AlgorithmPhase.RUNNING, session.state.value.eventPhase)
            assertNotNull(session.state.value.event)
            assertFalse(session.offerRgb(frame(2)))
        } finally { shutdown(session) }
    }

    @Test fun closeWaitsForInFlightInferenceBeforeReleasingItsProcessor() {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val closeCount = AtomicInteger()
        val session = IndependentCameraSession({ object : RgbObservationProcessor {
            override fun process(frame: OwnedRgbFrame): RgbDetectionObservation {
                entered.countDown()
                check(release.await(5, TimeUnit.SECONDS))
                assertEquals(0, closeCount.get())
                return observation(frame)
            }
            override fun close() { closeCount.incrementAndGet() }
        } }, { _, _ -> FakeEvent() })
        try {
            session.resetStreams(7, 1)
            running(session)
            assertTrue(session.offerRgb(frame(1)))
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            session.close()
            session.close()
            assertEquals(AlgorithmPhase.OFF, session.state.value.rgbPhase)
            assertFalse(session.offerRgb(frame(2)))
            assertFalse(session.awaitClosed(20, TimeUnit.MILLISECONDS))
            assertEquals(0, closeCount.get())
            release.countDown()
            assertTrue(session.awaitClosed(5, TimeUnit.SECONDS))
            assertNull(session.state.value.rgb)
            assertEquals(1, closeCount.get())
        } finally { release.countDown(); shutdown(session) }
    }
}
