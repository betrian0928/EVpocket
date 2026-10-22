package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/** Fault injection at the input worker's existing metrics callback. No hardware involved. */
class DagrLiveInputFailureTest {
    private class Fixture(private val transition: String?) : AutoCloseable {
        var events = EventSourceState(1, true, SensorGeometry(1280, 720))
        private val images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        private val allowed = AtomicBoolean(true)
        private val failOnce = AtomicBoolean(true)
        lateinit var session: DagrLiveSession
            private set
        private fun roi() = DagrLiveRoi(CommonViewRoi(2, events.generation, SensorGeometry(2, 2), events.geometry!!,
            AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0)
        init {
            session = DagrLiveSession({ object : DagrLiveInference {
                override fun process(work: DagrLiveWork): DagrLiveResult = DagrLiveResult(
                    RgbDetectionObservation(2, work.frame.timestampNs, images.timestampSource,
                        SensorGeometry(2, 2), emptyList(), 1),
                    AlgorithmFrame("input_failure_recovered", work.window.generation, work.window.startUs,
                        work.window.endUs, events.geometry!!, emptyList(), 1), 1, 1, 1)
                override fun close() {}
            } }, { events }, { images }, canProcess = allowed::get, nanoTime = { 1_000_000_000L },
                statsLogIntervalNs = 0, logger = {
                    if (failOnce.getAndSet(false)) {
                        // A reentrant callback makes the ordering deterministic: old batch
                        // finishes, lifecycle changes, then its callback throws on return.
                        when (transition) {
                            "roi" -> session.setRoi(null)
                            "pause" -> {
                                allowed.set(false); session.snapshot()
                                allowed.set(true); session.snapshot()
                            }
                            "source" -> {
                                events = events.copy(generation = 3)
                                session.snapshot()
                            }
                        }
                        if (transition != null) {
                            session.setRoi(roi())
                            assertTrue(session.offerRgb(OwnedRgbFrame.takeOwnership(ByteArray(12), 2, 2,
                                2, 2, 0, 0, 0, 1_000_000_000L, images.timestampSource, 2)))
                            offer(100_000, 150_000)
                        }
                        throw IllegalStateException("synthetic old input callback failure")
                    }
                })
            session.setRoi(roi())
        }
        fun offer(vararg times: Int) {
            assertTrue(session.offerEvents(IntArray(times.size) { 1 }, times, times.size, events))
        }
        fun awaitView(predicate: (IndependentCameraView) -> Boolean): IndependentCameraView {
            val deadline = System.nanoTime() + 5_000_000_000L
            var view = session.snapshot()
            while (!predicate(view) && System.nanoTime() < deadline) {
                Thread.sleep(2); view = session.snapshot()
            }
            assertTrue(view.message, predicate(view))
            return view
        }
        override fun close() {
            session.close(); assertTrue(session.awaitClosed(5, TimeUnit.SECONDS))
        }
    }

    @Test fun oldInputFailureCannotPoisonFreshRoiPauseOrSourceRevision() {
        for (transition in listOf("roi", "pause", "source")) Fixture(transition).use { f ->
            // No old RGB frame: the first batch cannot launch unrelated model work.
            f.offer(0, 50_000)
            val view = f.awaitView { it.phase == AlgorithmPhase.RUNNING }
            assertEquals(100_000L, view.event!!.windowStartTimestampUs)
            assertEquals(if (transition == "source") 3L else 1L, view.event.streamGeneration)
            assertFalse(view.message.contains("synthetic"))
            assertEquals(1L, f.session.inputStats().windowsProcessed)
        }
    }

    @Test fun currentRevisionInputFailureStillBecomesVisibleError() {
        Fixture(null).use { f ->
            f.offer(0, 50_000)
            val view = f.awaitView { it.phase == AlgorithmPhase.ERROR }
            assertTrue(view.message.contains("synthetic old input callback failure"))
            assertEquals(0L, f.session.inputStats().windowsProcessed)
        }
    }
}
