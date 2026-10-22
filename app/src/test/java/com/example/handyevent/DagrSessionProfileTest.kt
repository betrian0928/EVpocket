package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class DagrSessionProfileTest {
    private fun run(profile: Boolean, cpu: () -> Long): List<String> {
        val events = EventSourceState(1, true, SensorGeometry(1280, 720))
        val images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val logs = CopyOnWriteArrayList<String>()
        val published = CountDownLatch(1)
        val processed = CountDownLatch(1)
        val session = DagrLiveSession({ object : DagrLiveStagedInference {
            override fun prepareRgb(work: DagrLiveWork): DagrLiveRgbStage {
                val begin = System.nanoTime()
                val input = DagrImageInput(FloatArray(0),
                    DagrImageTransform.fromFrame(work.frame, DagrImageRoi(0, 0, 2, 2), 320, 215),
                    work.frame.timestampNs, work.frame.timestampSource, 0L)
                return DagrLiveRgbStage(work, input, DagrRgbResult(emptyList(), emptyList(), 0, 0, 0, 0),
                    begin, System.nanoTime(), System.nanoTime())
            }
            override fun processEvents(stage: DagrLiveRgbStage): DagrLiveResult {
                val work = stage.work
                processed.countDown()
                return DagrLiveResult(RgbDetectionObservation(2, work.frame.timestampNs,
                    images.timestampSource, SensorGeometry(2, 2), emptyList(), 1),
                    AlgorithmFrame("profile_test", 1, work.window.startUs, work.window.endUs,
                        events.geometry!!, emptyList(), 1), 1, 1, work.window.polarity.size)
            }
            override fun close() {}
        } }, { events }, { images }, logger = {
            logs.add(it)
            if (it.startsWith("DAGR_SESSION_PROFILE_JSON") && it.contains("\"phase\":\"result_publish\""))
                published.countDown()
        }, statsLogIntervalNs = 0L, detailedProfiling = profile, profileCpuTimeNs = cpu)
        try {
            session.setRoi(DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(2, 2), events.geometry!!,
                AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0))
            assertTrue(session.offerRgb(OwnedRgbFrame.takeOwnership(ByteArray(12), 2, 2, 2, 2,
                0, 0, 0, System.nanoTime(), RgbTimestampSource.REALTIME, 2)))
            assertTrue(session.offerEvents(intArrayOf(1, 1), intArrayOf(0, 50_000), 2, events))
            assertTrue(processed.await(5, TimeUnit.SECONDS))
            if (profile) assertTrue(published.await(5, TimeUnit.SECONDS))
            val deadline = System.nanoTime() + 5_000_000_000L
            while (session.inputStats().windowsProcessed < 1 && System.nanoTime() < deadline) Thread.sleep(1)
            assertEquals(1L, session.inputStats().windowsProcessed)
            assertEquals("profile_test", session.snapshot().event?.algorithmId)
            assertEquals(0L, session.snapshot().event?.windowStartTimestampUs)
        } finally { session.close(); assertTrue(session.awaitClosed(5, TimeUnit.SECONDS)) }
        return logs.filter { it.startsWith("DAGR_SESSION_PROFILE_JSON ") }
    }

    private fun number(row: String, field: String): Long =
        Regex("\"$field\":(-?\\d+)").find(row)?.groupValues?.get(1)?.toLong()
            ?: error("Missing numeric $field in $row")

    @Test fun profilingOffDoesNotReadCpuClockOrEmitDiagnostics() {
        assertTrue(run(false) { error("disabled profiler must never call CPU clock") }.isEmpty())
    }

    @Test fun stagedCallsAndNestedCallbackCpuHaveSeparateNonNegativeIntervals() {
        val clock = ThreadLocal.withInitial { 0L }
        val rows = run(true) { clock.get().also { clock.set(it + 1000) } }
        for (phase in listOf("rgb_call", "event_call", "result_publish")) {
            val row = rows.single { it.contains("\"phase\":\"$phase\"") }
            assertEquals(0L, number(row, "windowStartUs"))
            assertTrue(number(row, "wallNs") >= 0)
            assertTrue(number(row, "threadCpuNs") >= 0)
            assertTrue(number(row, "hostEndNs") >= number(row, "hostStartNs"))
            assertTrue(row.contains("\"profileLogSelfExcluded\":true"))
        }
        val input = rows.last { it.contains("\"phase\":\"input_cumulative\"") }
        assertEquals(1L, number(input, "dequeuedBatches"))
        assertEquals(1L, number(input, "builderCalls"))
        assertEquals(1L, number(input, "emitCallbacks"))
        assertTrue(number(input, "queueAgeSumNs") >= 0)
        assertTrue(number(input, "builderCallWallNs") >= number(input, "emitCallbackWallNs"))
        assertEquals(number(input, "builderCallCpuNs") - number(input, "emitCallbackCpuNs"),
            number(input, "builderExclusiveCpuNs"))
        assertEquals(1L, number(input, "builderExclusiveCpuSamples"))
    }

    @Test fun unavailableCpuIsNullForCallsAndExcludedFromCumulativeSampleCounts() {
        val rows = run(true) { -1L }
        rows.filterNot { it.contains("\"phase\":\"input_cumulative\"") }.forEach {
            assertTrue(it.contains("\"threadCpuNs\":null"))
            assertTrue(number(it, "wallNs") >= 0)
        }
        val input = rows.last { it.contains("\"phase\":\"input_cumulative\"") }
        assertEquals(0L, number(input, "builderCallCpuSamples"))
        assertEquals(0L, number(input, "emitCallbackCpuSamples"))
        assertEquals(0L, number(input, "builderExclusiveCpuSamples"))
    }
}
