package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.*
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/** Replays timer wakes at exact fake-clock times; no timing-threshold performance assertions. */
class DagrLiveCooldownTest {
    internal class Timer(private val clock: AtomicLong) : ScheduledThreadPoolExecutor(1) {
        class Wake(val due: Long, command: Runnable, private val clock: AtomicLong) :
            FutureTask<Unit>(command, Unit), ScheduledFuture<Unit> {
            override fun getDelay(unit: TimeUnit): Long = unit.convert(due - clock.get(), TimeUnit.NANOSECONDS)
            override fun compareTo(other: Delayed): Int = getDelay(TimeUnit.NANOSECONDS).compareTo(other.getDelay(TimeUnit.NANOSECONDS))
        }
        val wakes = LinkedBlockingQueue<Wake>()
        override fun schedule(command: Runnable, delay: Long, unit: TimeUnit): ScheduledFuture<*> =
            Wake(clock.get() + unit.toNanos(delay), command, clock).also { wakes.add(it) }
        // Close uses execute(), which must drain the real executor and close the event worker.
        override fun execute(command: Runnable) { super.schedule(command, 0, TimeUnit.NANOSECONDS) }
        fun next(): Wake = checkNotNull(wakes.poll(5, TimeUnit.SECONDS)) { "Missing RGB timer" }
        fun fire(wake: Wake = next()) { check(clock.get() >= wake.due); wake.run(); wake.get(5, TimeUnit.SECONDS) }
    }

    private class Fixture(backpressure: Boolean = false, rgbWorkNs: Long = 0, eventWorkNs: Long = 0) : AutoCloseable {
        val clock = AtomicLong(1_000_000_000L)
        val allowed = AtomicBoolean(true)
        val timer = Timer(clock)
        val events = EventSourceState(1, true, SensorGeometry(1280, 720))
        val images = RgbSourceState(2, true, RgbTimestampSource.REALTIME)
        val prepared = LinkedBlockingQueue<Long>()
        val processing = LinkedBlockingQueue<Long>()
        val batchDone = LinkedBlockingQueue<String>()
        val coolingWork = LinkedBlockingQueue<Long>()
        val releases = List(4) { CountDownLatch(1) }
        val session = DagrLiveSession({ object : DagrLiveStagedInference {
            override fun prepareRgb(work: DagrLiveWork): DagrLiveRgbStage {
                prepared.add(work.window.startUs)
                val begin = clock.get()
                val input = DagrImageInput(FloatArray(0), DagrImageTransform.fromFrame(work.frame,
                    DagrImageRoi(0, 0, 2, 2), 320, 215), work.frame.timestampNs, work.frame.timestampSource, 0)
                clock.addAndGet(rgbWorkNs)
                return DagrLiveRgbStage(work, input, DagrRgbResult(emptyList(), emptyList(), 0, 0, 0, 0),
                    begin, begin, clock.get())
            }
            override fun processEvents(stage: DagrLiveRgbStage): DagrLiveResult {
                val work = stage.work
                processing.add(work.window.startUs)
                check(releases[(work.window.startUs / 50_000).toInt()].await(5, TimeUnit.SECONDS))
                clock.addAndGet(eventWorkNs)
                return DagrLiveResult(RgbDetectionObservation(2, work.frame.timestampNs,
                    RgbTimestampSource.REALTIME, SensorGeometry(2, 2), emptyList(), 1),
                    AlgorithmFrame("cooldown_test", 1, work.window.startUs, work.window.endUs,
                        events.geometry!!, emptyList(), 1), 1, 1, 1)
            }
            override fun close() {}
        } }, { events }, { images }, canProcess = allowed::get, nanoTime = clock::get,
            cooldownNs = { coolingWork.add(it); 100_000_000L }, logger = batchDone::add, statsLogIntervalNs = 0,
            rgbWorker = timer, rgbBackpressure = backpressure)
        init {
            session.setRoi(DagrLiveRoi(CommonViewRoi(2, 1, SensorGeometry(2, 2), events.geometry!!,
                AlgorithmBox(0f, 0f, 2f, 2f), AlgorithmBox(0f, 0f, 1280f, 720f)), 0))
            image()
        }
        fun image() = assertTrue(session.offerRgb(OwnedRgbFrame.takeOwnership(ByteArray(12), 2, 2,
            2, 2, 0, 0, 0, clock.get(), RgbTimestampSource.REALTIME, 2)))
        fun batch(vararg timestamps: Int) {
            assertTrue(session.offerEvents(IntArray(timestamps.size) { 1 }, timestamps, timestamps.size, events))
            assertNotNull(batchDone.poll(5, TimeUnit.SECONDS))
        }
        fun completed(count: Long) {
            val end = System.nanoTime() + 5_000_000_000L
            while (session.inputStats().windowsProcessed < count && System.nanoTime() < end) Thread.sleep(2)
            assertEquals(count, session.inputStats().windowsProcessed)
        }
        fun overlapThenQueueThird(): Timer.Wake {
            batch(0, 50_000); timer.fire()
            assertEquals(0L, prepared.poll(5, TimeUnit.SECONDS))
            assertEquals(0L, processing.poll(5, TimeUnit.SECONDS))
            // The next RGB stage must still overlap the blocked event stage.
            batch(100_000); timer.fire()
            assertEquals(50_000L, prepared.poll(5, TimeUnit.SECONDS))
            releases[0].countDown(); completed(1)
            assertEquals(50_000L, processing.poll(5, TimeUnit.SECONDS))
            batch(150_000)
            return timer.next().also { assertEquals(1_100_000_000L, it.due) }
        }
        override fun close() {
            releases.forEach { it.countDown() }
            session.close(); assertTrue(session.awaitClosed(5, TimeUnit.SECONDS))
            timer.shutdownNow()
        }
    }

    @Test fun previouslyQueuedWakeRechecksExtendedDeadlineAndRetainsLatestWindow() {
        for (backpressure in listOf(false, true)) Fixture(backpressure).use { f ->
            val oldWake = f.overlapThenQueueThird()
            f.clock.set(1_050_000_000L)
            f.releases[1].countDown(); f.completed(2) // New deadline is 1.150 s, not 1.100 s.
            f.clock.set(oldWake.due); f.timer.fire(oldWake)
            assertTrue("old timer must not start RGB before the extended rest deadline", f.prepared.isEmpty())
            assertEquals(0L, f.session.inputStats().windowsStale)
            val postponed = f.timer.next()
            assertEquals(1_150_000_000L, postponed.due)
            // Replacement must remain possible throughout the extra rest period.
            f.batch(200_000)
            assertEquals(1L, f.session.inputStats().windowsReplaced)
            assertTrue("one wake owns the pending slot", f.timer.wakes.isEmpty())
            f.clock.set(postponed.due); f.timer.fire(postponed)
            assertEquals(150_000L, f.prepared.poll(5, TimeUnit.SECONDS))
            assertEquals(150_000L, f.processing.poll(5, TimeUnit.SECONDS))
            f.releases[3].countDown(); f.completed(3)
        }
    }

    @Test fun pauseBeforeDelayedWakeRejectsOldWorkAndFreshWindowCanResume() {
        for (backpressure in listOf(false, true)) Fixture(backpressure).use { f ->
            val wake = f.overlapThenQueueThird()
            f.allowed.set(false)
            assertTrue(f.session.snapshot().message.contains("暂停"))
            f.releases[1].countDown(); f.completed(2)
            f.clock.set(wake.due); f.timer.fire(wake)
            assertTrue(f.prepared.isEmpty()); assertTrue(f.timer.wakes.isEmpty())
            assertNull(f.session.snapshot().event)
            f.allowed.set(true); f.session.snapshot()
            f.image(); f.batch(150_000, 200_000); f.timer.fire()
            assertEquals(150_000L, f.prepared.poll(5, TimeUnit.SECONDS))
            assertEquals(150_000L, f.processing.poll(5, TimeUnit.SECONDS))
            f.releases[3].countDown(); f.completed(3)
        }
    }

    @Test fun cooldownIncludesFullEventCallTailInsteadOfOnlyReportedResultTiming() {
        for (backpressure in listOf(false, true))
            Fixture(backpressure, rgbWorkNs = 7_000_000L, eventWorkNs = 93_000_000L).use { f ->
                f.batch(0, 50_000); f.timer.fire()
                assertEquals(0L, f.processing.poll(5, TimeUnit.SECONDS))
                f.releases[0].countDown(); f.completed(1)
                // The fake result reports processingNs=1. The complete call, including work
                // after a processor's result timestamp (e.g. diagnostics), still costs 93 ms.
                assertEquals(100_000_000L, f.coolingWork.poll(5, TimeUnit.SECONDS))
                f.batch(100_000)
                val next = f.timer.next()
                assertEquals(1_200_000_000L, next.due)
                assertEquals(1_100_000_000L, f.clock.get())
            }
    }
}
