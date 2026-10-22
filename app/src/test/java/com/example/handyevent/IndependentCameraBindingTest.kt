package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

class IndependentCameraBindingTest {
    private class Fixture : AutoCloseable {
        var event = EventSourceState()
        var rgb = RgbSourceState()
        val now = AtomicLong(100)
        val factories = AtomicInteger()
        var allowed = true
        val session = IndependentCameraSession({
            factories.incrementAndGet()
            object : RgbObservationProcessor {
                override fun process(frame: OwnedRgbFrame) = RgbDetectionObservation(frame.streamGeneration,
                    frame.timestampNs, frame.timestampSource, SensorGeometry(1, 1), emptyList(), 1)
                override fun close() = Unit
            }
        }, { sink, _ ->
            factories.incrementAndGet()
            object : EventAlgorithmProcessor {
                override fun processEvents(xyp: IntArray, timestamps: IntArray, count: Int, streamGeneration: Long) {
                    sink(AlgorithmFrame("fake", streamGeneration, 10, 20, SensorGeometry(1280, 720), emptyList(), 1))
                }
                override fun reset() = Unit
                override fun metricsSnapshot() = AlgorithmEngineMetrics()
                override fun close() = Unit
            }
        }, nanoTime = now::get)
        val binding = IndependentCameraBinding(session, { event }, { rgb }, now::get, 1000, { allowed })
        fun ready() {
            event = EventSourceState(7, true, SensorGeometry(1280, 720))
            rgb = RgbSourceState(8, true, RgbTimestampSource.REALTIME)
            binding.snapshot()
            waitFor { session.state.value.rgbPhase == AlgorithmPhase.RUNNING && session.state.value.eventPhase == AlgorithmPhase.RUNNING }
        }
        fun frame(generation: Long = rgb.generation, source: RgbTimestampSource = rgb.timestampSource) =
            OwnedRgbFrame.takeOwnership(ByteArray(3), 1, 1, 1, 1, 0, 0, 0, 10, source, generation)
        fun produce() {
            assertTrue(binding.offerRgb(frame()))
            assertTrue(binding.offerEvents(intArrayOf(1), intArrayOf(10), 1, event))
            waitFor { binding.snapshot().rgb != null && binding.snapshot().event != null }
        }
        override fun close() {
            binding.close()
            assertTrue(session.awaitClosed(5, TimeUnit.SECONDS))
        }
    }

    @Test fun missingSourceDoesNotConstructModelsOrInventAnEventGeneration() {
        Fixture().use { f ->
            assertEquals(AlgorithmPhase.LOADING, f.binding.snapshot().phase)
            f.rgb = RgbSourceState(8, true, RgbTimestampSource.REALTIME)
            assertEquals("等待事件相机", f.binding.snapshot().message)
            assertFalse(f.binding.offerRgb(f.frame()))
            assertEquals(0, f.factories.get())
            assertEquals(0L, f.session.state.value.eventGeneration)
        }
    }

    @Test fun wrongSourceIdentityClockDomainOrGeometryCannotEnterModels() {
        Fixture().use { f ->
            f.ready()
            assertFalse(f.binding.offerRgb(f.frame(generation = 9)))
            assertFalse(f.binding.offerRgb(f.frame(source = RgbTimestampSource.UNKNOWN)))
            assertFalse(f.binding.offerEvents(intArrayOf(1), intArrayOf(1), 1, f.event.copy(generation = 9)))
            f.event = f.event.copy(generation = 9, geometry = SensorGeometry(640, 480))
            assertEquals(AlgorithmPhase.ERROR, f.binding.snapshot().phase)
            assertEquals(AlgorithmPhase.OFF, f.session.state.value.eventPhase)
            assertFalse(f.binding.offerEvents(intArrayOf(1), intArrayOf(1), 1, f.event))
        }
    }

    @Test fun sourceLossClearsResultsEvenWithoutAnotherInputCallbackAndRebindResetsBoth() {
        Fixture().use { f ->
            f.ready()
            f.produce()
            val old = f.event
            f.event = f.event.copy(active = false)
            assertNull(f.binding.snapshot().event)
            assertNull(f.binding.snapshot().rgb)
            assertEquals(AlgorithmPhase.OFF, f.session.state.value.rgbPhase)
            f.event = old.copy(generation = 9)
            f.binding.snapshot()
            waitFor { f.session.state.value.eventPhase == AlgorithmPhase.RUNNING && f.session.state.value.rgbPhase == AlgorithmPhase.RUNNING }
            assertFalse(f.binding.offerEvents(intArrayOf(1), intArrayOf(1), 1, old))
            f.produce()
            assertEquals(9L, f.binding.snapshot().event!!.streamGeneration)
            assertEquals(2, f.factories.get()) // rebind reuses the processors after reset
        }
    }

    @Test fun displayExpiryUsesCompletionAgeWithoutChangingSensorTimestamps() {
        Fixture().use { f ->
            f.ready()
            f.produce()
            assertEquals(10L, f.binding.snapshot().rgb!!.timestampNs)
            assertEquals(20L, f.binding.snapshot().event!!.windowEndTimestampUs)
            f.now.set(1100)
            assertNotNull(f.binding.snapshot().event)
            f.now.set(1101)
            assertNull(f.binding.snapshot().event)
            assertNull(f.binding.snapshot().rgb)
            assertNotNull(f.session.state.value.event) // display filter, not fabricated sensor data
        }
    }

    @Test fun closedBindingNeverRestartsFromLaterSourceCallbacks() {
        Fixture().use { f ->
            f.ready()
            f.binding.close()
            f.event = f.event.copy(generation = 9)
            assertEquals(AlgorithmPhase.OFF, f.binding.snapshot().phase)
            assertFalse(f.binding.offerRgb(f.frame()))
            assertFalse(f.binding.offerEvents(intArrayOf(1), intArrayOf(1), 1, f.event))
        }
    }

    @Test fun consumerSuspensionClearsBothResultsAndResumesThroughReset() {
        Fixture().use { f ->
            f.ready()
            f.produce()
            val before = f.session.state.value.revision
            f.allowed = false
            assertEquals("检测已暂停", f.binding.snapshot().message)
            assertNull(f.binding.snapshot().event)
            assertNull(f.binding.snapshot().rgb)
            assertFalse(f.binding.offerRgb(f.frame()))
            f.allowed = true
            f.binding.snapshot()
            waitFor { f.session.state.value.rgbPhase == AlgorithmPhase.RUNNING && f.session.state.value.eventPhase == AlgorithmPhase.RUNNING }
            assertTrue(f.session.state.value.revision > before)
            f.produce()
        }
    }

    companion object {
        private fun waitFor(condition: () -> Boolean) {
            val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
            while (!condition()) {
                if (System.nanoTime() > deadline) fail("Timed out waiting for inference")
                Thread.sleep(5)
            }
        }
    }
}
