package com.example.handyevent

import android.os.Bundle
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs
import kotlin.math.max

/** Explicitly enabled, headless tests for the S24 SSLA-lite feasibility kernel. */
@RunWith(AndroidJUnit4::class)
class SslaLiteDeviceBenchmarkTest {
    @Test
    fun uniformTimestampSequenceMatchesExactFormula() {
        val rates = longArrayOf(225_000L, 270_000L, 500_000L, 1_000_000L, 2_000_000L)
        val firstEvents = longArrayOf(0L, 1L, 224_999L, 2_000_007L, 123_456_789L)
        val actual = IntArray(257)
        for (rate in rates) {
            for (firstEvent in firstEvents) {
                fillUniformTimestampsUs(actual, actual.size, firstEvent, rate)
                for (index in actual.indices) {
                    val ordinal = firstEvent + index
                    val expected = Math.toIntExact(ordinal * MICROS_PER_SECOND / rate)
                    assertEquals(
                        "timestamp mismatch for rate=$rate ordinal=$ordinal",
                        expected,
                        actual[index]
                    )
                }
            }
        }
    }

    @Test
    fun sustainedBenchmark() {
        assumeTrue(
            "Pass -e runSslaBenchmark true to run the long device benchmark",
            booleanArgument("runSslaBenchmark")
        )

        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val config = SslaLiteBenchmarkConfig.fromInstrumentationArgs()
        // Schema v4 decouples the dispatch deadline from the micro-batch period so a slow
        // period can still be held to a tight deadline; config.schedulerConfig carries that
        // and the geometry, and is the same instance the harness gives the scheduler.
        val backend = SslaLiteVulkanBackend(
            context = context,
            config = config.schedulerConfig,
            stateChannels = config.stateChannels,
            layerCount = config.layerCount
        )
        backend.setStrictValidation(config.strictValidation)
        backend.setSpinWaitBudgetNs(config.spinWaitBudgetNs)
        val harness = SslaLiteBenchmarkHarness(context, config, backend)
        val result = try {
            harness.run()
        } finally {
            // A lingering worker may still be inside native Vulkan code. In that failure mode
            // the harness deliberately leaks the backend until the host runner force-stops the
            // process, avoiding concurrent dispatch/destruction.
            if (harness.canCloseBackend) backend.close()
        }

        instrumentation.sendStatus(
            0,
            Bundle().apply {
                putString("sslaBenchmarkOutput", result.outputFile.absolutePath)
            }
        )
        assertTrue("Benchmark JSONL was not written", result.outputFile.isFile)
        assertTrue("Benchmark JSONL is empty", result.outputFile.length() > 0L)
        assertNull(result.failure ?: "benchmark worker failed", result.failure)
        assertNull(
            result.protocolViolation ?: "benchmark reported a v4 protocol violation",
            result.protocolViolation
        )
        assertTrue(
            "backend close was unsafe because a worker remained live",
            result.backendCloseSafe
        )

        // Named invariants are asserted before the gate booleans on purpose: a bare gate
        // failure is not diagnosable from a device log, these name the exact broken rule.
        assertEquals(
            "producer did not generate exactly rate*duration events",
            result.expectedInputEvents,
            result.inputEvents
        )
        assertEquals(
            "producer did not generate exactly one packet per configured interval",
            result.expectedBatches,
            result.scheduledBatches
        )
        assertEquals("arrival queue overflowed", 0L, result.overflowBatches)
        assertEquals("arrival events were rejected", 0L, result.overflowEvents)
        assertEquals(
            "some generated events were not accepted",
            result.inputEvents,
            result.acceptedEvents
        )
        assertEquals(
            "some accepted events never reached the scheduler",
            result.inputEvents,
            result.processedEvents
        )
        assertEquals("Vulkan dispatch failed", 0L, result.schedulerMetrics.failedDispatches)
        assertEquals(
            "explicit backlog drain did not finish",
            0L,
            result.schedulerMetrics.pendingEvents
        )
        assertEquals(
            "scheduler silently dropped events",
            0L,
            result.schedulerMetrics.droppedEvents
        )
        assertEquals(
            "scheduler silently dropped batches",
            0L,
            result.schedulerMetrics.droppedBatches
        )

        val beforeDrain = requireNotNull(result.preDrainMetrics) {
            "benchmark ended before the normal arrival phase completed"
        }
        assertTrue(
            "scheduler debt exceeded its four-cycle bound before drain: " +
                "age=${beforeDrain.maxBacklogAgeUs}/${result.backlogAgeBoundUs}us, " +
                "pending=${beforeDrain.pendingEvents}/${result.pendingEventsBound}, " +
                "cycle=${result.backlogCycleUs}us",
            result.backlogWithinBound
        )

        // Event conservation is the v4 integrity core: committed + pending must equal what the
        // scheduler accepted, and a failed dispatch must never advance the committed count.
        assertTrue(
            "integrity gate failed: ${result.gates.integrity}",
            result.gates.integrity.passed
        )

        val requiredGate = result.gates.requestedGate
        if (requiredGate != SslaLiteRequiredGate.STREAM_START) {
            // A steady-state number measured on top of leftover settling backlog is not a
            // steady-state number. Refuse it rather than reporting a contaminated percentile.
            val boundary = result.steadyBoundary
            assertTrue("steady-state boundary was never captured: $boundary", boundary.captured)
            assertTrue(
                "steady-state measurement began with settling backlog still pending: $boundary",
                boundary.clean
            )
            assertTrue(
                phaseFailure("steady-state", result.steadyState, result.gates.steadyState, result),
                result.gates.steadyState.passed
            )
        }
        if (requiredGate != SslaLiteRequiredGate.STEADY_STATE) {
            assertTrue(
                phaseFailure("stream-start", result.streamStart, result.gates.streamStart, result),
                result.gates.streamStart.passed
            )
        }
        assertTrue(
            "requested gate '${requiredGate.wireName}' failed: ${result.gates}",
            result.gates.requestedGatePassed
        )
    }

    private fun phaseFailure(
        label: String,
        snapshot: SslaLitePhaseSnapshot,
        gate: SslaLitePhaseGate,
        result: SslaLiteBenchmarkResult
    ): String = "$label gate failed: $gate; " +
        "hostP95=${millis(snapshot.hostLatency.p95Nanos)}ms, " +
        "localHeadP95=${millis(snapshot.eventToLocalHeadLatency.p95Nanos)}ms, " +
        "dispatches=${snapshot.dispatches}, deadlineMisses=${snapshot.deadlineMisses}, " +
        "maxQueueDepthPackets=${snapshot.maxArrivalQueueDepthPackets}, " +
        "schedulerBacklogTrend=${result.schedulerBacklogTrend}, " +
        "arrivalQueueTrend=${result.arrivalQueueTrend}"

    private fun millis(nanos: Long): Double = nanos / NANOS_PER_MILLISECOND.toDouble()

    @Test
    fun vulkanSmoke() {
        assumeTrue(
            "Pass -e runSslaVulkanSmoke true to run the device Vulkan smoke test",
            booleanArgument("runSslaVulkanSmoke")
        )

        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val microBatchUs = argument("microBatchUs", "1000").toLong()
        val topK = argument("topK", "8").toInt()
        // The smoke test is the only numerical check on the kernel, so it has to be able to
        // reach the shapes the benchmark uses. Above 32 channels the shader strides channels
        // per lane instead of mapping one lane to one channel; that branch is unverified
        // unless this test can be pointed at it.
        val stateChannels = argument("stateChannels", "32").toInt()
        val layerCount = argument("layerCount", "3").toInt()
        val schedulerConfig = SslaLiteConfig(
            sensorWidth = argument("sensorWidth", "1280").toInt(),
            sensorHeight = argument("sensorHeight", "720").toInt(),
            tileSize = argument("tileSize", "16").toInt(),
            microBatchUs = microBatchUs,
            deadlineUs = microBatchUs,
            topK = topK
        )
        val backend = SslaLiteVulkanBackend(
            context, schedulerConfig, stateChannels = stateChannels, layerCount = layerCount
        )
        // Relaxing the contract checks must not move a single output value: they only
        // re-prove invariants, they never feed the shader. Running the parity smoke with
        // -e strictValidation false is what keeps that claim honest.
        if (argument("strictValidation", "true").equals("false", ignoreCase = true)) {
            backend.setStrictValidation(false)
        }
        val reference = SslaLiteCpuReferenceBackend(
            schedulerConfig, stateChannels = stateChannels, layerCount = layerCount
        )
        if (booleanArgument("loadUploadedWeights")) {
            // Exercise the checkpoint upload path end to end: the same deterministic array
            // goes through the native quantise-pack path and the CPU reference's, and the
            // parity assertions below then prove both uploads produced the same arithmetic.
            // The values sweep sign and magnitude so a byte-order or offset slip in the
            // native packer cannot cancel out.
            val uploaded = FloatArray(reference.expectedWeightCount) { index ->
                ((index % 17 - 8) / 8f) * 0.09f + (index % 5) * 1e-3f
            }
            backend.loadWeights(uploaded)
            reference.loadWeights(uploaded)
        }
        try {
            val scheduler = SslaLiteScheduler(schedulerConfig, backend)
            val packed = intArrayOf(
                pack(8, 8, 1),
                pack(24, 8, 0),
                pack(40, 24, 1),
                pack(56, 40, 0)
            )
            val timestamps = intArrayOf(
                0,
                (microBatchUs / 2L).toInt(),
                microBatchUs.toInt(),
                (microBatchUs + microBatchUs / 2L).toInt()
            )
            val dispatches = scheduler.offer(packed, timestamps, packed.size).toMutableList()
            scheduler.flush()?.let(dispatches::add)

            assertTrue("smoke test produced no dispatch", dispatches.isNotEmpty())
            assertTrue(
                "smoke test Vulkan dispatch failed",
                dispatches.all { it.backendResult.success }
            )
            assertTrue(
                "smoke test produced no local head output",
                dispatches.any { it.backendResult.headOutputs.isNotEmpty() }
            )
            val firstDescriptor = dispatches.first().descriptor
            val firstVulkanOutput = dispatches.first().backendResult.headOutputs.copyOf()
            dispatches.forEachIndexed { index, dispatch ->
                val vulkanOutput = dispatch.backendResult.headOutputs
                val referenceOutput = reference.execute(dispatch.descriptor).headOutputs
                assertFinite("Vulkan dispatch $index", vulkanOutput)
                assertFinite("CPU reference dispatch $index", referenceOutput)
                assertArrayClose(
                    message = "CPU/Vulkan parity failed at dispatch $index",
                    expected = referenceOutput,
                    actual = vulkanOutput
                )
            }

            // Executing the same local update again must observe and change persistent state.
            val persistentVulkan = backend.execute(firstDescriptor).headOutputs
            val persistentReference = reference.execute(firstDescriptor).headOutputs
            assertArrayClose(
                message = "CPU/Vulkan parity failed after a persistent-state update",
                expected = persistentReference,
                actual = persistentVulkan
            )
            assertTrue(
                "repeated dispatch did not change persistent state",
                maxAbsoluteDifference(firstVulkanOutput, persistentVulkan) >
                    MIN_PERSISTENCE_DELTA
            )

            // Resetting both implementations must recover the original zero-state result.
            backend.reset()
            reference.reset()
            val resetVulkan = backend.execute(firstDescriptor).headOutputs
            val resetReference = reference.execute(firstDescriptor).headOutputs
            assertArrayClose(
                message = "CPU/Vulkan parity failed after reset",
                expected = resetReference,
                actual = resetVulkan
            )
            assertArrayClose(
                message = "Vulkan reset did not restore the initial state",
                expected = firstVulkanOutput,
                actual = resetVulkan
            )
            assertNotEquals("CPU fallback must not be reported", "cpu-reference", backend.name)
            instrumentation.sendStatus(
                0,
                Bundle().apply {
                    putString("sslaVulkanDevice", backend.deviceDescription)
                }
            )
        } finally {
            backend.close()
        }
    }

    private fun booleanArgument(name: String): Boolean =
        argument(name, "false").equals("true", ignoreCase = true)

    private fun argument(name: String, defaultValue: String): String =
        InstrumentationRegistry.getArguments().getString(name, defaultValue).trim()

    private fun pack(x: Int, y: Int, polarity: Int): Int =
        (x shl 11) or (y shl 1) or polarity

    private fun assertFinite(label: String, values: FloatArray) {
        values.forEachIndexed { index, value ->
            assertTrue("$label output[$index] is not finite: $value", value.isFinite())
        }
    }

    private fun assertArrayClose(
        message: String,
        expected: FloatArray,
        actual: FloatArray
    ) {
        assertEquals("$message: output size", expected.size, actual.size)
        expected.indices.forEach { index ->
            val tolerance = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * abs(expected[index])
            val difference = abs(expected[index] - actual[index])
            assertTrue(
                "$message at output[$index]: expected=${expected[index]}, " +
                    "actual=${actual[index]}, difference=$difference, tolerance=$tolerance",
                difference <= tolerance
            )
        }
    }

    private fun maxAbsoluteDifference(first: FloatArray, second: FloatArray): Float {
        assertEquals("output size changed", first.size, second.size)
        var maximum = 0f
        for (index in first.indices) {
            maximum = max(maximum, abs(first[index] - second[index]))
        }
        return maximum
    }

    companion object {
        private const val NANOS_PER_MILLISECOND = 1_000_000L
        private const val MICROS_PER_SECOND = 1_000_000L
        // No fixed host/local-head limits live here any more. The deadline is dynamic
        // (config.deadlineUs) and the 15 ms local-head bound belongs to the protocol, so a
        // copy in this file would be a second source of truth that silently drifts.
        private const val ABSOLUTE_TOLERANCE = 5e-4f
        private const val RELATIVE_TOLERANCE = 5e-4f
        private const val MIN_PERSISTENCE_DELTA = 1e-5f
    }
}
