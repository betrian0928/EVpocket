package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SslaLiteBenchmarkProtocolTest {
    @Test
    fun `equal queue buffer time resolves to period-specific packet capacities`() {
        val expected = mapOf(
            500L to 320,
            1_000L to 160,
            2_000L to 80,
            5_000L to 32
        )

        for ((microBatchUs, packetCapacity) in expected) {
            val protocol = protocol(microBatchUs = microBatchUs, queueBufferUs = 160_000L)
            assertEquals(packetCapacity, protocol.queueCapacityPackets)
            assertEquals(160_000L, protocol.effectiveQueueBufferUs)
        }
    }

    @Test
    fun `queue capacity rounds upward without silently adding a packet`() {
        val protocol = protocol(microBatchUs = 5_000L, queueBufferUs = 10_001L)

        assertEquals(3, protocol.queueCapacityPackets)
        assertEquals(15_000L, protocol.effectiveQueueBufferUs)
    }

    @Test
    fun `phase attribution follows source time at the exact boundary`() {
        val protocol = protocol(microBatchUs = 2_000L)

        assertEquals(
            SslaLiteBenchmarkPhase.STREAM_START,
            protocol.phaseForPacketIndex(protocol.streamStartPacketCount - 1L)
        )
        assertEquals(
            SslaLiteBenchmarkPhase.SETTLING,
            protocol.phaseForPacketIndex(protocol.streamStartPacketCount)
        )
        assertEquals(
            SslaLiteBenchmarkPhase.SETTLING,
            protocol.phaseForPacketIndex(protocol.steadyStateStartPacket - 1L)
        )
        assertEquals(
            SslaLiteBenchmarkPhase.STEADY_STATE,
            protocol.phaseForPacketIndex(protocol.steadyStateStartPacket)
        )
        assertEquals(
            SslaLiteBenchmarkPhase.STREAM_START,
            protocol.phaseForSourceTimestampUs(protocol.streamStartUs - 1L)
        )
        assertEquals(
            SslaLiteBenchmarkPhase.SETTLING,
            protocol.phaseForSourceTimestampUs(protocol.streamStartUs)
        )
        assertEquals(
            SslaLiteBenchmarkPhase.STEADY_STATE,
            protocol.phaseForSourceTimestampUs(protocol.steadyStateStartUs)
        )
    }

    @Test
    fun `dynamic host gate uses the configured deadline rather than five milliseconds`() {
        val input = passingGateInput(hostP95Nanos = 750_000L)

        assertFalse(evaluateSslaLitePhaseGate(input, deadlineUs = 500L).passed)
        assertTrue(evaluateSslaLitePhaseGate(input, deadlineUs = 1_000L).passed)
    }

    @Test
    fun `steady trend checks cannot be bypassed by clean whole-run counters`() {
        val input = passingGateInput().copy(arrivalQueueTrendWithinBound = false)

        assertFalse(evaluateSslaLitePhaseGate(input, deadlineUs = 1_000L).passed)
        assertTrue(
            evaluateSslaLitePhaseGate(
                input.copy(requireTrendChecks = false),
                deadlineUs = 1_000L
            ).passed
        )
    }

    @Test
    fun `requested gate never bypasses whole-run integrity`() {
        assertFalse(
            requestedSslaLiteGatePassed(
                requiredGate = SslaLiteRequiredGate.STEADY_STATE,
                integrityGatePassed = false,
                streamStartGatePassed = false,
                steadyStateGatePassed = true
            )
        )
        assertTrue(
            requestedSslaLiteGatePassed(
                requiredGate = SslaLiteRequiredGate.STEADY_STATE,
                integrityGatePassed = true,
                streamStartGatePassed = false,
                steadyStateGatePassed = true
            )
        )
        assertFalse(
            requestedSslaLiteGatePassed(
                requiredGate = SslaLiteRequiredGate.BOTH,
                integrityGatePassed = true,
                streamStartGatePassed = false,
                steadyStateGatePassed = true
            )
        )
    }

    @Test
    fun `steady boundary is clean only when both scheduler debt counters are zero`() {
        assertTrue(isSslaLiteSteadyBoundaryClean(0L, 0))
        assertFalse(isSslaLiteSteadyBoundaryClean(1L, 0))
        assertFalse(isSslaLiteSteadyBoundaryClean(0L, 1))
    }

    @Test
    fun `unaligned phase boundaries and excessive packet capacities fail fast`() {
        assertIllegalArgument {
            protocol(microBatchUs = 3_000L)
        }
        assertIllegalArgument {
            protocol(microBatchUs = 500L, queueBufferUs = 2_048_001L)
        }
    }

    private fun protocol(
        microBatchUs: Long,
        queueBufferUs: Long = 160_000L
    ): SslaLiteBenchmarkProtocol = SslaLiteBenchmarkProtocol(
        microBatchUs = microBatchUs,
        deadlineUs = microBatchUs,
        streamStartSeconds = 1L,
        settlingSeconds = 9L,
        measurementSeconds = 60L,
        queueBufferUs = queueBufferUs
    )

    private fun passingGateInput(
        hostP95Nanos: Long = 700_000L
    ): SslaLitePhaseGateInput = SslaLitePhaseGateInput(
        evaluated = true,
        hostSamples = 100L,
        hostP95Nanos = hostP95Nanos,
        localHeadSamples = 100L,
        localHeadP95Nanos = 10_000_000L,
        expectedEvents = 1_000L,
        inputEvents = 1_000L,
        acceptedEvents = 1_000L,
        processedEvents = 1_000L,
        expectedBatches = 100L,
        scheduledBatches = 100L,
        overflowEvents = 0L,
        overflowBatches = 0L,
        failedDispatches = 0L,
        schedulerBacklogTrendWithinBound = true,
        arrivalQueueTrendWithinBound = true,
        requireTrendChecks = true
    )

    private fun assertIllegalArgument(block: () -> Unit) {
        try {
            block()
            fail("Expected IllegalArgumentException")
        } catch (_: IllegalArgumentException) {
            // Expected.
        }
    }

    @Test
    fun `event driven boundary tolerates hysteresis below the trigger but not carry over`() {
        // Periodic: the bar stays at zero.
        assertTrue(isSslaLiteSteadyBoundaryClean(0L, 0))
        assertFalse(isSslaLiteSteadyBoundaryClean(1L, 1))

        // Event-driven at 125: fewer than 125 dirty tiles were never owed a dispatch.
        assertTrue(isSslaLiteSteadyBoundaryClean(116L, 116, asyncTriggerTiles = 125))
        assertTrue(isSslaLiteSteadyBoundaryClean(400L, 124, asyncTriggerTiles = 125))
        // At or above the threshold a dispatch was owed, so the boundary is contaminated.
        assertFalse(isSslaLiteSteadyBoundaryClean(400L, 125, asyncTriggerTiles = 125))
        assertFalse(isSslaLiteSteadyBoundaryClean(400L, 900, asyncTriggerTiles = 125))
    }

}
