package com.example.handyevent

import kotlin.math.abs
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EventExactAffineReferenceTest {
    @Test
    fun `global serial order and stable state segmentation are numerically equivalent`() {
        val config = EventExactAffineConfig(
            stateCount = 3,
            channels = 3,
            logDecayRates = floatArrayOf(-1.5f, 0.25f, 1.0f),
            timeUnitUs = 1_000L
        )
        val initial = EventExactAffineSnapshot.initial(
            config = config,
            initialTimestampUs = 100L,
            states = floatArrayOf(
                0.2f, -0.1f, 0.4f,
                -0.3f, 0.7f, 0.1f,
                0.0f, -0.2f, 0.5f
            )
        )
        val events = listOf(
            event(0, stateId = 2, timestampUs = 110, retention = 0.2f, proposal = 0.8f),
            event(1, stateId = 0, timestampUs = 120, retention = -0.4f, proposal = -0.6f),
            event(2, stateId = 2, timestampUs = 130, retention = 1.1f, proposal = -0.2f),
            event(3, stateId = 1, timestampUs = 145, retention = 0.5f, proposal = 0.3f),
            event(4, stateId = 0, timestampUs = 160, retention = -0.8f, proposal = 1.4f),
            event(5, stateId = 2, timestampUs = 190, retention = 0.7f, proposal = -1.0f)
        )

        val serial = EventExactAffineReference.executeSerial(config, initial, events)
        val segmented = EventExactAffineReference.executeSegmented(config, initial, events)

        assertEquals(events.size, segmented.outputs.size)
        for (index in events.indices) {
            assertEquals(serial.outputs[index].sequenceId, segmented.outputs[index].sequenceId)
            assertEquals(serial.outputs[index].stateId, segmented.outputs[index].stateId)
            assertArrayEquals(
                "per-event state at source index $index",
                serial.outputs[index].state,
                segmented.outputs[index].state,
                NUMERICAL_TOLERANCE
            )
        }
        for (stateId in 0 until config.stateCount) {
            assertArrayEquals(
                "final state $stateId",
                serial.finalSnapshot.state(stateId),
                segmented.finalSnapshot.state(stateId),
                NUMERICAL_TOLERANCE
            )
            assertEquals(
                serial.finalSnapshot.lastTimestampUs(stateId),
                segmented.finalSnapshot.lastTimestampUs(stateId)
            )
        }
    }

    @Test
    fun `affine composition and inclusive scan match sequential application`() {
        val first = EventExactAffineTransform.of(
            scale = floatArrayOf(0.75f, 0.25f),
            bias = floatArrayOf(0.1f, -0.2f)
        )
        val second = EventExactAffineTransform.of(
            scale = floatArrayOf(0.5f, 0.8f),
            bias = floatArrayOf(-0.3f, 0.4f)
        )
        val third = EventExactAffineTransform.of(
            scale = floatArrayOf(0.9f, 0.6f),
            bias = floatArrayOf(0.2f, 0.1f)
        )
        val initial = floatArrayOf(0.4f, -0.7f)

        val sequentialSecond = second.apply(first.apply(initial))
        val composedSecond = first.then(second).apply(initial)
        assertArrayEquals(sequentialSecond, composedSecond, NUMERICAL_TOLERANCE)

        val scan = EventExactAffineReference.inclusiveScan(listOf(first, second, third))
        assertArrayEquals(first.apply(initial), scan[0].apply(initial), NUMERICAL_TOLERANCE)
        assertArrayEquals(sequentialSecond, scan[1].apply(initial), NUMERICAL_TOLERANCE)
        assertArrayEquals(
            third.apply(sequentialSecond),
            scan[2].apply(initial),
            NUMERICAL_TOLERANCE
        )
    }

    @Test
    fun `microbatch partition does not change the logical per-event trajectory`() {
        val config = EventExactAffineConfig(
            stateCount = 4,
            channels = 2,
            logDecayRates = floatArrayOf(-0.8f, 0.6f),
            timeUnitUs = 1_000L
        )
        val initial = EventExactAffineSnapshot.initial(
            config = config,
            initialTimestampUs = 1_000L,
            states = floatArrayOf(0.1f, -0.2f, 0.3f, 0.4f, -0.5f, 0.6f, 0.7f, -0.8f)
        )
        val events = List(37) { index ->
            val signed = (index % 9 - 4) * 0.23f
            EventExactAffineInput(
                sequenceId = index.toLong(),
                stateId = (index * 3 + index / 5) % config.stateCount,
                timestampUs = 1_010L + index * 17L,
                retentionLogits = floatArrayOf(signed, 0.5f - signed),
                proposalLogits = floatArrayOf(1.2f * signed, -0.7f * signed + 0.1f)
            )
        }
        val whole = EventExactAffineReference.executeSegmented(config, initial, events)
        val fixedChunks = executeInChunks(config, initial, events, intArrayOf(4, 4, 4, 4, 4, 4, 4, 4, 4, 1))
        val pseudoRandomChunks = executeInChunks(
            config,
            initial,
            events,
            intArrayOf(1, 7, 2, 5, 3, 8, 1, 4, 6)
        )

        assertTraceEquivalent(whole, fixedChunks, config)
        assertTraceEquivalent(whole, pseudoRandomChunks, config)
    }

    @Test
    fun `longer real-time gap produces stronger state decay`() {
        val config = EventExactAffineConfig(
            stateCount = 1,
            channels = 1,
            logDecayRates = floatArrayOf(1.5f),
            timeUnitUs = 1_000L
        )
        val initial = EventExactAffineSnapshot.initial(
            config = config,
            initialTimestampUs = 0L,
            states = floatArrayOf(1f)
        )
        val shortGap = EventExactAffineReference.executeSerial(
            config,
            initial,
            listOf(event(0, 0, 10, retention = 8f, proposal = 0f, channels = 1))
        ).finalSnapshot.state(0).single()
        val longGap = EventExactAffineReference.executeSerial(
            config,
            initial,
            listOf(event(0, 0, 900, retention = 8f, proposal = 0f, channels = 1))
        ).finalSnapshot.state(0).single()

        assertTrue("short gap should preserve positive state", shortGap > 0f)
        assertTrue("longer gap should decay more state", longGap < shortGap)
    }

    @Test
    fun `bounded proposal and convex recurrence keep state bounded without clamping`() {
        val config = EventExactAffineConfig(
            stateCount = 2,
            channels = 2,
            logDecayRates = floatArrayOf(-12f, 12f),
            timeUnitUs = 1_000L
        )
        val initial = EventExactAffineSnapshot.initial(
            config,
            states = floatArrayOf(-1f, 1f, 0.5f, -0.5f)
        )
        val events = List(2_000) { index ->
            EventExactAffineInput(
                sequenceId = index.toLong(),
                stateId = index and 1,
                timestampUs = index.toLong(),
                retentionLogits = floatArrayOf(
                    if (index % 3 == 0) 30f else -30f,
                    if (index % 5 == 0) -30f else 30f
                ),
                proposalLogits = floatArrayOf(
                    if (index % 7 == 0) 80f else -80f,
                    if (index % 11 == 0) -80f else 80f
                )
            )
        }

        val trace = EventExactAffineReference.executeSegmented(config, initial, events)

        for (output in trace.outputs) {
            assertTrue(output.state.all { value -> value.isFinite() })
            assertTrue(output.state.all { value -> value >= -1f && value <= 1f })
        }
    }

    @Test
    fun `conflicting events in one state remain order sensitive`() {
        val config = EventExactAffineConfig(
            stateCount = 1,
            channels = 1,
            logDecayRates = floatArrayOf(-20f),
            timeUnitUs = 1_000L
        )
        val initial = EventExactAffineSnapshot.initial(config)
        val positiveThenNegative = listOf(
            event(0, 0, 10, retention = 0f, proposal = 2f, channels = 1),
            event(1, 0, 10, retention = 0f, proposal = -2f, channels = 1)
        )
        val negativeThenPositive = listOf(
            event(0, 0, 10, retention = 0f, proposal = -2f, channels = 1),
            event(1, 0, 10, retention = 0f, proposal = 2f, channels = 1)
        )

        val first = EventExactAffineReference.executeSegmented(
            config,
            initial,
            positiveThenNegative
        ).finalSnapshot.state(0).single()
        val second = EventExactAffineReference.executeSegmented(
            config,
            initial,
            negativeThenPositive
        ).finalSnapshot.state(0).single()

        assertTrue("same-state event order must affect the result", abs(first - second) > 0.1f)
        assertTrue(first < 0f)
        assertTrue(second > 0f)
    }

    @Test
    fun `first state timestamp anchors instead of decaying from sensor epoch zero`() {
        val config = EventExactAffineConfig(
            stateCount = 1,
            channels = 1,
            logDecayRates = floatArrayOf(2f),
            timeUnitUs = 1_000L
        )
        val initial = EventExactAffineSnapshot.initial(config, states = floatArrayOf(1f))
        val nearEpoch = EventExactAffineReference.executeSerial(
            config,
            initial,
            listOf(event(0, 0, 0L, retention = 8f, proposal = 0f, channels = 1))
        )
        val farEpoch = EventExactAffineReference.executeSerial(
            config,
            initial,
            listOf(
                event(
                    0,
                    0,
                    8_000_000_000L,
                    retention = 8f,
                    proposal = 0f,
                    channels = 1
                )
            )
        )

        assertArrayEquals(
            nearEpoch.finalSnapshot.state(0),
            farEpoch.finalSnapshot.state(0),
            NUMERICAL_TOLERANCE
        )
        assertEquals(8_000_000_000L, farEpoch.finalSnapshot.lastTimestampUs(0)!!)
    }

    @Test
    fun `snapshot rejects sequence replay across microbatches`() {
        val config = EventExactAffineConfig(
            stateCount = 2,
            channels = 1,
            logDecayRates = floatArrayOf(0f),
            timeUnitUs = 1_000L
        )
        val first = EventExactAffineReference.executeSerial(
            config,
            EventExactAffineSnapshot.initial(config),
            listOf(event(5, 0, 100L, retention = 0f, proposal = 0f, channels = 1))
        )

        org.junit.Assert.assertThrows(IllegalArgumentException::class.java) {
            EventExactAffineReference.executeSerial(
                config,
                first.finalSnapshot,
                listOf(event(5, 1, 101L, retention = 0f, proposal = 0f, channels = 1))
            )
        }
    }

    private fun event(
        sequenceId: Long,
        stateId: Int,
        timestampUs: Long,
        retention: Float,
        proposal: Float,
        channels: Int = CHANNELS_FOR_HELPER
    ): EventExactAffineInput = EventExactAffineInput(
        sequenceId = sequenceId,
        stateId = stateId,
        timestampUs = timestampUs,
        retentionLogits = floatArrayOf(retention, retention * 0.5f, -retention)
            .copyOf(channels),
        proposalLogits = floatArrayOf(proposal, -proposal * 0.25f, proposal * 0.75f)
            .copyOf(channels)
    )

    private fun executeInChunks(
        config: EventExactAffineConfig,
        initial: EventExactAffineSnapshot,
        events: List<EventExactAffineInput>,
        chunkSizes: IntArray
    ): EventExactAffineTrace {
        require(chunkSizes.all { it > 0 })
        require(chunkSizes.sum() == events.size)
        var snapshot = initial
        var start = 0
        val outputs = ArrayList<EventExactAffineOutput>(events.size)
        for (chunkSize in chunkSizes) {
            val trace = EventExactAffineReference.executeSegmented(
                config,
                snapshot,
                events.subList(start, start + chunkSize)
            )
            outputs += trace.outputs
            snapshot = trace.finalSnapshot
            start += chunkSize
        }
        return EventExactAffineTrace(snapshot, outputs)
    }

    private fun assertTraceEquivalent(
        expected: EventExactAffineTrace,
        actual: EventExactAffineTrace,
        config: EventExactAffineConfig
    ) {
        assertEquals(expected.outputs.size, actual.outputs.size)
        for (index in expected.outputs.indices) {
            assertEquals(expected.outputs[index].sequenceId, actual.outputs[index].sequenceId)
            assertArrayEquals(
                "partitioned per-event state at $index",
                expected.outputs[index].state,
                actual.outputs[index].state,
                NUMERICAL_TOLERANCE
            )
        }
        for (stateId in 0 until config.stateCount) {
            assertArrayEquals(
                "partitioned final state $stateId",
                expected.finalSnapshot.state(stateId),
                actual.finalSnapshot.state(stateId),
                NUMERICAL_TOLERANCE
            )
            assertEquals(
                expected.finalSnapshot.lastTimestampUs(stateId),
                actual.finalSnapshot.lastTimestampUs(stateId)
            )
        }
        assertEquals(expected.finalSnapshot.lastSequenceId, actual.finalSnapshot.lastSequenceId)
        assertEquals(
            expected.finalSnapshot.lastGlobalTimestampUs,
            actual.finalSnapshot.lastGlobalTimestampUs
        )
    }

    companion object {
        private const val CHANNELS_FOR_HELPER = 3
        private const val NUMERICAL_TOLERANCE = 2e-6f
    }
}
