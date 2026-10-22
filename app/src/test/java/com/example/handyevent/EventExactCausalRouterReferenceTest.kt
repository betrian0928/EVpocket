package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class EventExactCausalRouterReferenceTest {
    @Test
    fun `full-frame ego motion remains valid but predictable events stay cheap`() {
        val config = config(macrocellCount = 8, capacity = 4, initial = 4)
        val initial = EventExactCausalRouterSnapshot.initial(config)
        val baseTimestamp = 3_000_000_000L
        val events = List(80) { index ->
            event(
                sequenceId = index.toLong(),
                ownerMacrocellId = index % config.macrocellCount,
                timestampUs = baseTimestamp + index,
                physical = 0.99f,
                motionExplained = 0.99f,
                taskUtility = 0.02f
            )
        }

        val trace = EventExactCausalRouterReference.executeSerial(config, initial, events)

        assertEquals(events.size, trace.decisions.size)
        assertTrue(trace.decisions.all { it.physicalAccepted })
        assertTrue(trace.decisions.all { it.action == EventExactRouteAction.CHEAP_SHADOW_UPDATE })
        assertEquals(0L, trace.consumedCostUnits)
        for (cell in 0 until config.macrocellCount) {
            assertEquals(10L, trace.finalSnapshot.rawEventCount(cell))
            assertEquals(10L, trace.finalSnapshot.trustedEventCount(cell))
            assertEquals(config.initialTokenUnits, trace.finalSnapshot.tokensUnits(cell))
        }
    }

    @Test
    fun `task utility can admit an ego-motion-explained static target`() {
        val config = config(
            macrocellCount = 1,
            capacity = 2,
            initial = 2,
            deepCost = 2
        )
        val input = event(
            sequenceId = 0,
            ownerMacrocellId = 0,
            timestampUs = 8_000_000_000L,
            physical = 1f,
            motionExplained = 1f,
            taskUtility = 0.95f
        )

        val decision = EventExactCausalRouterReference.executeSerial(
            config,
            EventExactCausalRouterSnapshot.initial(config),
            listOf(input)
        ).decisions.single()

        assertTrue(decision.physicalAccepted)
        assertEquals(EventExactRouteAction.DEEP_UPDATE, decision.desiredAction)
        assertEquals(EventExactRouteAction.DEEP_UPDATE, decision.action)
        assertEquals(0L, decision.tokensAfterUnits)
    }

    @Test
    fun `physical noise is dropped without consuming token or contaminating trusted state`() {
        val config = config(macrocellCount = 1, capacity = 5, initial = 5)
        val input = event(
            sequenceId = 0,
            ownerMacrocellId = 0,
            timestampUs = 123_456_789L,
            physical = 0.1f,
            motionExplained = 0f,
            taskUtility = 1f
        )

        val trace = EventExactCausalRouterReference.executeSerial(
            config,
            EventExactCausalRouterSnapshot.initial(config),
            listOf(input)
        )
        val decision = trace.decisions.single()

        assertFalse(decision.physicalAccepted)
        assertEquals(EventExactRouteAction.DROP_INVALID, decision.action)
        assertEquals(5L, decision.tokensBeforeUnits)
        assertEquals(5L, decision.tokensAfterUnits)
        assertEquals(1L, trace.finalSnapshot.rawEventCount(0))
        assertEquals(0L, trace.finalSnapshot.trustedEventCount(0))
        assertEquals(input.timestampUs, trace.finalSnapshot.lastRawTimestampUs(0)!!)
        assertNull(trace.finalSnapshot.lastTrustedTimestampUs(0))
        assertNull(trace.finalSnapshot.lastExpensiveTimestampUs(0))
    }

    @Test
    fun `coherent motion residual can reach deep path through novelty`() {
        val config = config(
            macrocellCount = 1,
            capacity = 2,
            initial = 2,
            deepCost = 2,
            noveltyWeight = 0.8f
        )
        val input = event(
            sequenceId = 0,
            ownerMacrocellId = 0,
            timestampUs = 500L,
            physical = 0.95f,
            motionExplained = 0.05f,
            taskUtility = 0.1f
        )

        val decision = EventExactCausalRouterReference.executeSerial(
            config,
            EventExactCausalRouterSnapshot.initial(config),
            listOf(input)
        ).decisions.single()

        assertTrue(decision.motionNoveltyQ16 > q(0.9f))
        assertEquals(EventExactRouteAction.DEEP_UPDATE, decision.action)
    }

    @Test
    fun `hard local budgets downgrade overload without stealing another cell reserve`() {
        val config = config(
            macrocellCount = 2,
            capacity = 3,
            initial = 3,
            refill = 0,
            shallowCost = 1,
            deepCost = 2
        )
        val events = listOf(
            event(0, 0, 1_000, taskUtility = 1f),
            event(1, 0, 1_000, taskUtility = 1f),
            event(2, 0, 1_000, taskUtility = 1f),
            event(3, 1, 1_000, taskUtility = 1f)
        )

        val trace = EventExactCausalRouterReference.executeSerial(
            config,
            EventExactCausalRouterSnapshot.initial(config),
            events
        )

        assertEquals(
            listOf(
                EventExactRouteAction.DEEP_UPDATE,
                EventExactRouteAction.SHALLOW_UPDATE,
                EventExactRouteAction.CHEAP_SHADOW_UPDATE,
                EventExactRouteAction.DEEP_UPDATE
            ),
            trace.decisions.map { it.action }
        )
        assertFalse(trace.decisions[0].budgetDowngraded)
        assertTrue(trace.decisions[1].budgetDowngraded)
        assertTrue(trace.decisions[2].budgetDowngraded)
        assertEquals(0L, trace.finalSnapshot.tokensUnits(0))
        assertEquals(1L, trace.finalSnapshot.tokensUnits(1))
        assertEquals(5L, trace.consumedCostUnits)
        assertEquals(6L, config.aggregateBurstCapacityUnits)
        assertEquals(
            EventExactCausalRouterCounts(
                rawEvents = 4,
                invalidDropped = 0,
                shadowOnly = 1,
                shallowUpdates = 1,
                deepUpdates = 2,
                budgetDowngraded = 2
            ),
            trace.counts
        )
        assertEquals(trace.counts.rawEvents, trace.counts.invalidDropped + trace.counts.physicallyAccepted)
    }

    @Test
    fun `fixed-point refill has first-valid semantics and survives chunk boundaries exactly`() {
        val config = config(
            macrocellCount = 1,
            capacity = 3,
            initial = 0,
            refill = 3,
            shallowCost = 1,
            deepCost = 1
        )
        val baseTimestamp = 3_000_000_000L
        val events = listOf(
            event(0, 0, baseTimestamp, taskUtility = 1f),
            event(1, 0, baseTimestamp + 333_333L, taskUtility = 1f),
            event(2, 0, baseTimestamp + 666_666L, taskUtility = 1f),
            event(3, 0, baseTimestamp + 1_000_000L, taskUtility = 1f)
        )
        val initial = EventExactCausalRouterSnapshot.initial(config)

        val whole = EventExactCausalRouterReference.executeSerial(config, initial, events)
        val chunked = executeInChunks(config, initial, events, intArrayOf(1, 2, 1))

        assertEquals(
            listOf(
                EventExactRouteAction.CHEAP_SHADOW_UPDATE,
                EventExactRouteAction.CHEAP_SHADOW_UPDATE,
                EventExactRouteAction.DEEP_UPDATE,
                EventExactRouteAction.DEEP_UPDATE
            ),
            whole.decisions.map { it.action }
        )
        assertEquals(1L, whole.finalSnapshot.tokensUnits(0))
        assertEquals(0L, whole.finalSnapshot.refillRemainder(0))
        assertTraceExact(whole, chunked, config)
    }

    @Test
    fun `bucket saturation discards fractional credit`() {
        val config = config(
            macrocellCount = 1,
            capacity = 1,
            initial = 0,
            refill = 3,
            shallowCost = 1,
            deepCost = 1
        )
        val baseTimestamp = 7_000_000_000L
        val events = listOf(
            event(0, 0, baseTimestamp),
            event(1, 0, baseTimestamp + 166_667L),
            event(2, 0, baseTimestamp + 333_334L)
        )

        val snapshot = EventExactCausalRouterReference.executeSerial(
            config,
            EventExactCausalRouterSnapshot.initial(config),
            events
        ).finalSnapshot

        assertEquals(1L, snapshot.tokensUnits(0))
        assertEquals(0L, snapshot.refillRemainder(0))
    }

    @Test
    fun `serial and stable owner-segmented routing are exactly equivalent`() {
        val config = config(
            macrocellCount = 5,
            capacity = 7,
            initial = 3,
            refill = 11,
            refreshAgeUs = 137,
            refreshBoost = 0.25f
        )
        val events = List(113) { index ->
            event(
                sequenceId = index.toLong(),
                ownerMacrocellId = (index * 7 + index / 9) % config.macrocellCount,
                timestampUs = 10_000L + index * 17L,
                physical = if (index % 11 == 0) 0.2f else 0.9f,
                motionExplained = (index % 8) / 7f,
                taskUtility = ((index * 3) % 10) / 9f
            )
        }
        val initial = EventExactCausalRouterSnapshot.initial(config)

        val serial = EventExactCausalRouterReference.executeSerial(config, initial, events)
        val segmented = EventExactCausalRouterReference.executeSegmented(config, initial, events)

        assertTraceExact(serial, segmented, config)
    }

    @Test
    fun `random microbatch partition and future suffix do not change prefix decisions`() {
        val config = config(
            macrocellCount = 4,
            capacity = 5,
            initial = 2,
            refill = 13,
            refreshAgeUs = 101,
            refreshBoost = 0.3f
        )
        val events = List(97) { index ->
            event(
                sequenceId = index.toLong(),
                ownerMacrocellId = (index * 3 + index / 7) % config.macrocellCount,
                timestampUs = 50_000L + index * 13L,
                physical = if (index % 17 == 0) 0.25f else 0.95f,
                motionExplained = ((index * 5) % 13) / 12f,
                taskUtility = ((index * 7) % 17) / 16f
            )
        }
        val initial = EventExactCausalRouterSnapshot.initial(config)
        val whole = EventExactCausalRouterReference.executeSegmented(config, initial, events)
        val chunkSizes = deterministicChunkSizes(events.size)
        val chunked = executeInChunks(config, initial, events, chunkSizes)
        val prefixSize = 41
        val prefix = EventExactCausalRouterReference.executeSegmented(
            config,
            initial,
            events.subList(0, prefixSize)
        )

        assertTraceExact(whole, chunked, config)
        assertEquals(whole.decisions.subList(0, prefixSize), prefix.decisions)
        val empty = EventExactCausalRouterReference.executeSegmented(
            config,
            prefix.finalSnapshot,
            emptyList()
        )
        assertSnapshotExact(prefix.finalSnapshot, empty.finalSnapshot, config)
    }

    @Test
    fun `refresh debt advances only after an expensive update`() {
        val config = config(
            macrocellCount = 1,
            capacity = 3,
            initial = 3,
            refill = 0,
            shallowCost = 1,
            deepCost = 2,
            shallowThreshold = 0.4f,
            deepThreshold = 0.9f,
            refreshAgeUs = 1_000L,
            refreshBoost = 0.5f
        )
        val events = listOf(
            event(0, 0, 10_000L, taskUtility = 0f),
            event(1, 0, 10_500L, taskUtility = 0f),
            event(2, 0, 11_000L, taskUtility = 0f)
        )

        val trace = EventExactCausalRouterReference.executeSerial(
            config,
            EventExactCausalRouterSnapshot.initial(config),
            events
        )

        assertEquals(
            listOf(
                EventExactRouteAction.SHALLOW_UPDATE,
                EventExactRouteAction.CHEAP_SHADOW_UPDATE,
                EventExactRouteAction.SHALLOW_UPDATE
            ),
            trace.decisions.map { it.action }
        )
        assertEquals(11_000L, trace.finalSnapshot.lastExpensiveTimestampUs(0))
    }

    @Test
    fun `router rejects scores that can see the current or future event`() {
        val config = config(macrocellCount = 1, capacity = 2, initial = 2)
        val leaked = event(
            sequenceId = 7,
            ownerMacrocellId = 0,
            timestampUs = 100,
            historyValidThroughSequenceId = 7,
            taskUtility = 1f
        )

        assertThrows(IllegalArgumentException::class.java) {
            EventExactCausalRouterReference.executeSerial(
                config,
                EventExactCausalRouterSnapshot.initial(config),
                listOf(leaked)
            )
        }
    }

    private fun config(
        macrocellCount: Int,
        capacity: Long,
        initial: Long,
        refill: Long = 0L,
        shallowCost: Long = 1L,
        deepCost: Long = 2L,
        physicalThreshold: Float = 0.5f,
        shallowThreshold: Float = 0.4f,
        deepThreshold: Float = 0.75f,
        noveltyWeight: Float = 0.5f,
        refreshAgeUs: Long = 1_000_000L,
        refreshBoost: Float = 0f
    ): EventExactCausalRouterConfig = EventExactCausalRouterConfig(
        macrocellCount = macrocellCount,
        tokenCapacityUnits = capacity,
        initialTokenUnits = initial,
        refillUnitsPerSecond = refill,
        shallowCostUnits = shallowCost,
        deepCostUnits = deepCost,
        physicalAcceptThresholdQ16 = q(physicalThreshold),
        shallowPriorityThresholdQ16 = q(shallowThreshold),
        deepPriorityThresholdQ16 = q(deepThreshold),
        motionNoveltyWeightQ16 = q(noveltyWeight),
        refreshAgeUs = refreshAgeUs,
        refreshBoostQ16 = q(refreshBoost)
    )

    private fun event(
        sequenceId: Long,
        ownerMacrocellId: Int,
        timestampUs: Long,
        historyValidThroughSequenceId: Long = sequenceId - 1L,
        physical: Float = 1f,
        motionExplained: Float = 1f,
        taskUtility: Float = 0f
    ): EventExactCausalRouterInput = EventExactCausalRouterInput(
        sequenceId = sequenceId,
        ownerMacrocellId = ownerMacrocellId,
        timestampUs = timestampUs,
        historyValidThroughSequenceId = historyValidThroughSequenceId,
        physicalConfidenceQ16 = q(physical),
        motionExplainedQ16 = q(motionExplained),
        taskUtilityQ16 = q(taskUtility)
    )

    private fun executeInChunks(
        config: EventExactCausalRouterConfig,
        initial: EventExactCausalRouterSnapshot,
        events: List<EventExactCausalRouterInput>,
        chunkSizes: IntArray
    ): EventExactCausalRouterTrace {
        require(chunkSizes.all { it > 0 })
        require(chunkSizes.sum() == events.size)
        var snapshot = initial
        var start = 0
        val decisions = ArrayList<EventExactCausalRouterDecision>(events.size)
        for (chunkSize in chunkSizes) {
            val trace = EventExactCausalRouterReference.executeSegmented(
                config,
                snapshot,
                events.subList(start, start + chunkSize)
            )
            decisions += trace.decisions
            snapshot = trace.finalSnapshot
            start += chunkSize
        }
        return EventExactCausalRouterTrace(snapshot, decisions)
    }

    private fun deterministicChunkSizes(total: Int): IntArray {
        val pattern = intArrayOf(1, 7, 2, 13, 3, 5, 11)
        val chunks = ArrayList<Int>()
        var remaining = total
        var index = 0
        while (remaining > 0) {
            val size = minOf(pattern[index % pattern.size], remaining)
            chunks += size
            remaining -= size
            index++
        }
        return chunks.toIntArray()
    }

    private fun assertTraceExact(
        expected: EventExactCausalRouterTrace,
        actual: EventExactCausalRouterTrace,
        config: EventExactCausalRouterConfig
    ) {
        assertEquals(expected.decisions, actual.decisions)
        assertEquals(expected.consumedCostUnits, actual.consumedCostUnits)
        assertEquals(expected.counts, actual.counts)
        assertSnapshotExact(expected.finalSnapshot, actual.finalSnapshot, config)
    }

    private fun assertSnapshotExact(
        expected: EventExactCausalRouterSnapshot,
        actual: EventExactCausalRouterSnapshot,
        config: EventExactCausalRouterConfig
    ) {
        assertEquals(expected.streamSeen, actual.streamSeen)
        assertEquals(expected.lastSequenceId, actual.lastSequenceId)
        assertEquals(expected.lastGlobalTimestampUs, actual.lastGlobalTimestampUs)
        for (cell in 0 until config.macrocellCount) {
            assertEquals(expected.tokensUnits(cell), actual.tokensUnits(cell))
            assertEquals(expected.refillRemainder(cell), actual.refillRemainder(cell))
            assertEquals(expected.rawEventCount(cell), actual.rawEventCount(cell))
            assertEquals(expected.trustedEventCount(cell), actual.trustedEventCount(cell))
            assertEquals(expected.lastRawTimestampUs(cell), actual.lastRawTimestampUs(cell))
            assertEquals(
                expected.lastTrustedTimestampUs(cell),
                actual.lastTrustedTimestampUs(cell)
            )
            assertEquals(
                expected.lastExpensiveTimestampUs(cell),
                actual.lastExpensiveTimestampUs(cell)
            )
        }
    }

    private fun q(value: Float): Int = EventExactCausalRouterConfig.scoreQ16(value)
}
