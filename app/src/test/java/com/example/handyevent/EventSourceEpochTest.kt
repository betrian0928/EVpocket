package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test

class EventSourceEpochTest {
    private fun source() = EventSourceEpoch(SensorGeometry(1280, 720))
    private fun start(source: EventSourceEpoch) = requireNotNull(source.beginInitialization())
        .also { source.activate(it.generation) }.generation
    private fun tokens(vararg words: Int) = ByteArray(words.size * 2).also { bytes ->
        words.forEachIndexed { i, word -> bytes[2 * i] = word.toByte(); bytes[2 * i + 1] = (word ushr 8).toByte() }
    }

    @Test fun stopPreventsLateInitializationFromReactivatingTheSource() {
        val source = source()
        val initial = requireNotNull(source.beginInitialization())
        assertFalse(source.accepts(initial.generation))
        assertEquals(SensorGeometry(1280, 720), initial.geometry)
        source.close() // stop while native initialization is still running
        assertNull(source.activate(initial.generation))
        assertFalse(source.state.active)
        assertNull(source.beginInitialization()) // a late initialize must not reopen a stopped reader
        val reboundSource = source()
        val rebound = start(reboundSource)
        assertTrue(rebound > initial.generation)
        assertTrue(reboundSource.accepts(rebound))
        assertFalse(source.accepts(initial.generation))
        assertTrue(start(source()) > rebound) // a newly allocated reader cannot reuse the identity
    }

    @Test fun failedRequeueKeepsOldRequestIdentityAndLateCompletionIsRejected() {
        val source = source()
        val first = start(source)
        val requests = EventRequestEpochs(2, source)
        assertTrue(requests.submit(0) { true })
        val second = start(source)
        assertFalse(requests.submit(0) { false })
        assertEquals(first, requests.completedGeneration(0))
        assertFalse(source.accepts(requests.completedGeneration(0)))
        assertTrue(requests.submit(1) { true })
        assertEquals(second, requests.completedGeneration(1))
        assertTrue(source.accepts(requests.completedGeneration(1)))
    }

    @Test fun requestIdentityIsCapturedBeforeTheQueueCallCanOverlapReset() {
        val source = source()
        val first = start(source)
        val requests = EventRequestEpochs(1, source)
        assertTrue(requests.submit(0) { start(source); true })
        assertEquals(first, requests.completedGeneration(0))
        assertFalse(source.accepts(requests.completedGeneration(0)))
    }

    @Test fun requestQueuedDuringInitializationDoesNotBecomeCurrentWhenInitializationFinishes() {
        val source = source()
        val initializing = requireNotNull(source.beginInitialization())
        val requests = EventRequestEpochs(1, source)
        assertTrue(requests.submit(0) { true })
        source.activate(initializing.generation)
        assertEquals(0L, requests.completedGeneration(0))
        assertFalse(source.accepts(requests.completedGeneration(0)))
    }

    @Test fun newGenerationNeedsFreshTimeHighAndDoesNotTurnResetIntoTimestampWrap() {
        val source = source()
        val first = start(source)
        val decoder = LiveEventDecoder(source::accepts)
        val xyp = IntArray(8)
        val ts = IntArray(8)
        fun decode(generation: Long, vararg words: Int): Int {
            val raw = tokens(*words)
            return decoder.decode(generation, raw, 0, raw.size, xyp, ts)
        }
        assertEquals(1, decode(first, 0x8FFF, 0x6FFE, 0x0007, 0x280B))
        assertEquals(0xFFFFFE, ts[0])
        assertEquals(1, decode(first, 0x280C)) // previous state spans USB chunks
        val second = start(source)
        assertEquals(0, decode(second, 0x6001, 0x280B)) // old TH may not leak
        assertEquals(0, decode(first, 0x8FFF, 0x280B)) // late block cannot change new decoder state
        assertEquals(1, decode(second, 0x8000, 0x6002, 0x0003, 0x2809))
        assertEquals(2, ts[0])
        assertEquals((9 shl 11) or (3 shl 1) or 1, xyp[0])
    }

    @Test fun realTimeHighWrapInsideOneGenerationStillExtendsTheTimestamp() {
        val source = source()
        val generation = start(source)
        val decoder = LiveEventDecoder(source::accepts)
        val raw = tokens(0x8FFF, 0x6FFE, 0x0001, 0x2002, 0x8000, 0x6003, 0x2002)
        val xyp = IntArray(8)
        val ts = IntArray(8)
        assertEquals(2, decoder.decode(generation, raw, 0, raw.size, xyp, ts))
        assertArrayEquals(intArrayOf(0xFFFFFE, 0x1000003), ts.copyOf(2))
    }

    @Test fun sourceInvalidatedDuringDecodeSuppressesTheWholeOutputBatch() {
        val source = source()
        val generation = start(source)
        var checks = 0
        val decoder = LiveEventDecoder {
            checks++
            if (checks == 2) source.close()
            source.accepts(it)
        }
        val raw = tokens(0x8000, 0x6001, 0x0001, 0x2002)
        assertEquals(0, decoder.decode(generation, raw, 0, raw.size, IntArray(8), IntArray(8)))
        assertEquals(2, checks)
    }
}
