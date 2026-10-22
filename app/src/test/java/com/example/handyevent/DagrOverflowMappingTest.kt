package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.Random

class DagrOverflowMappingTest {
    private fun roi(box: AlgorithmBox = AlgorithmBox(0f, 0f, 1280f, 720f), rotation: Int = 0,
                    generation: Long = 1) = DagrLiveRoi(CommonViewRoi(2, generation,
        SensorGeometry(640, 480), SensorGeometry(1280, 720), AlgorithmBox(0f, 0f, 640f, 480f), box), rotation)
    private fun packed(x: Int = 640, y: Int = 360, p: Int = 1) = (x shl 11) or (y shl 1) or p

    private class PairOfBuilders(capacity: Int) {
        val reference = DagrLiveWindowBuilder(capacity, skipOverflowMapping = false)
        val candidate = DagrLiveWindowBuilder(capacity, skipOverflowMapping = true)
        val expected = mutableListOf<DagrLiveWindow>()
        val actual = mutableListOf<DagrLiveWindow>()
        init { reset(1) }
        fun reset(generation: Long) { reference.reset(generation); candidate.reset(generation) }
        fun discard() { reference.discardPartial(); candidate.discardPartial() }
        fun offer(x: IntArray, t: IntArray, roi: DagrLiveRoi, offset: Int = 0, size: Int = x.size - offset) {
            reference.offer(x, t, offset, size, roi, 123, expected::add)
            candidate.offer(x, t, offset, size, roi, 123, actual::add)
            assertEquals(reference.stats().copy(offerNs = 0, copyNs = 0, emitNs = 0),
                candidate.stats().copy(offerNs = 0, copyNs = 0, emitNs = 0))
        }
        fun verify() {
            assertEquals(expected.size, actual.size)
            expected.zip(actual).forEach { (a, b) ->
                assertEquals(a.generation, b.generation)
                assertEquals(a.startUs, b.startUs); assertEquals(a.endUs, b.endUs)
                assertEquals(a.receivedNs, b.receivedNs)
                assertArrayEquals(a.positions.map(Float::toRawBits).toIntArray(), b.positions.map(Float::toRawBits).toIntArray())
                assertArrayEquals(a.polarity.map(Float::toRawBits).toIntArray(), b.polarity.map(Float::toRawBits).toIntArray())
            }
        }
    }

    @Test fun exactCapacityWithOutsideTailIsEmittedButExtraInsideEventRejectsWholeWindow() {
        for (capacity in listOf(1, 7, 150_000)) {
            val pair = PairOfBuilders(capacity)
            pair.offer(IntArray(capacity) { packed() }, IntArray(capacity), roi())
            pair.offer(intArrayOf(packed(1280, 0), packed(0, 720)), intArrayOf(1, 2), roi())
            pair.offer(intArrayOf(packed()), intArrayOf(50_000), roi())
            assertEquals(capacity, pair.actual.single().polarity.size)
            assertEquals(0L, pair.candidate.stats().windowsRejected)
            pair.offer(IntArray(capacity) { packed() }, IntArray(capacity) { 50_001 }, roi())
            pair.offer(intArrayOf(packed(), packed()), intArrayOf(100_000, 150_000), roi())
            assertEquals(1L, pair.candidate.stats().windowsRejected)
            assertEquals(1L, pair.candidate.stats().eventsOverflowed)
            assertEquals(1, pair.actual.last().polarity.size)
            pair.verify()
        }
    }

    @Test fun fractionalAndTinyRoiBoundsRemainHalfOpenAtEveryRotation() {
        for (box in listOf(AlgorithmBox(100.5f, 50.25f, 900.75f, 700.5f),
            AlgorithmBox(639.99f, 359.99f, 640.01f, 360.01f))) for (rotation in listOf(0, 90, 180, 270)) {
            val region = roi(box, rotation)
            val pair = PairOfBuilders(1)
            pair.offer(intArrayOf(packed()), intArrayOf(0), region)
            val x = mutableListOf<Int>()
            for (px in listOf(100, 101, 639, 640, 641, 900, 901, 1280))
                for (py in listOf(50, 51, 359, 360, 361, 700, 701, 720)) {
                    val inside = !(px < box.x1 || px >= box.x2 || py < box.y1 || py >= box.y2)
                    assertEquals(inside, region.containsEvent(px, py))
                    assertEquals(inside, region.eventToPackedModel(px, py) >= 0)
                    x.add(packed(px, py))
                }
            pair.offer(x.toIntArray(), IntArray(x.size) { 1 }, region)
            pair.offer(intArrayOf(packed(), packed()), intArrayOf(50_000, 100_000), region)
            assertEquals(1L, pair.candidate.stats().windowsRejected)
            pair.verify()
        }
    }

    @Test fun saturatedWindowStillProcessesInvalidTimestampsWrapDiscardAndReconnect() {
        val pair = PairOfBuilders(1)
        pair.offer(IntArray(4) { packed() }, intArrayOf(-10, -9, 0, 49_990), roi())
        assertEquals(1L, pair.candidate.stats().windowsRejected)
        pair.offer(IntArray(3) { packed() }, intArrayOf(49_991, 49_000, 100_000), roi())
        assertEquals(1L, pair.candidate.stats().invalidTimestamps)
        // Invalid timestamp discards the overflowing partial without counting a rejection.
        assertEquals(1L, pair.candidate.stats().windowsRejected)
        pair.discard()
        pair.offer(IntArray(2) { packed() }, intArrayOf(120_000, 170_000), roi())
        assertEquals(4_295_087_296L, pair.actual.last().startUs)
        pair.reset(3)
        pair.offer(IntArray(2) { packed() }, intArrayOf(0, 50_000), roi(generation = 3))
        assertEquals(3L, pair.actual.last().generation)
        pair.verify()
    }

    @Test fun randomizedBatchCutsAndOffsetsKeepBitsCountersAndRecovery() {
        val random = Random(0xDA607L)
        for (rotation in listOf(0, 90, 180, 270)) for (capacity in listOf(1, 7, 4096)) {
            val region = roi(AlgorithmBox(100.5f, 50.25f, 900.75f, 700.5f), rotation)
            val pair = PairOfBuilders(capacity)
            var clock = 0xffff_ffffL - 2000
            // Guarantee saturation even for the largest capacity, before randomized cuts.
            pair.offer(IntArray(capacity + 2) { packed() }, IntArray(capacity + 2) { clock.toInt() }, region)
            clock += 50_000
            repeat(80) { batch ->
                val size = 100 + random.nextInt(1000)
                val x = IntArray(size + 11) { packed(640, 360, it and 1) }
                val t = IntArray(size + 11)
                repeat(size) { j ->
                    val at = j + 5
                    x[at] = packed(random.nextInt(1400), random.nextInt(800), random.nextInt(2))
                    clock += random.nextInt(2)
                    t[at] = clock.toInt()
                }
                if (batch % 13 == 0) clock += 150_000
                if (batch % 17 == 0) t[5 + size / 2] -= 2000
                if (batch == 31) pair.discard()
                if (batch == 61) pair.reset(1)
                pair.offer(x, t, region, 5, size)
            }
            pair.offer(intArrayOf(packed(), packed()), intArrayOf((clock + 50_000).toInt(),
                (clock + 100_000).toInt()), region)
            assertTrue(pair.candidate.stats().eventsOverflowed > 0)
            assertTrue(pair.candidate.stats().windowsRejected > 0)
            assertTrue(pair.candidate.stats().windowsEmitted > 0)
            pair.verify()
        }
    }
}
