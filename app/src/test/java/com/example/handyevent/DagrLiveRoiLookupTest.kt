package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import java.util.Random

class DagrLiveRoiLookupTest {
    private fun roi(box: AlgorithmBox = AlgorithmBox(100.5f, 50.25f, 900.75f, 700.5f),
                    rotation: Int = 0, generation: Long = 1,
                    geometry: SensorGeometry = SensorGeometry(1280, 720)) =
        DagrLiveRoi(CommonViewRoi(2, generation, SensorGeometry(640, 480), geometry,
            AlgorithmBox(0f, 0f, 640f, 480f), box), rotation)

    @Test fun everySensorPixelKeepsReferenceQuantizationAndHalfOpenBounds() {
        // Full, fractional, almost-one-pixel and no-integral-pixel ROIs stress division,
        // truncation and reversed-axis clamps without relying on a floating tolerance.
        val boxes = listOf(AlgorithmBox(0f, 0f, 1280f, 720f),
            AlgorithmBox(151.06131f, 215.48413f, 827.2713f, 670.77435f),
            AlgorithmBox(639.99f, 359.99f, 640.01f, 360.01f),
            AlgorithmBox(640.1f, 360.1f, 640.9f, 360.9f))
        for (box in boxes) for (rotation in listOf(0, 90, 180, 270)) {
            val region = roi(box, rotation)
            val table = requireNotNull(DagrLiveRoiLookup.create(region))
            assertEquals((1280 + 720) * 4, table.bytes)
            for (y in -1..720) for (x in -1..1280) {
                val expected = region.eventToPackedModel(x, y)
                val actual = table.eventToPackedModel(x, y)
                if (expected != actual) fail("rotation=$rotation box=$box at $x,$y: $expected != $actual")
            }
            assertEquals(-1, table.eventToPackedModel(Int.MAX_VALUE, 0))
        }
    }

    private fun compare(a: DagrLiveWindow, b: DagrLiveWindow) {
        assertEquals(a.generation, b.generation)
        assertEquals(a.startUs, b.startUs); assertEquals(a.endUs, b.endUs)
        assertEquals(a.receivedNs, b.receivedNs)
        assertArrayEquals(a.positions.map(Float::toRawBits).toIntArray(), b.positions.map(Float::toRawBits).toIntArray())
        assertArrayEquals(a.polarity.map(Float::toRawBits).toIntArray(), b.polarity.map(Float::toRawBits).toIntArray())
    }

    @Test fun windowBitsAndCountersSurviveRoiChangesWrapOverflowAndReconnect() {
        val random = Random(0xA715507)
        for (skipOverflow in listOf(false, true)) for (capacity in listOf(1, 4096, 150_000)) {
            val reference = DagrLiveWindowBuilder(capacity, skipOverflowMapping = skipOverflow)
            val candidate = DagrLiveWindowBuilder(capacity, skipOverflowMapping = skipOverflow, roiLookup = true)
            var generation = 1L
            reference.reset(generation); candidate.reset(generation)
            var timestamp = 0xffff_ffffL - 25_000
            var windows = 0
            fun offer(x: IntArray, t: IntArray, region: DagrLiveRoi, offset: Int = 0, size: Int = x.size - offset) {
                val a = mutableListOf<DagrLiveWindow>(); val b = mutableListOf<DagrLiveWindow>()
                reference.offer(x, t, offset, size, region, 777, a::add)
                candidate.offer(x, t, offset, size, region.copy(), 777, b::add)
                assertEquals(a.size, b.size)
                a.zip(b).forEach { (expected, actual) -> compare(expected, actual) }
                windows += a.size
                assertEquals(reference.stats().copy(offerNs = 0, copyNs = 0, emitNs = 0),
                    candidate.stats().copy(offerNs = 0, copyNs = 0, emitNs = 0))
                assertTrue(candidate.roiLookupBytes in 0..DagrLiveRoiLookup.MAX_BYTES)
            }
            // Exactly full + outside tail is accepted; one more inside event rejects whole.
            val packed = (640 shl 11) or (360 shl 1) or 1
            offer(IntArray(capacity) { packed }, IntArray(capacity) { timestamp.toInt() }, roi())
            offer(intArrayOf((1280 shl 11), packed), intArrayOf((timestamp + 1).toInt(), (timestamp + 50_000).toInt()), roi())
            timestamp += 50_000
            offer(IntArray(capacity) { packed }, IntArray(capacity) { timestamp.toInt() }, roi())
            offer(intArrayOf(packed), intArrayOf((timestamp + 50_000).toInt()), roi())
            timestamp += 50_000
            repeat(55) { batch ->
                if (batch == 21) { reference.discardPartial(); candidate.discardPartial() }
                if (batch == 36) {
                    generation++; timestamp = 0
                    reference.reset(generation); candidate.reset(generation)
                }
                val box = if (batch % 5 == 0) AlgorithmBox(640.1f, 360.1f, 640.9f, 360.9f)
                    else AlgorithmBox(100.5f, 50.25f, 900.75f, 700.5f)
                val region = roi(box, (batch % 4) * 90, generation)
                val n = 800 + random.nextInt(2000)
                val x = IntArray(n + 9); val t = IntArray(n + 9)
                for (i in 4 until 4 + n) {
                    x[i] = (random.nextInt(1500) shl 11) or (random.nextInt(900) shl 1) or (i and 1)
                    timestamp += random.nextInt(2)
                    t[i] = timestamp.toInt()
                }
                if (batch % 9 == 0) t[4 + n / 2] -= 2000
                offer(x, t, region, 4, n)
                if (batch % 7 == 0) timestamp += 100_000
            }
            offer(intArrayOf(packed, packed), intArrayOf((timestamp + 50_000).toInt(),
                (timestamp + 100_000).toInt()), roi(generation = generation))
            assertTrue(windows > 0)
            assertTrue(candidate.stats().eventsOverflowed > 0)
            assertTrue(candidate.stats().windowsRejected > 0)
            assertTrue(candidate.stats().invalidTimestamps > 0)
        }
    }

    @Test fun unusualGeometryFallsBackAndInvalidRoisKeepTheirValidation() {
        val region = roi(AlgorithmBox(4095.5f, 0f, 5000f, 720f), geometry = SensorGeometry(5000, 720))
        assertNull(DagrLiveRoiLookup.create(region))
        val a = DagrLiveWindowBuilder(); val b = DagrLiveWindowBuilder(roiLookup = true)
        a.reset(1); b.reset(1)
        val x = intArrayOf((4500 shl 11) or 1, (4999 shl 11), 1)
        val t = intArrayOf(0, 49_999, 50_000)
        val expected = mutableListOf<DagrLiveWindow>(); val actual = mutableListOf<DagrLiveWindow>()
        a.offer(x, t, 3, region, 0, expected::add); b.offer(x, t, 3, region, 0, actual::add)
        compare(expected.single(), actual.single())
        assertEquals(0, b.roiLookupBytes)
        for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, -1f))
            assertThrows(IllegalArgumentException::class.java) { roi(AlgorithmBox(bad, 0f, 1280f, 720f)) }
        assertThrows(IllegalArgumentException::class.java) { roi(rotation = 45) }
        assertThrows(IllegalArgumentException::class.java) { DagrLiveWindowBuilder(native = true, roiLookup = true) }
    }
}
