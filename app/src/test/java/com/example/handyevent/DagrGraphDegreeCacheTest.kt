package com.example.handyevent

import org.junit.Assert.*
import org.junit.Test
import kotlin.random.Random

class DagrGraphDegreeCacheTest {
    @Test fun repeatedTopologyMatchesReferenceAndScansOnlyOnce() {
        val random = Random(0xDA67)
        for (nodes in listOf(1, 2, 7, 140, 2240)) {
            for (count in listOf(0, 1, 16, 513, 4096)) {
                val edges = IntArray(2 * count) { random.nextInt(nodes) }
                val degree = IntArray(nodes)
                for (e in 0 until count) degree[edges[count + e]]++
                val expected = degree.maxOrNull() ?: 0
                val before = edges.copyOf()
                val cache = DagrGraphDegreeCache()
                // One backbone layer plus the six head stages share this topology.
                repeat(7) {
                    assertEquals(expected, cache.maximumIncoming(edges, nodes, count))
                }
                assertEquals(1, cache.calculations)
                assertArrayEquals(before, edges)
            }
        }
    }

    @Test fun destinationHalfAndParallelEdgesDetermineStorageCapacity() {
        // All sources are zero, but only three destinations coincide. No deduplication.
        val edges = intArrayOf(0, 0, 0, 0, 0, 1, 1, 1, 2, 3)
        val cache = DagrGraphDegreeCache()
        assertEquals(3, cache.maximumIncoming(edges, 4, 5))
        assertEquals(16, maxOf(16, cache.maximumIncoming(edges, 4, 5)))
        val repeated = IntArray(40) { if (it < 20) it % 4 else 2 }
        assertEquals(20, maxOf(16, cache.maximumIncoming(repeated, 4, 20)))
        assertEquals(2, cache.calculations)
    }

    @Test fun changedArrayOrNodeGeometryRecomputesAndFailedScanIsNotPublished() {
        val cache = DagrGraphDegreeCache()
        val first = intArrayOf(0, 0, 1, 1)
        assertEquals(2, cache.maximumIncoming(first, 2, 2))
        assertEquals(2, cache.maximumIncoming(first, 3, 2))
        assertEquals(2, cache.calculations)
        val next = intArrayOf(0, 0, 0, 1)
        assertEquals(1, cache.maximumIncoming(next, 2, 2))
        assertEquals(3, cache.calculations)
        assertThrows(IllegalArgumentException::class.java) { cache.maximumIncoming(next, 2, 1) }
        assertThrows(IndexOutOfBoundsException::class.java) {
            cache.maximumIncoming(intArrayOf(0, 2), 2, 1)
        }
        assertEquals(1, cache.maximumIncoming(next, 2, 2))
        assertEquals(3, cache.calculations)
        // A separate pooled graph/window owns a separate cache even for identical contents.
        val independent = DagrGraphDegreeCache()
        assertEquals(1, independent.maximumIncoming(next.copyOf(), 2, 2))
        assertEquals(1, independent.calculations)
    }
}
