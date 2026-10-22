package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EventTimelineQueueTest {
    @Test fun `stale discard preserves boundary and future samples across ring wrap`() {
        val queue = EventTimelineQueue(8)
        queue.offerBatch(IntArray(8) { it }, IntArray(8) { it * 10 }, 0, 8)
        assertEquals(5, queue.discardBefore(50))
        queue.offerBatch(IntArray(5) { it + 8 }, IntArray(5) { (it + 8) * 10 }, 0, 5)
        assertEquals(3, queue.discardBefore(80))
        val seen = mutableListOf<Int>()
        queue.drainUntil(100) { packed, _ -> seen += packed }
        assertEquals(listOf(8, 9, 10), seen)
        assertEquals(2, queue.depth())
        assertEquals(8L, queue.staleDiscardCount())
        assertEquals(0L, queue.overflowCount())
        queue.drainUntil(200) { packed, _ -> seen += packed }
        assertEquals(listOf(8, 9, 10, 11, 12), seen)
    }

    @Test fun `discarding all stale entries frees capacity without inventing consumed pixels`() {
        val queue = EventTimelineQueue(4)
        queue.offerBatch(intArrayOf(1, 2, 3, 4), intArrayOf(10, 20, 30, 40), 0, 4)
        assertEquals(0, queue.discardBefore(10))
        assertEquals(4, queue.discardBefore(41))
        assertEquals(0, queue.discardBefore(100))
        assertEquals(100, queue.safePresentationTimestamp(100))
        assertEquals(1, queue.offerBatch(intArrayOf(9), intArrayOf(200), 0, 1))
        val seen = mutableListOf<Int>()
        queue.drainUntil(200) { packed, _ -> seen += packed }
        assertEquals(listOf(9), seen)
        queue.clear()
        assertEquals(0L, queue.staleDiscardCount())
    }

    @Test
    fun `drain stops before future timestamp`() {
        val queue = EventTimelineQueue(8)
        queue.offerBatch(
            intArrayOf(10, 20, 30, 40),
            intArrayOf(100, 110, 120, 130),
            0,
            4
        )

        val seen = mutableListOf<Int>()
        assertEquals(2, queue.drainUntil(115) { packed, _ -> seen += packed })
        assertEquals(listOf(10, 20), seen)
        assertEquals(2, queue.depth())
        assertEquals(2, queue.drainUntil(200) { packed, _ -> seen += packed })
        assertEquals(listOf(10, 20, 30, 40), seen)
    }

    @Test
    fun `wrap preserves order`() {
        val queue = EventTimelineQueue(4)
        queue.offerBatch(intArrayOf(1, 2, 3), intArrayOf(1, 2, 3), 0, 3)
        queue.drainUntil(2) { _, _ -> }
        queue.offerBatch(intArrayOf(4, 5, 6), intArrayOf(4, 5, 6), 0, 3)

        val seen = mutableListOf<Int>()
        queue.drainUntil(10) { packed, _ -> seen += packed }
        assertEquals(listOf(3, 4, 5, 6), seen)
        assertEquals(0L, queue.overflowCount())
    }

    @Test
    fun `overflow is explicit instead of overwriting unread events`() {
        val queue = EventTimelineQueue(4)
        val accepted = queue.offerBatch(
            intArrayOf(1, 2, 3, 4, 5),
            intArrayOf(1, 2, 3, 4, 5),
            0,
            5
        )

        assertEquals(4, accepted)
        assertEquals(4, queue.depth())
        assertTrue(queue.overflowCount() == 1L)
    }

    @Test
    fun `sampled offer preserves time coverage and newest event`() {
        val queue = EventTimelineQueue(8)
        val accepted = queue.offerSampledBatch(
            intArrayOf(1, 2, 3, 4, 5, 6, 7, 8),
            intArrayOf(10, 20, 30, 40, 50, 60, 70, 80),
            0, 8, 2
        )

        val seen = mutableListOf<Int>()
        queue.drainUntil(100) { packed, _ -> seen += packed }
        assertEquals(2, accepted)
        assertEquals(listOf(4, 8), seen)
        assertEquals(80, queue.lastAcceptedTimestamp())
        assertEquals(0L, queue.overflowCount())
    }

    @Test
    fun `presentation is clamped while due backlog remains`() {
        val queue = EventTimelineQueue(8)
        queue.offerBatch(
            intArrayOf(1, 2, 3, 4),
            intArrayOf(100, 110, 120, 130),
            0, 4
        )

        queue.drainUntil(200, maxItems = 2) { _, _ -> }
        assertEquals(110, queue.safePresentationTimestamp(200))
        queue.drainUntil(200, maxItems = 2) { _, _ -> }
        assertEquals(200, queue.safePresentationTimestamp(200))
    }
}
