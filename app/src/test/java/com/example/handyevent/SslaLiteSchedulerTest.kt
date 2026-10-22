package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SslaLiteSchedulerTest {
    @Test
    fun `default geometry is eighty by forty five tiles`() {
        val config = SslaLiteConfig()

        assertEquals(80, config.tilesX)
        assertEquals(45, config.tilesY)
        assertEquals(3_600, config.tileCount)
    }

    @Test
    fun `strict top K is deterministic and unselected dirty tiles stay pending`() {
        val backend = RecordingBackend()
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64,
                sensorHeight = 64,
                tileSize = 16,
                microBatchUs = 100,
                topK = 2
            ),
            backend = backend
        )
        val packed = intArrayOf(
            pack(20, 20), pack(21, 20), pack(22, 20), // tile 5: three events
            pack(2, 2), pack(3, 2),                   // tile 0: two events
            pack(50, 50), pack(51, 50),               // tile 15: two events
            pack(100, 0)                               // invalid boundary trigger
        )

        val results = scheduler.offer(packed, intArrayOf(10, 11, 12, 13, 14, 15, 16, 110), packed.size)

        assertEquals(1, results.size)
        val descriptor = results.single().descriptor
        assertArrayEquals(intArrayOf(5, 0), descriptor.seedTileIndices)
        assertEquals(2, descriptor.seedCount)
        assertTrue(descriptor.activeCount <= descriptor.seedCount * 9)
        // Tile 5 is reached by both selected seed neighborhoods: 3 + 2 source events.
        val tileFiveIndex = descriptor.activeTileIndices.indexOf(5)
        assertTrue(tileFiveIndex >= 0)
        assertEquals(5L, descriptor.sourceEventCounts[tileFiveIndex])
        val featureBase = tileFiveIndex * SslaLiteDispatchDescriptor.FEATURE_COUNT
        assertEquals(kotlin.math.ln(6.0).toFloat(), descriptor.features[featureBase], 1e-6f)
        assertEquals(1.0f, descriptor.features[featureBase + 1], 1e-6f)
        assertEquals(0.28125f, descriptor.features[featureBase + 2], 1e-6f)
        assertEquals(0.23125f, descriptor.features[featureBase + 3], 1e-6f)
        assertEquals(0.4f, descriptor.features[featureBase + 4], 1e-6f)
        assertEquals(0.4f, descriptor.features[featureBase + 5], 1e-6f)
        assertEquals(10L, results.single().oldestSelectedEventTimestampUs)
        assertEquals(5L, results.single().committedSeedEvents)
        assertEquals(1, results.single().pendingDirtyTilesAfter)
        assertEquals(2L, results.single().pendingEventsAfter)

        val metrics = scheduler.metricsSnapshot()
        assertEquals(8L, metrics.inputEvents)
        assertEquals(1L, metrics.invalidCoordinateEvents)
        assertEquals(5L, metrics.committedEvents)
        assertEquals(
            metrics.inputEvents - metrics.invalidCoordinateEvents,
            metrics.committedEvents + metrics.pendingEvents
        )
        assertEquals(2L, metrics.seedTiles)
        assertEquals(1, metrics.pendingDirtyTiles)
        assertEquals(3, metrics.maxBacklogTiles)
        assertEquals(0L, metrics.droppedEvents)
        assertEquals(0L, metrics.droppedBatches)
        val shape = scheduler.dispatchShapeSnapshot()
        assertEquals(1L, shape.observations)
        assertEquals(2, shape.p50SeedTiles)
        assertEquals(2, shape.p95SeedTiles)
        assertEquals(descriptor.activeCount, shape.p95ActiveTiles)
        assertEquals(descriptor.activeCount, shape.maxActiveTiles)
    }

    @Test
    fun `dense dirty removal preserves priority and descriptors remain owned`() {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64,
                sensorHeight = 16,
                tileSize = 16,
                microBatchUs = 100,
                topK = 2
            ),
            backend = RecordingBackend()
        )
        val first = scheduler.offer(
            packedXyp = intArrayOf(
                pack(2, 2), pack(3, 2), pack(4, 2),
                pack(18, 2), pack(19, 2),
                pack(34, 2),
                pack(100, 0)
            ),
            timestampsUs = intArrayOf(10, 11, 12, 13, 14, 15, 100),
            count = 7
        ).single()
        assertArrayEquals(intArrayOf(0, 1), first.descriptor.seedTileIndices)
        assertEquals(1, first.pendingDirtyTilesAfter)
        val firstSeeds = first.descriptor.seedTileIndices.copyOf()
        val firstActive = first.descriptor.activeTileIndices.copyOf()
        val firstFeatures = first.descriptor.features.copyOf()
        val firstCounts = first.descriptor.sourceEventCounts.copyOf()

        val second = scheduler.offer(
            packedXyp = intArrayOf(
                pack(50, 2), pack(51, 2), pack(52, 2), pack(53, 2),
                pack(2, 2), pack(3, 2), pack(4, 2),
                pack(100, 0)
            ),
            timestampsUs = intArrayOf(110, 111, 112, 113, 114, 115, 116, 200),
            count = 8
        ).single()

        assertArrayEquals(intArrayOf(3, 0), second.descriptor.seedTileIndices)
        assertEquals(1, second.pendingDirtyTilesAfter)
        assertTrue(
            second.descriptor.activeTileIndices.let { tiles ->
                (1 until tiles.size).all { tiles[it - 1] < tiles[it] }
            }
        )
        scheduler.reset()
        assertArrayEquals(firstSeeds, first.descriptor.seedTileIndices)
        assertArrayEquals(firstActive, first.descriptor.activeTileIndices)
        assertArrayEquals(firstFeatures, first.descriptor.features, 0f)
        assertArrayEquals(firstCounts, first.descriptor.sourceEventCounts)
    }

    @Test
    fun `partial micro batch crosses offer calls and same tile events merge`() {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 32,
                sensorHeight = 32,
                tileSize = 16,
                microBatchUs = 100,
                topK = 1
            ),
            backend = RecordingBackend()
        )

        assertTrue(
            scheduler.offer(
                intArrayOf(pack(5, 5), pack(6, 7)),
                intArrayOf(10, 20),
                count = 2
            ).isEmpty()
        )
        assertTrue(scheduler.offer(intArrayOf(pack(7, 9)), intArrayOf(30), 1).isEmpty())

        val result = scheduler.offer(intArrayOf(pack(40, 0)), intArrayOf(100), 1).single()

        assertArrayEquals(intArrayOf(0), result.descriptor.seedTileIndices)
        assertEquals(4, result.descriptor.activeCount)
        assertTrue(result.descriptor.sourceEventCounts.all { it == 3L })
        assertEquals(0, result.pendingDirtyTilesAfter)
        assertEquals(0L, result.pendingEventsAfter)
    }

    @Test
    fun `backend failure keeps selected seed dirty for the next deadline`() {
        val backend = RecordingBackend(successes = ArrayDeque(listOf(false, true)))
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 48,
                sensorHeight = 16,
                tileSize = 16,
                microBatchUs = 100,
                topK = 1
            ),
            backend = backend
        )

        val first = scheduler.offer(
            intArrayOf(pack(2, 2), pack(18, 2), pack(60, 0)),
            intArrayOf(10, 20, 100),
            count = 3
        ).single()
        assertTrue(!first.backendResult.success)
        assertEquals(0L, first.committedSeedEvents)
        assertEquals(2, first.pendingDirtyTilesAfter)
        assertEquals(2L, first.pendingEventsAfter)

        val second = scheduler.offer(intArrayOf(pack(60, 0)), intArrayOf(200), 1).single()
        assertTrue(second.backendResult.success)
        assertEquals(1L, second.committedSeedEvents)
        assertEquals(1, second.pendingDirtyTilesAfter)
        assertArrayEquals(intArrayOf(0), backend.descriptors[0].seedTileIndices)
        assertArrayEquals(intArrayOf(0), backend.descriptors[1].seedTileIndices)

        val metrics = scheduler.metricsSnapshot()
        assertEquals(2L, metrics.dispatches)
        assertEquals(1L, metrics.failedDispatches)
        assertEquals(1L, metrics.committedEvents)
        assertEquals(
            metrics.inputEvents - metrics.invalidCoordinateEvents,
            metrics.committedEvents + metrics.pendingEvents
        )
        assertEquals(0L, metrics.droppedEvents)
        assertEquals(0L, metrics.droppedBatches)
    }

    @Test
    fun `crossed empty deadlines service retained debt without dropping it`() {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 48,
                sensorHeight = 16,
                tileSize = 16,
                microBatchUs = 100,
                topK = 1
            ),
            backend = RecordingBackend()
        )

        val results = scheduler.offer(
            packedXyp = intArrayOf(pack(2, 2), pack(18, 2), pack(34, 2), pack(60, 0)),
            timestampsUs = intArrayOf(10, 20, 30, 310),
            count = 4
        )

        assertEquals(3, results.size)
        assertArrayEquals(intArrayOf(0), results[0].descriptor.seedTileIndices)
        assertArrayEquals(intArrayOf(1), results[1].descriptor.seedTileIndices)
        assertArrayEquals(intArrayOf(2), results[2].descriptor.seedTileIndices)
        val metrics = scheduler.metricsSnapshot()
        assertEquals(0, metrics.pendingDirtyTiles)
        assertEquals(0L, metrics.pendingEvents)
        assertTrue(metrics.maxBacklogAgeUs >= 270L)
        assertEquals(0L, metrics.droppedEvents)
    }

    @Test
    fun `end of stream backlog drains only through the explicit API`() {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 32,
                sensorHeight = 16,
                tileSize = 16,
                microBatchUs = 100,
                topK = 1
            ),
            backend = RecordingBackend()
        )
        scheduler.offer(
            intArrayOf(pack(2, 2), pack(18, 2)),
            intArrayOf(10, 20),
            count = 2
        )

        val first = requireNotNull(scheduler.flush())
        assertEquals(1, first.pendingDirtyTilesAfter)
        val drained = scheduler.drainBacklog()

        assertEquals(1, drained.size)
        assertEquals(0, drained.single().pendingDirtyTilesAfter)
        assertEquals(0L, scheduler.metricsSnapshot().pendingEvents)
    }

    @Test
    fun `non wrap timestamp regression fails fast and uint wrap unwraps to long`() {
        val config = SslaLiteConfig(
            sensorWidth = 16,
            sensorHeight = 16,
            tileSize = 16,
            microBatchUs = 1,
            topK = 1
        )
        val scheduler = SslaLiteScheduler(config, RecordingBackend())
        scheduler.offer(intArrayOf(pack(1, 1)), intArrayOf(100), 1)

        try {
            scheduler.offer(intArrayOf(pack(1, 1)), intArrayOf(90), 1)
            fail("Expected a non-wrap timestamp regression to fail")
        } catch (expected: IllegalArgumentException) {
            assertTrue(expected.message!!.contains("regression"))
        }

        val wrappingScheduler = SslaLiteScheduler(config, RecordingBackend())
        wrappingScheduler.offer(intArrayOf(pack(1, 1)), intArrayOf(-1), 1)
        val wrapped = wrappingScheduler.offer(intArrayOf(pack(1, 1)), intArrayOf(0), 1).single()
        assertEquals(0xFFFF_FFFFL, wrapped.descriptor.windowStartUs)
        assertEquals(0x1_0000_0000L, wrapped.descriptor.windowEndUs)
        assertEquals(0xFFFF_FFFFL, wrapped.oldestSelectedEventTimestampUs)
    }

    @Test
    fun `one hop clipping gives four six and nine active tiles`() {
        assertEquals(4, dispatchSingleSeed(tileX = 0, tileY = 0))
        assertEquals(6, dispatchSingleSeed(tileX = 1, tileY = 0))
        assertEquals(9, dispatchSingleSeed(tileX = 1, tileY = 1))
    }

    @Test
    fun `lookup tables preserve partial edge tile geometry`() {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 30,
                sensorHeight = 18,
                tileSize = 16,
                microBatchUs = 100,
                topK = 1
            ),
            backend = RecordingBackend()
        )

        val result = scheduler.offer(
            packedXyp = intArrayOf(
                pack(16, 16),
                pack(29, 17),
                pack(30, 0)
            ),
            timestampsUs = intArrayOf(10, 20, 100),
            count = 3
        ).single()

        assertArrayEquals(intArrayOf(3), result.descriptor.seedTileIndices)
        assertArrayEquals(intArrayOf(0, 1, 2, 3), result.descriptor.activeTileIndices)
        assertTrue(result.descriptor.sourceEventCounts.all { it == 2L })
        for (activeIndex in result.descriptor.activeTileIndices.indices) {
            val featureBase = activeIndex * SslaLiteDispatchDescriptor.FEATURE_COUNT
            assertEquals(0.5f, result.descriptor.features[featureBase + 2], 1e-6f)
            assertEquals(0.5f, result.descriptor.features[featureBase + 3], 1e-6f)
        }
        assertEquals(1L, scheduler.metricsSnapshot().invalidCoordinateEvents)
    }

    @Test
    fun `touched feature scratch does not leak across disjoint dispatches`() {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64,
                sensorHeight = 16,
                tileSize = 16,
                microBatchUs = 100,
                topK = 1
            ),
            backend = RecordingBackend()
        )

        scheduler.offer(
            intArrayOf(pack(1, 1), pack(64, 0)),
            intArrayOf(10, 100),
            count = 2
        ).single()
        val disjoint = scheduler.offer(
            intArrayOf(pack(63, 15, 0), pack(64, 0)),
            intArrayOf(110, 200),
            count = 2
        ).single().descriptor

        assertArrayEquals(intArrayOf(3), disjoint.seedTileIndices)
        assertArrayEquals(intArrayOf(2, 3), disjoint.activeTileIndices)
        assertTrue(disjoint.sourceEventCounts.all { it == 1L })
        for (activeIndex in disjoint.activeTileIndices.indices) {
            val featureBase = activeIndex * SslaLiteDispatchDescriptor.FEATURE_COUNT
            assertEquals(kotlin.math.ln(2.0).toFloat(), disjoint.features[featureBase], 1e-6f)
            assertEquals(-1.0f, disjoint.features[featureBase + 1], 1e-6f)
            assertEquals(31.0f / 32.0f, disjoint.features[featureBase + 2], 1e-6f)
            assertEquals(31.0f / 32.0f, disjoint.features[featureBase + 3], 1e-6f)
        }
    }

    @Test
    fun `latency percentiles and deadline misses use measured host time`() {
        val clock = ArrayDeque(listOf(0L, 1_000L, 10_000L, 12_000L, 20_000L, 24_000L))
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 16,
                sensorHeight = 16,
                tileSize = 16,
                microBatchUs = 10,
                topK = 1,
                deadlineUs = 1
            ),
            backend = RecordingBackend(),
            nanoTime = { clock.removeFirst() }
        )

        scheduler.offer(intArrayOf(pack(1, 1), pack(20, 0)), intArrayOf(0, 10), 2)
        scheduler.offer(intArrayOf(pack(1, 1), pack(20, 0)), intArrayOf(11, 20), 2)
        scheduler.offer(intArrayOf(pack(1, 1), pack(20, 0)), intArrayOf(21, 30), 2)

        val metrics = scheduler.metricsSnapshot()
        assertEquals(2_000L, metrics.p50HostNanos)
        assertEquals(4_000L, metrics.p95HostNanos)
        assertEquals(4_000L, metrics.p99HostNanos)
        assertEquals(2L, metrics.deadlineMisses)
    }

    @Test
    fun `GPU timing metrics count only non null backend samples`() {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 16,
                sensorHeight = 16,
                tileSize = 16,
                microBatchUs = 10,
                topK = 1
            ),
            backend = GpuTimingBackend(listOf(null, 7_000L, null)),
            nanoTime = { 0L }
        )

        scheduler.offer(intArrayOf(pack(1, 1), pack(20, 0)), intArrayOf(0, 10), 2)
        scheduler.offer(intArrayOf(pack(1, 1), pack(20, 0)), intArrayOf(11, 20), 2)
        scheduler.offer(intArrayOf(pack(1, 1), pack(20, 0)), intArrayOf(21, 30), 2)

        val metrics = scheduler.metricsSnapshot()
        assertEquals(3L, metrics.dispatches)
        assertEquals(1L, metrics.gpuTimingSamples)
        assertEquals(7_000L, metrics.totalGpuNanos)
    }

    @Test
    fun `non finite backend output fails the dispatch and preserves debt`() {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 16,
                sensorHeight = 16,
                tileSize = 16,
                microBatchUs = 10,
                topK = 1
            ),
            backend = object : SslaLiteBackend {
                override val name = "non-finite-test"

                override fun execute(
                    descriptor: SslaLiteDispatchDescriptor
                ): SslaLiteBackendResult {
                    val output = FloatArray(
                        descriptor.activeCount * SslaLiteBackendResult.HEAD_OUTPUT_COUNT
                    )
                    output[0] = Float.NaN
                    return SslaLiteBackendResult.success(name, descriptor.activeCount, output)
                }

                override fun reset() = Unit
            }
        )

        val result = scheduler.offer(
            intArrayOf(pack(1, 1), pack(20, 0)),
            intArrayOf(0, 10),
            count = 2
        ).single()

        assertTrue(!result.backendResult.success)
        assertEquals(1L, result.pendingEventsAfter)
        assertEquals(1L, scheduler.metricsSnapshot().failedDispatches)
    }

    private fun dispatchSingleSeed(tileX: Int, tileY: Int): Int {
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 48,
                sensorHeight = 48,
                tileSize = 16,
                microBatchUs = 100,
                topK = 1
            ),
            backend = RecordingBackend()
        )
        val seed = pack(tileX * 16 + 1, tileY * 16 + 1)
        return scheduler.offer(
            intArrayOf(seed, pack(60, 0)),
            intArrayOf(10, 100),
            count = 2
        ).single().descriptor.activeCount
    }

    private class RecordingBackend(
        private val successes: ArrayDeque<Boolean> = ArrayDeque()
    ) : SslaLiteBackend {
        override val name: String = "recording-test"
        val descriptors = mutableListOf<SslaLiteDispatchDescriptor>()

        override fun execute(descriptor: SslaLiteDispatchDescriptor): SslaLiteBackendResult {
            descriptors += descriptor
            val succeeds = if (successes.isEmpty()) true else successes.removeFirst()
            return if (succeeds) {
                SslaLiteBackendResult.success(name, descriptor.activeCount)
            } else {
                SslaLiteBackendResult.failure(name, "injected failure")
            }
        }

        override fun reset() {
            descriptors.clear()
        }
    }

    private class GpuTimingBackend(
        private val timings: List<Long?>
    ) : SslaLiteBackend {
        override val name: String = "gpu-timing-test"
        private var nextTiming = 0

        override fun execute(descriptor: SslaLiteDispatchDescriptor): SslaLiteBackendResult =
            SslaLiteBackendResult.success(
                backendName = name,
                activeTileCount = descriptor.activeCount,
                gpuNanos = timings[nextTiming++]
            )

        override fun reset() {
            nextTiming = 0
        }
    }

    private fun pack(x: Int, y: Int, polarity: Int = 1): Int =
        (x shl 11) or (y shl 1) or (polarity and 1)

    @Test
    fun `event driven trigger fires on dirty tile count not on a period boundary`() {
        val backend = RecordingBackend()
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64,
                sensorHeight = 64,
                tileSize = 16,
                // A period this long would never close a window inside this packet, so any
                // dispatch below can only have come from the dirty-tile trigger.
                microBatchUs = 1_000_000,
                topK = 16,
                asyncTriggerTiles = 3,
                asyncMaxAgeUs = 1_000_000
            ),
            backend = backend
        )
        // Tiles 0, 1, 2 then a fourth event: the third tile arms the trigger, and the
        // window closes before the fourth event is aggregated.
        val packed = intArrayOf(pack(2, 2), pack(18, 2), pack(34, 2), pack(50, 2))

        val results = scheduler.offer(packed, intArrayOf(10, 11, 12, 13), packed.size)

        assertEquals(1, results.size)
        val dispatched = results.single()
        assertArrayEquals(intArrayOf(0, 1, 2), dispatched.descriptor.seedTileIndices.sortedArray())
        assertTrue(dispatched.descriptor.windowEndUs > dispatched.descriptor.windowStartUs)
        // Sampled after the seeds are cleared and before the triggering event is
        // aggregated, so the window closed clean.
        assertEquals(0, dispatched.pendingDirtyTilesAfter)
        // The event that armed the trigger is not in the closed window; it opens the next.
        val tail = scheduler.flush()
        assertArrayEquals(intArrayOf(3), tail!!.descriptor.seedTileIndices)
    }

    @Test
    fun `age backstop fires below the tile threshold so sparse regions cannot starve`() {
        val backend = RecordingBackend()
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64,
                sensorHeight = 64,
                tileSize = 16,
                microBatchUs = 1_000_000,
                topK = 16,
                // 16 tiles exist and only two go dirty, so the count trigger is
                // unreachable: only the age backstop can dispatch here.
                asyncTriggerTiles = 16,
                asyncMaxAgeUs = 50
            ),
            backend = backend
        )
        val packed = intArrayOf(pack(2, 2), pack(18, 2), pack(34, 2))

        val results = scheduler.offer(packed, intArrayOf(10, 11, 100), packed.size)

        assertEquals(1, results.size)
        val descriptor = results.single().descriptor
        assertArrayEquals(intArrayOf(0, 1), descriptor.seedTileIndices.sortedArray())
        // Window closes at the event whose age crossed the backstop, not at a period edge.
        assertEquals(100L, descriptor.windowEndUs)
    }

    @Test
    fun `zero trigger keeps the periodic path and successive async windows are contiguous`() {
        val periodic = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64, sensorHeight = 64, tileSize = 16,
                microBatchUs = 100, topK = 16, asyncTriggerTiles = 0
            ),
            backend = RecordingBackend()
        )
        val packed = intArrayOf(pack(2, 2), pack(18, 2), pack(34, 2))
        val periodicResults = periodic.offer(packed, intArrayOf(10, 11, 210), packed.size)
        assertEquals(1, periodicResults.size)
        // Periodic windows stay period-aligned.
        assertEquals(100L, periodicResults.single().descriptor.windowEndUs -
            periodicResults.single().descriptor.windowStartUs)

        val async = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64, sensorHeight = 64, tileSize = 16,
                microBatchUs = 1_000_000, topK = 16,
                asyncTriggerTiles = 1, asyncMaxAgeUs = 1_000_000
            ),
            backend = RecordingBackend()
        )
        val asyncResults = async.offer(packed, intArrayOf(10, 20, 30), packed.size)
        assertTrue("expected several event-driven dispatches", asyncResults.size >= 2)
        for (index in 1 until asyncResults.size) {
            assertEquals(
                "async windows must tile the timeline without gaps or overlap",
                asyncResults[index - 1].descriptor.windowEndUs,
                asyncResults[index].descriptor.windowStartUs
            )
        }
    }


    private class DeferredRecordingBackend : SslaLiteBackend {
        override val name = "deferred-recording"
        override val supportsDeferredExecution = true
        var pending: SslaLiteDispatchDescriptor? = null
        val submitted = mutableListOf<SslaLiteDispatchDescriptor>()
        override fun beginExecute(descriptor: SslaLiteDispatchDescriptor) {
            check(pending == null) { "double submit without harvest" }
            pending = descriptor
            submitted.add(descriptor)
        }
        override fun finishExecute(): SslaLiteBackendResult {
            val descriptor = checkNotNull(pending) { "finish without submit" }
            pending = null
            return SslaLiteBackendResult.success(name, descriptor.activeCount)
        }
        // Drain and flush intentionally fall back to the synchronous path; mirror the
        // Vulkan backend, whose execute() is begin + finish.
        override fun execute(descriptor: SslaLiteDispatchDescriptor): SslaLiteBackendResult {
            beginExecute(descriptor)
            return finishExecute()
        }
        override fun reset() { pending = null }
    }

    @Test
    fun `deferred backend overlaps one dispatch and conserves events after harvest`() {
        val backend = DeferredRecordingBackend()
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64, sensorHeight = 64, tileSize = 16,
                microBatchUs = 1_000_000, topK = 16,
                asyncTriggerTiles = 1, asyncMaxAgeUs = 1_000_000
            ),
            backend = backend
        )
        val packed = intArrayOf(pack(2, 2), pack(18, 2), pack(34, 2))

        val results = scheduler.offer(packed, intArrayOf(10, 20, 30), packed.size)

        // The trigger is checked as each later event arrives, so three events produce two
        // submissions: the second submission harvests the first, and the second stays in
        // flight. The third event is still pending below the (already-armed) trigger.
        assertEquals(2, backend.submitted.size)
        assertEquals(1, results.size)
        // In flight: the second dispatch's event is neither pending nor committed.
        val midMetrics = scheduler.metricsSnapshot()
        assertEquals(1L, midMetrics.committedEvents)
        assertEquals(1L, midMetrics.pendingEvents)
        assertEquals(
            midMetrics.inputEvents - midMetrics.invalidCoordinateEvents - 1L,
            midMetrics.committedEvents + midMetrics.pendingEvents
        )

        val tail = scheduler.completeInFlight()
        assertEquals(1L, tail!!.committedSeedEvents)
        val metrics = scheduler.metricsSnapshot()
        assertEquals(2L, metrics.committedEvents)
        assertEquals(
            metrics.inputEvents - metrics.invalidCoordinateEvents,
            metrics.committedEvents + metrics.pendingEvents
        )
        assertEquals(2L, metrics.dispatches)
    }

    @Test
    fun `drainBacklog harvests the in-flight dispatch before draining`() {
        val backend = DeferredRecordingBackend()
        val scheduler = SslaLiteScheduler(
            config = SslaLiteConfig(
                sensorWidth = 64, sensorHeight = 64, tileSize = 16,
                microBatchUs = 1_000_000, topK = 16,
                asyncTriggerTiles = 2, asyncMaxAgeUs = 1_000_000
            ),
            backend = backend
        )
        // Two tiles trigger a submission; the third stays pending below the threshold.
        val packed = intArrayOf(pack(2, 2), pack(18, 2), pack(34, 2))
        scheduler.offer(packed, intArrayOf(10, 20, 30), packed.size)
        assertEquals(1, backend.submitted.size)

        val drained = scheduler.drainBacklog()

        // The harvested flight comes first, then the sync drain of the remaining tile.
        assertTrue(drained.size >= 2)
        assertEquals(2L, drained.first().committedSeedEvents)
        val metrics = scheduler.metricsSnapshot()
        assertEquals(0L, metrics.pendingEvents)
        assertEquals(3L, metrics.committedEvents)
    }

}
