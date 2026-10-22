package com.example.handyevent

import android.content.Context
import android.os.Process
import android.os.SystemClock
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Live in-app driver for the SSLA-lite kernel: real decoded events in, event-driven
 * dispatches out, plus a rolling stats view for the settings screen.
 *
 * This is a demonstration of the execution path, not a detector: the kernel runs the full
 * MosAttention-lite layer math but with seed-generated random weights until a trained
 * MOS_S-lite checkpoint exists, so head outputs are meaningless and are not displayed.
 *
 * Threading: [enqueue] runs on the usb-preview decode thread and must never block it — it
 * copies into a fixed pool and drops (counted) when the pool or the ingest budget is
 * exhausted. All scheduler and backend calls happen on the single worker thread.
 */
class SslaLiteLiveEngine(
    private val context: Context,
    val sensorWidth: Int,
    val sensorHeight: Int
) : AutoCloseable {

    // The deployable four-scale topology: the same tile sizes and widths MOS_S-lite is
    // trained at, so trained weights load into exactly this engine.
    private fun stageConfig(scale: Int): SslaLiteConfig {
        val tile = STAGE_TILES[scale]
        val tilesX = 1 + (sensorWidth - 1) / tile
        val tilesY = 1 + (sensorHeight - 1) / tile
        return SslaLiteConfig(
            sensorWidth = sensorWidth,
            sensorHeight = sensorHeight,
            tileSize = tile,
            microBatchUs = MICRO_BATCH_US,
            deadlineUs = MICRO_BATCH_US,
            topK = tilesX * tilesY,
            // The engine owns the window trigger; a threshold of one makes each
            // offerTileAggregates call dispatch everything it delivered.
            asyncTriggerTiles = 1,
            asyncMaxAgeUs = ASYNC_MAX_AGE_US
        )
    }

    private val backends = Array(STAGE_TILES.size) { scale ->
        SslaLiteVulkanBackend(
            context = context.applicationContext,
            config = stageConfig(scale),
            stateChannels = STAGE_HIDDEN[scale],
            layerCount = LAYER_COUNT
        ).apply {
            // Throughput posture: the O(1) checks stay, the full scalar re-scans go. No
            // spin wait in-app — the deferred harvest already hides the fence, and a
            // spinning core is exactly the neighbour the USB read thread must not have.
            setStrictValidation(false)
            setSpinWaitBudgetNs(0L)
            val tile = STAGE_TILES[scale]
            setFrontendGeometry(
                gridX = 1 + (sensorWidth - 1) / tile,
                tilePx = tile,
                sensorWidth = sensorWidth,
                sensorHeight = sensorHeight
            )
        }
    }

    private val schedulers = Array(STAGE_TILES.size) { scale ->
        SslaLiteScheduler(
            config = stageConfig(scale),
            backend = backends[scale],
            strictOutputValidation = false
        )
    }

    // One pass over the events, every coarser scale derived exactly: see the Kotlin
    // pyramid's doc for the reduction identity. The engine runs the native port -- the
    // per-event accumulate loop is the largest CPU term at camera rates, and moving it out
    // of ART is the thermal lever that costs no accuracy. The Kotlin implementation stays
    // as the tested reference; a device test holds the port to bit-identical rows.
    private val referencePyramid = SslaLiteScalePyramid(
        sensorWidth, sensorHeight, baseTileSize = STAGE_TILES[0], scaleCount = STAGE_TILES.size
    )
    private val pyramid = referencePyramid  // grid metadata (tilesX per scale) only
    private val pyramidSink = referencePyramid.sinkFor()
    private val nativePyramid = SslaLiteNativePyramid.create(
        sensorWidth, sensorHeight, STAGE_TILES[0], STAGE_TILES.size
    )
    private val batchRange = LongArray(2)

    val deviceDescription: String get() = backends.last().deviceDescription

    /** What is actually running: the trained pack if one was present, else seed weights. */
    val weightsInfo: String

    init {
        val packFile = java.io.File(
            context.applicationContext.getExternalFilesDir(null),
            SslaLiteWeightPack.FILE_NAME
        )
        weightsInfo = try {
            val pack = SslaLiteWeightPack.tryLoad(packFile)
            if (pack == null) {
                "随机种子权重（未找到 ${SslaLiteWeightPack.FILE_NAME}）"
            } else {
                require(pack.stages.size == STAGE_TILES.size) {
                    "pack has ${pack.stages.size} stages, engine has ${STAGE_TILES.size}"
                }
                // Validate the complete pack before mutating any backend. The previous
                // validate-then-upload loop could leave early stages on trained weights and
                // later stages on seed weights when a later header/count was malformed.
                for (scale in STAGE_TILES.indices) {
                    val stage = pack.stages[scale]
                    require(
                        stage.tileSize == STAGE_TILES[scale] &&
                            stage.hiddenSize == STAGE_HIDDEN[scale] &&
                            stage.layerCount == LAYER_COUNT
                    ) {
                        "stage $scale is tile=${stage.tileSize} h=${stage.hiddenSize} " +
                            "l=${stage.layerCount}; engine expects ${STAGE_TILES[scale]}/" +
                            "${STAGE_HIDDEN[scale]}/$LAYER_COUNT"
                    }
                    require(stage.weights.size == backends[scale].weightCount) {
                        "stage $scale has ${stage.weights.size} weights; backend expects " +
                            backends[scale].weightCount
                    }
                }
                for (scale in STAGE_TILES.indices) {
                    val stage = pack.stages[scale]
                    backends[scale].loadWeights(stage.weights)
                }
                "MOS_S-lite checkpoint（${packFile.length() / 1024} KB）"
            }
        } catch (t: Throwable) {
            // A present-but-invalid checkpoint must fail closed. Continuing after a native
            // upload failure could run a trained/seed-weight mixture and invalidate both
            // accuracy and thermal measurements.
            for (backend in backends) runCatching { backend.close() }
            runCatching { SslaLiteNativePyramid.destroy(nativePyramid) }
            throw IllegalStateException(
                "SSLA-lite 权重包加载失败，推理未启动: " +
                    (t.message ?: t.javaClass.simpleName),
                t
            )
        }
    }

    /**
     * Thermal governor. The 8 MEv/s cap is GPU-capacity math; sustained it costs ~4 CPU
     * cores (decode + aggregation + 4-scale dispatch) and drove a passively-cooled phone
     * to THERMAL_STATUS_SEVERE within minutes of camera attach. Inference is the one load
     * here that may degrade: capture and preview are never touched, so the governor steps
     * the inference ingest cap down as the device heats and back up as it cools.
     */
    @Volatile private var thermalStatus = 0
    private val thermalListener =
        if (android.os.Build.VERSION.SDK_INT >= 29) {
            android.os.PowerManager.OnThermalStatusChangedListener { status ->
                thermalStatus = status
            }
        } else null

    init {
        val listener = thermalListener
        if (android.os.Build.VERSION.SDK_INT >= 29 && listener != null) {
            runCatching {
                val power = context.applicationContext
                    .getSystemService(Context.POWER_SERVICE) as android.os.PowerManager
                thermalStatus = power.currentThermalStatus
                power.addThermalStatusListener(listener)
            }
        }
    }

    private fun thermalCapEventsPerSec(): Long = when (thermalStatus) {
        0, 1 -> MAX_INGEST_EVENTS_PER_SEC          // none / light
        2 -> MAX_INGEST_EVENTS_PER_SEC / 4         // moderate: 2 MEv/s
        3 -> 500_000L                              // severe: back to the demo rate
        else -> 50_000L                            // critical+: effectively paused
    }

    fun thermalLabel(): String = when (thermalStatus) {
        0 -> "正常"; 1 -> "微热"; 2 -> "偏热(限 1/4)"; 3 -> "过热(限 0.5M)"
        else -> "危险(暂停)"
    }

    /** Latest assembled detections, sensor-native coordinates. Read by the preview overlay. */
    @Volatile
    var latestFrame: AlgorithmFrame? = null
        private set

    private val detectionsTotal = AtomicLong()
    /** Highest objectness seen since the last snapshot: visible progress even when the
     *  barely-trained early checkpoints never cross the detection threshold. */
    @Volatile private var maxObjectness = 0f
    private val pendingDetections = ArrayList<AlgorithmDetection>(64)

    // ── ingest ────────────────────────────────────────────────────────────────
    private class Packet {
        val xyp = IntArray(PACKET_CAPACITY)
        val ts = IntArray(PACKET_CAPACITY)
        var count = 0
    }

    private val freePackets = ArrayBlockingQueue<Packet>(PACKET_POOL_SIZE).apply {
        repeat(PACKET_POOL_SIZE) { offer(Packet()) }
    }
    private val readyPackets = ArrayBlockingQueue<Packet>(PACKET_POOL_SIZE)

    private val inputEvents = AtomicLong()
    private val acceptedEvents = AtomicLong()
    private val droppedEvents = AtomicLong()

    /** Wall-clock rate estimation window, maintained by the decode thread only. */
    @Volatile private var rateWindowStartNs = 0L
    @Volatile private var rateWindowEvents = 0L
    /** Keep 1 in [thinStride] events. Recomputed once per second from the measured rate. */
    @Volatile private var thinStride = 1
    /** Bresenham-style accumulator so the kept events spread uniformly across each batch. */
    private var thinPhase = 0

    /**
     * Called on the decode thread. The inference branch is thinned, not truncated: at the
     * camera's typical 50 MEv/s a per-second budget would be exhausted in the first ~10 ms
     * of every second, leaving inference blind for the other 99% — a stride keeps whatever
     * fits the budget uniformly spread in time instead. Thinning also lands the per-pixel
     * event density near the model's training distribution (PEDRo, ~10 ev/px/s), which is a
     * correctness requirement, not just a throughput one. Recording and preview are
     * untouched: this samples only what inference sees.
     */
    fun enqueue(xyp: IntArray, ts: IntArray, count: Int) {
        if (count <= 0 || closed.get()) return
        inputEvents.addAndGet(count.toLong())

        val now = System.nanoTime()
        rateWindowEvents += count
        if (now - rateWindowStartNs >= RATE_WINDOW_NS) {
            val elapsed = (now - rateWindowStartNs).coerceAtLeast(1L)
            val rate = rateWindowEvents * 1_000_000_000L / elapsed
            val cap = thermalCapEventsPerSec()
            thinStride = ((rate + cap - 1) / cap).toInt().coerceIn(1, 1_000_000)
            rateWindowStartNs = now
            rateWindowEvents = 0L
        }

        val stride = thinStride
        var taken = 0
        var packet = freePackets.poll()
        if (packet == null) {
            droppedEvents.addAndGet(count.toLong())
            return
        }
        // The phase carries across batches while the stride can shrink under the thermal
        // governor; a stale phase once produced a negative first index on the decode thread
        // (field report: "Listener crashed: length=300000; index=-2", every batch). The
        // arithmetic lives in thinStep, which the regression tests hold to non-negativity
        // and exact spacing across stride changes.
        val (firstIndex, nextPhase) = thinStep(thinPhase, stride, count)
        thinPhase = nextPhase
        var index = firstIndex
        while (index < count) {
            if (packet!!.count == PACKET_CAPACITY) {
                if (!readyPackets.offer(packet)) {
                    packet.count = 0
                    freePackets.offer(packet)
                    droppedEvents.addAndGet((count - taken).toLong())
                    acceptedEvents.addAndGet(taken.toLong())
                    return
                }
                packet = freePackets.poll()
                if (packet == null) {
                    droppedEvents.addAndGet((count - taken).toLong())
                    acceptedEvents.addAndGet(taken.toLong())
                    return
                }
            }
            packet.xyp[packet.count] = xyp[index]
            packet.ts[packet.count] = ts[index]
            packet.count++
            taken++
            index += stride
        }
        if (packet.count > 0) {
            if (!readyPackets.offer(packet)) {
                droppedEvents.addAndGet(packet.count.toLong())
                taken -= packet.count
                packet.count = 0
                freePackets.offer(packet)
            }
        } else {
            freePackets.offer(packet)
        }
        acceptedEvents.addAndGet(taken.toLong())
        droppedEvents.addAndGet((count - taken).toLong())
    }

    // ── worker ───────────────────────────────────────────────────────────────
    private val closed = AtomicBoolean(false)
    private val dispatches = AtomicLong()
    private val failedDispatches = AtomicLong()
    private val activeTilesTotal = AtomicLong()
    private val gpuNanosTotal = AtomicLong()
    private val hostNanosTotal = AtomicLong()
    private val processedEvents = AtomicLong()

    /** Window bookkeeping; worker thread only. Unwrapping happens in native code. */
    private var windowEvents = 0
    private var windowOldestUs = Long.MAX_VALUE
    private var lastEventUs = 0L

    // ── GPU frontend (fused path) ────────────────────────────────────────────
    // Design B-lite: raw packed events go up once per window and each stage's GPU does its
    // own binning, 3x3 merge, feature build, compaction and indirect-sized layer/head
    // passes. The CPU's per-event term drops to one arraycopy; the pyramid, scheduler and
    // descriptor route stay untouched as the tested reference the parity test compares to.
    private val fusedStaging = IntArray(FUSED_STAGING_CAPACITY)
    private var fusedStagingCount = 0
    private val fusedInFlight = BooleanArray(STAGE_TILES.size)
    private val fusedIds = Array(STAGE_TILES.size) {
        IntArray(backends[it].maxActiveTileBudget)
    }
    private val fusedHeads = Array(STAGE_TILES.size) {
        FloatArray(backends[it].maxActiveTileBudget * SslaLiteBackendResult.HEAD_OUTPUT_COUNT)
    }
    private val fusedStats = LongArray(2)

    /** Worker thread only. Stages the packet's packed events; ts stays CPU-side purely for
     *  the window-span trigger (features carry no time term, so the GPU never needs ts). */
    private fun accumulateFused(packet: Packet) {
        var offset = 0
        while (offset < packet.count) {
            if (fusedStagingCount == fusedStaging.size) flushWindow()
            val take = minOf(packet.count - offset, fusedStaging.size - fusedStagingCount)
            System.arraycopy(packet.xyp, offset, fusedStaging, fusedStagingCount, take)
            fusedStagingCount += take
            offset += take
        }
        // uint32 sensor microseconds; within-window deltas are ms-scale, so the span math
        // masks to 32 bits instead of unwrapping.
        val firstUs = packet.ts[0].toLong() and 0xFFFFFFFFL
        if (windowEvents == 0) windowOldestUs = firstUs
        lastEventUs = packet.ts[packet.count - 1].toLong() and 0xFFFFFFFFL
        windowEvents += packet.count
    }

    private fun flushWindowFused() {
        // Harvest the previous window first: the same deferred pattern as the scheduler
        // path, hiding each fence behind the next window's accumulation.
        harvestFused()
        if (fusedStagingCount > 0) {
            for (scale in backends.indices) {
                try {
                    backends[scale].beginExecuteEvents(fusedStaging, fusedStagingCount)
                    fusedInFlight[scale] = true
                } catch (t: Throwable) {
                    failedDispatches.incrementAndGet()
                    lastError = t.message ?: t.javaClass.simpleName
                }
            }
            processedEvents.addAndGet(fusedStagingCount.toLong())
        }
        publishDetections()
        fusedStagingCount = 0
        windowEvents = 0
        windowOldestUs = Long.MAX_VALUE
    }

    private fun harvestFused() {
        for (scale in backends.indices) {
            if (!fusedInFlight[scale]) continue
            fusedInFlight[scale] = false
            try {
                val active = backends[scale].finishExecuteEvents(
                    fusedIds[scale], fusedHeads[scale], fusedStats
                )
                dispatches.incrementAndGet()
                activeTilesTotal.addAndGet(active.toLong())
                if (fusedStats[0] >= 0L) gpuNanosTotal.addAndGet(fusedStats[0])
                hostNanosTotal.addAndGet(fusedStats[1])
                decodeFusedHeads(scale, active)
            } catch (t: Throwable) {
                failedDispatches.incrementAndGet()
                lastError = t.message ?: t.javaClass.simpleName
            }
        }
    }

    private fun decodeFusedHeads(scale: Int, activeCount: Int) {
        val head = fusedHeads[scale]
        val ids = fusedIds[scale]
        val tileSize = STAGE_TILES[scale]
        val tilesX = pyramid.tilesX[scale]
        for (index in 0 until activeCount) {
            val objectness = head[index * 5]
            if (objectness > maxObjectness) maxObjectness = objectness
            if (objectness < DETECTION_SCORE_THRESHOLD) continue
            pendingDetections.add(
                decodeDetection(
                    ids[index], tilesX, tileSize,
                    head[index * 5 + 1], head[index * 5 + 2],
                    head[index * 5 + 3], head[index * 5 + 4],
                    objectness, sensorWidth, sensorHeight
                )
            )
        }
    }

    private fun flushWindow() {
        if (USE_GPU_FRONTEND) {
            flushWindowFused()
            return
        }
        if (windowEvents == 0) return
        SslaLiteNativePyramid.reduce(nativePyramid)
        for (scale in schedulers.indices) {
            val rows = pyramidSink[scale]
            rows.rowCount = SslaLiteNativePyramid.fetch(
                nativePyramid, scale,
                rows.tileIndices, rows.counts, rows.polaritySums,
                rows.localXSums, rows.localYSums, rows.minTimestampsUs
            )
            if (rows.rowCount <= 0) continue
            val results = schedulers[scale].offerTileAggregates(
                rows.tileIndices, rows.counts, rows.polaritySums,
                rows.localXSums, rows.localYSums, rows.minTimestampsUs,
                rows.rowCount, lastEventUs
            )
            for (result in results) consume(scale, result)
        }
        SslaLiteNativePyramid.resetWindow(nativePyramid)
        publishDetections()
        processedEvents.addAndGet(windowEvents.toLong())
        windowEvents = 0
        windowOldestUs = Long.MAX_VALUE
    }

    private val worker = Thread {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
        while (!closed.get()) {
            val packet = readyPackets.poll(50, TimeUnit.MILLISECONDS)
            if (packet == null) {
                // Stream idle: window ages cannot advance without new events, so flush the
                // partial window and settle anything still in flight.
                try {
                    flushWindow()
                    for (scale in schedulers.indices) {
                        schedulers[scale].completeInFlight()?.let { consume(scale, it) }
                    }
                    publishDetections()
                } catch (t: Throwable) {
                    lastError = t.message ?: t.javaClass.simpleName
                }
                continue
            }
            try {
                if (USE_GPU_FRONTEND) {
                    accumulateFused(packet)
                } else {
                    SslaLiteNativePyramid.accumulate(
                        nativePyramid, packet.xyp, packet.ts, packet.count, batchRange
                    )
                    if (packet.count > 0 && batchRange[0] >= 0L) {
                        if (batchRange[0] < windowOldestUs) windowOldestUs = batchRange[0]
                        lastEventUs = batchRange[1]
                        windowEvents += packet.count
                    }
                }
                val span = if (windowOldestUs == Long.MAX_VALUE) 0L
                else if (USE_GPU_FRONTEND) (lastEventUs - windowOldestUs) and 0xFFFFFFFFL
                else lastEventUs - windowOldestUs
                // Volume alone must not close a window: at high rates that produced 1,600
                // windows/s and the per-dispatch overhead times four scales became a CPU
                // heater. The span floor caps dispatch at ~400 windows/s; the age backstop
                // still bounds latency when the stream is sparse.
                if ((windowEvents >= WINDOW_EVENTS && span >= WINDOW_MIN_SPAN_US) ||
                    span >= ASYNC_MAX_AGE_US
                ) {
                    flushWindow()
                }
            } catch (t: Throwable) {
                lastError = t.message ?: t.javaClass.simpleName
            } finally {
                packet.count = 0
                freePackets.offer(packet)
            }
        }
    }.apply { name = "ssla-live"; isDaemon = true; start() }

    @Volatile var lastError: String? = null
        private set

    private fun consume(scale: Int, result: SslaLiteDispatchResult) {
        dispatches.incrementAndGet()
        if (!result.backendResult.success) {
            failedDispatches.incrementAndGet()
            return
        }
        activeTilesTotal.addAndGet(result.descriptor.activeCount.toLong())
        hostNanosTotal.addAndGet(result.hostNanos)
        result.backendResult.gpuNanos?.let { gpuNanosTotal.addAndGet(it) }

        // Head decode, inverse of train_lite's targets: the positive tile carries centre
        // offsets in tile units and log-scale extents relative to the tile size.
        val head = result.backendResult.headOutputs
        val tiles = result.descriptor.activeTileIndices
        val tileSize = STAGE_TILES[scale]
        val tilesX = pyramid.tilesX[scale]
        for (index in tiles.indices) {
            val objectness = head[index * 5]
            if (objectness > maxObjectness) maxObjectness = objectness
            if (objectness < DETECTION_SCORE_THRESHOLD) continue
            pendingDetections.add(
                decodeDetection(
                    tiles[index], tilesX, tileSize,
                    head[index * 5 + 1], head[index * 5 + 2],
                    head[index * 5 + 3], head[index * 5 + 4],
                    objectness, sensorWidth, sensorHeight
                )
            )
        }
    }

    private fun publishDetections() {
        if (!DETECTIONS_ARE_MEANINGFUL) {
            // The four-scale lite topology cannot localise, so its boxes must not reach the
            // overlay: drawing them would present a measured mAP of 0 as if it were output.
            // Everything upstream -- thinning, the thermal governor, the GPU frontend, the
            // Vulkan kernel -- still runs, which is the point of keeping this path alive.
            pendingDetections.clear()
            latestFrame = latestFrame?.takeIf { it.detections.isEmpty() } ?: emptyFrame()
            return
        }
        if (pendingDetections.isEmpty()) {
            latestFrame = latestFrame?.takeIf { it.detections.isEmpty() }
                ?: emptyFrame()
            return
        }
        val kept = nonMaxSuppress(pendingDetections)
        pendingDetections.clear()
        detectionsTotal.addAndGet(kept.size.toLong())
        latestFrame = AlgorithmFrame(
            algorithmId = "ssla-lite",
            streamGeneration = 0L,
            windowStartTimestampUs = windowOldestUs.takeIf { it != Long.MAX_VALUE } ?: lastEventUs,
            windowEndTimestampUs = lastEventUs,
            geometry = SensorGeometry(sensorWidth, sensorHeight),
            detections = kept,
            inferenceMs = 0L
        )
    }

    private fun emptyFrame() = AlgorithmFrame(
        algorithmId = "ssla-lite",
        streamGeneration = 0L,
        windowStartTimestampUs = lastEventUs,
        windowEndTimestampUs = lastEventUs,
        geometry = SensorGeometry(sensorWidth, sensorHeight),
        detections = emptyList(),
        inferenceMs = 0L
    )

    // ── synthetic self-test (no camera needed) ───────────────────────────────
    private val selfTestRunning = AtomicBoolean(false)
    val isSelfTestRunning: Boolean get() = selfTestRunning.get()

    /** Feeds deterministic synthetic events at [rateEventsPerSecond] for [seconds]. */
    fun startSelfTest(rateEventsPerSecond: Int = 225_000, seconds: Int = 10) {
        if (!selfTestRunning.compareAndSet(false, true)) return
        Thread {
            try {
                val xyp = IntArray(SELF_TEST_BATCH)
                val ts = IntArray(SELF_TEST_BATCH)
                var lcg = 0x5DEECE66DL
                var sensorTimeUs = 0L
                val batchIntervalNs = SELF_TEST_BATCH * 1_000_000_000L / rateEventsPerSecond
                val endNs = System.nanoTime() + seconds * 1_000_000_000L
                var nextNs = System.nanoTime()
                while (System.nanoTime() < endNs && !closed.get()) {
                    for (i in 0 until SELF_TEST_BATCH) {
                        lcg = lcg * 6364136223846793005L + 1442695040888963407L
                        val x = ((lcg ushr 20) % sensorWidth).toInt()
                        val y = ((lcg ushr 40) % sensorHeight).toInt()
                        xyp[i] = (x shl 11) or (y shl 1) or ((lcg ushr 60) and 1L).toInt()
                        sensorTimeUs += 1_000_000L / rateEventsPerSecond
                        ts[i] = sensorTimeUs.toInt()
                    }
                    enqueue(xyp, ts, SELF_TEST_BATCH)
                    nextNs += batchIntervalNs
                    val sleepNs = nextNs - System.nanoTime()
                    if (sleepNs > 0) {
                        Thread.sleep(sleepNs / 1_000_000L, (sleepNs % 1_000_000L).toInt())
                    }
                }
            } finally {
                selfTestRunning.set(false)
            }
        }.apply { name = "ssla-selftest"; isDaemon = true; start() }
    }

    // ── stats ────────────────────────────────────────────────────────────────
    data class LiveStats(
        val inputEventsPerSec: Long,
        val acceptedEventsPerSec: Long,
        val droppedEventsPerSec: Long,
        val dispatchesPerSec: Long,
        val avgActiveTiles: Long,
        val gpuMicrosPerDispatch: Long,
        val hostMicrosPerDispatch: Long,
        val pendingEvents: Long,
        val failedDispatches: Long,
        val detectionsPerSec: Long,
        val maxObjectness: Float,
        val error: String?
    )

    private var lastStatsNs = 0L
    private var lastInput = 0L
    private var lastAccepted = 0L
    private var lastDropped = 0L
    private var lastDispatches = 0L
    private var lastActive = 0L
    private var lastGpu = 0L
    private var lastHost = 0L
    private var lastDetections = 0L

    /** Rolling stats since the previous call. Call from one thread (the UI updater). */
    fun snapshot(): LiveStats {
        val now = SystemClock.elapsedRealtimeNanos()
        val elapsed = (now - lastStatsNs).coerceAtLeast(1L)
        lastStatsNs = now
        val input = inputEvents.get(); val accepted = acceptedEvents.get()
        val dropped = droppedEvents.get(); val disp = dispatches.get()
        val active = activeTilesTotal.get(); val gpu = gpuNanosTotal.get()
        val host = hostNanosTotal.get()
        val dDisp = (disp - lastDispatches).coerceAtLeast(0L)
        val stats = LiveStats(
            inputEventsPerSec = (input - lastInput) * 1_000_000_000L / elapsed,
            acceptedEventsPerSec = (accepted - lastAccepted) * 1_000_000_000L / elapsed,
            droppedEventsPerSec = (dropped - lastDropped) * 1_000_000_000L / elapsed,
            dispatchesPerSec = dDisp * 1_000_000_000L / elapsed,
            avgActiveTiles = if (dDisp > 0) (active - lastActive) / dDisp else 0L,
            gpuMicrosPerDispatch = if (dDisp > 0) (gpu - lastGpu) / dDisp / 1_000L else 0L,
            hostMicrosPerDispatch = if (dDisp > 0) (host - lastHost) / dDisp / 1_000L else 0L,
            pendingEvents = schedulers.sumOf { it.pendingEventsSnapshot() },
            failedDispatches = failedDispatches.get(),
            detectionsPerSec = (detectionsTotal.get() - lastDetections) * 1_000_000_000L / elapsed,
            maxObjectness = maxObjectness.also { maxObjectness = 0f },
            error = lastError
        )
        lastInput = input; lastAccepted = accepted; lastDropped = dropped
        lastDispatches = disp; lastActive = active; lastGpu = gpu; lastHost = host
        lastDetections = detectionsTotal.get()
        return stats
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        worker.join(2_000)
        val listener = thermalListener
        if (android.os.Build.VERSION.SDK_INT >= 29 && listener != null) {
            runCatching {
                val power = context.applicationContext
                    .getSystemService(Context.POWER_SERVICE) as android.os.PowerManager
                power.removeThermalStatusListener(listener)
            }
        }
        for (scheduler in schedulers) runCatching { scheduler.completeInFlight() }
        runCatching { harvestFused() }
        for (backend in backends) runCatching { backend.close() }
        runCatching { SslaLiteNativePyramid.destroy(nativePyramid) }
    }

    companion object {
        /**
         * MOS_S-lite scored mAP 0 on PEDRo val, and not for want of training. Every operation
         * in the layer is per tile -- the tile axis is a pure batch axis -- so the only
         * spatial context anywhere in the network is the single 3x3 merge applied to the
         * input features. That caps the receptive field at 3 x 32 = 96 px while the objects
         * are 94 x 155 px, so no stage ever sees a whole target. Measured consequences: box
         * regression is a constant predictor (correlation with the target -0.06 / +0.11 /
         * +0.01 / -0.14), a perfect tile oracle would still reach IoU 0.5 on only 8.7% of
         * boxes, and discrimination stopped improving after epoch 0 (AUC 0.797 -> 0.816 ->
         * 0.807 over thirteen epochs). Retraining cannot fix a receptive field.
         *
         * The engine stays as the harness for the kernel, thermal and ingest work; its
         * detections do not reach the overlay. Detection now goes through the trained MOS_S
         * (val/mAP 0.295) in MosNative.
         */
        private const val DETECTIONS_ARE_MEANINGFUL = false

        // The four-scale lite topology. Superseded for detection; see above.
        val STAGE_TILES = intArrayOf(4, 8, 16, 32)
        val STAGE_HIDDEN = intArrayOf(12, 24, 48, 96)
        const val LAYER_COUNT = 2
        const val ASYNC_MAX_AGE_US = 5_000L
        const val MICRO_BATCH_US = 5_000L
        /** Close the aggregation window after this many kept events (age backstop apart). */
        private const val WINDOW_EVENTS = 5_000
        /** Dispatch-rate floor: no window closes faster than this much sensor time. */
        private const val WINDOW_MIN_SPAN_US = 2_500L
        /** GPU frontend switch. The CPU pyramid+scheduler route stays in the binary as the
         *  parity reference; flipping this false restores it wholesale. */
        private const val USE_GPU_FRONTEND = true
        /** Matches the native kMaxEventsPerWindow upload buffer. */
        private const val FUSED_STAGING_CAPACITY = 65_536
        private const val PACKET_CAPACITY = 32_768
        private const val PACKET_POOL_SIZE = 32
        /**
         * Ingest cap for the four-scale engine. With the multi-tile slot path the measured
         * GPU-limited capacity is p50 5.4 / p95 12.7 MEv/s on real PEDRo windows; 8M sits
         * between them, and host-side aggregation (~0.17 us/event, single shared pass)
         * costs ~1.4 cores there. At the camera envelope (50 MEv/s typical, 150 MEv/s
         * shake peaks) the thinning stride is 7-19, and the thinned density brackets the
         * model's training distribution.
         */
        private const val MAX_INGEST_EVENTS_PER_SEC = 8_000_000L
        /**
         * Stride adaptation window. The camera envelope is ~50 MEv/s typical with 150 MEv/s
         * bursts under violent shake (measured: 292.4 MB/s instantaneous in the 08-17 RAW
         * analysis, ~146 MEv/s at burst-vectorised EVT3 framing). A stale stride during a
         * 50 -> 150 step overshoots the budget by rate_delta x window; at 250 ms that is at
         * most ~0.125M extra events against a 1M-event packet pool, so bursts are absorbed
         * without drops instead of relying on the pool's mercy for a full second.
         */
        private const val RATE_WINDOW_NS = 250_000_000L
        private const val SELF_TEST_BATCH = 1_125

        private fun tileCountFor(width: Int, height: Int) = width * height

        /** Pure form of the thinning arithmetic, exposed so the stride-shrink regression
         *  is testable without a Context: returns (firstIndex, nextPhase). */
        fun thinStep(phase: Int, stride: Int, count: Int): Pair<Int, Int> {
            if (stride <= 1) return 0 to 0
            val reduced = phase % stride
            return ((stride - reduced) % stride) to ((reduced + count) % stride)
        }

        fun packedX(packed: Int) = packed ushr 11
        fun packedY(packed: Int) = (packed ushr 1) and 0x3FF

        // 0.5 rather than 0.35: an early-epoch model scores everything high, and the
        // overlay drowning in boxes reads as a malfunction rather than as low precision.
        const val DETECTION_SCORE_THRESHOLD = 0.5f
        private const val NMS_IOU = 0.45f
        private const val MAX_DETECTIONS = 8
        /** log-extent guard: exp(6) * 32 px is already far beyond any sensible box. */
        private const val LOG_EXTENT_CLAMP = 6f

        fun decodeDetection(
            tileIndex: Int,
            tilesX: Int,
            tileSize: Int,
            tx: Float,
            ty: Float,
            logW: Float,
            logH: Float,
            score: Float,
            sensorWidth: Int,
            sensorHeight: Int
        ): AlgorithmDetection {
            val centreX = ((tileIndex % tilesX) + 0.5f + tx) * tileSize
            val centreY = ((tileIndex / tilesX) + 0.5f + ty) * tileSize
            val width = kotlin.math.exp(logW.coerceIn(-LOG_EXTENT_CLAMP, LOG_EXTENT_CLAMP)) * tileSize
            val height = kotlin.math.exp(logH.coerceIn(-LOG_EXTENT_CLAMP, LOG_EXTENT_CLAMP)) * tileSize
            return AlgorithmDetection(
                classId = 0,
                label = "person",
                score = score,
                box = AlgorithmBox(
                    (centreX - width / 2f).coerceIn(0f, sensorWidth.toFloat()),
                    (centreY - height / 2f).coerceIn(0f, sensorHeight.toFloat()),
                    (centreX + width / 2f).coerceIn(0f, sensorWidth.toFloat()),
                    (centreY + height / 2f).coerceIn(0f, sensorHeight.toFloat())
                )
            )
        }

        fun nonMaxSuppress(candidates: List<AlgorithmDetection>): List<AlgorithmDetection> {
            val sorted = candidates.sortedByDescending { it.score }
            val kept = ArrayList<AlgorithmDetection>(minOf(sorted.size, MAX_DETECTIONS))
            for (candidate in sorted) {
                if (kept.size >= MAX_DETECTIONS) break
                if (kept.none { iou(it.box, candidate.box) > NMS_IOU }) kept.add(candidate)
            }
            return kept
        }

        private fun iou(a: AlgorithmBox, b: AlgorithmBox): Float {
            val ix = maxOf(0f, minOf(a.x2, b.x2) - maxOf(a.x1, b.x1))
            val iy = maxOf(0f, minOf(a.y2, b.y2) - maxOf(a.y1, b.y1))
            val inter = ix * iy
            val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
            return if (union <= 0f) 0f else inter / union
        }
    }
}
