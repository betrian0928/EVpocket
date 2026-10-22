package com.example.handyevent

import android.content.Context
import android.os.Process
import android.os.SystemClock
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Live detection with the trained MOS_S, the network that scored val/mAP 0.295 on PEDRo.
 *
 * This is deliberately a separate engine from [SslaLiteLiveEngine] rather than a replacement
 * for it. The lite path's topology measured mAP 0 and cannot be retrained out of it, but the
 * ingest, thinning and thermal machinery around it is sound and still worth benchmarking, so
 * it stays as its own switch. Running both at once would double the ingest load, so only one
 * should be enabled.
 *
 * Three things about the window are choices, and all three follow from one fact about how the
 * model was trained: MOS_S is not a continuous recurrent model. Its scan primitive takes no
 * initial state and starts each call from zero, so every training sample was a single 40 ms
 * window seen from nothing.
 *
 *  - The window is 40 ms of sensor time, because that is the length the per-pixel delay
 *    feature and the inference-time decimation were calibrated against.
 *  - The state resets at each window. An earlier version carried it across, on the theory
 *    that the memory was the point of the architecture. It is not: carrying state gives the
 *    model more history than it ever saw in training, and there is no evidence that helps.
 *  - Thinning targets events *per window*, not events per second. Those are not the same
 *    thing, and the difference is most of the accuracy. Spreading a budget evenly across
 *    time makes every window sparse; concentrating it makes each window look like the ones
 *    the model was trained on and simply produces fewer of them. Measured on PEDRo, density
 *    is worth about 7x: AP@0.5 runs 0.552 at full density, 0.178 at an eighth, 0.079 at a
 *    sixteenth. Frames per second is the cheaper thing to give up.
 */
class MosLiveEngine(
    private val context: Context,
    val sensorWidth: Int,
    val sensorHeight: Int
) : AutoCloseable {

    private val assets = context.applicationContext.assets
    private val handle: Long
    val weightsInfo: String

    init {
        val packFile = java.io.File(
            context.applicationContext.getExternalFilesDir(null), WEIGHT_FILE
        )
        if (!packFile.isFile) {
            throw IllegalStateException("$WEIGHT_FILE not found in the app's files directory")
        }
        val pack = packFile.readBytes()
        handle = MosNative.create(pack, sensorWidth, sensorHeight)
        // Vulkan device, pipelines and the weight upload all happen on the first window and
        // cost around 400 ms. Paying that here, off the main thread already, means the first
        // frame after the switch is flipped is a frame rather than a stall.
        //
        // The warm-up must be a full-sized window, not a token one: the device buffers are
        // sized to the largest window seen so far, so warming with a handful of events only
        // moves the rebuild to the first real one. The events sit on a few pixels, so this
        // costs allocation and not arithmetic.
        runCatching {
            val warmX = IntArray(MAX_EVENTS_PER_WINDOW) { (it % 16) }
            val warmY = IntArray(MAX_EVENTS_PER_WINDOW) { (it / 16) % 16 }
            val warmT = LongArray(MAX_EVENTS_PER_WINDOW) { it.toLong() }
            val warmP = IntArray(MAX_EVENTS_PER_WINDOW) { if (it % 2 == 0) 1 else -1 }
            MosNative.detect(
                handle, assets, warmX, warmY, warmT, warmP, MAX_EVENTS_PER_WINDOW,
                1.0f, 1, FloatArray(5), LongArray(8)
            )
            MosNative.reset(handle)
        }
        val shape = MosNative.describe(handle)
        weightsInfo = "MOS_S ${shape[1]}x${shape[0]} 裁剪${shape[9]}x${shape[10]} " +
            "(${packFile.length() / 1024} KB)"
    }

    // ── ingest ───────────────────────────────────────────────────────────────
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
    private val windows = AtomicLong()
    private val detectionsTotal = AtomicLong()
    private val gpuNanosTotal = AtomicLong()
    private val windowNanosTotal = AtomicLong()

    @Volatile private var rateWindowStartNs = 0L
    @Volatile private var rateWindowEvents = 0L
    @Volatile private var thinStride = 1
    private var thinPhase = 0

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

    /**
     * How many events this window should hold. Adapts to what the device actually managed on
     * the last window rather than to a guess: the cost tracks active patches, which depends
     * on the scene, so a fixed number is either wasteful or over budget on any given one.
     */
    @Volatile private var targetEventsPerWindow = 3_000
    @Volatile private var lastWindowMs = 0L
    @Volatile private var lastWindowEvents = 0

    private fun thermalScale(): Int = when (thermalStatus) {
        0, 1 -> 1
        2 -> 3
        3 -> 8
        else -> 24
    }

    private fun adaptTarget(windowMs: Long) {
        lastWindowMs = windowMs
        val budget = LATENCY_BUDGET_MS
        val next = when {
            windowMs > budget -> targetEventsPerWindow * 3 / 4
            windowMs < budget * 6 / 10 -> targetEventsPerWindow * 5 / 4
            else -> targetEventsPerWindow
        }
        targetEventsPerWindow =
            next.coerceIn(MIN_EVENTS_PER_WINDOW, MAX_EVENTS_PER_WINDOW / thermalScale())
    }

    fun thermalLabel(): String = when (thermalStatus) {
        0 -> "正常"; 1 -> "轻微"; 2 -> "中度"; 3 -> "严重"; 4 -> "危急"
        else -> "关机保护"
    }

    /**
     * Called on the decode thread. Thinned, never truncated: a per-second budget spent in the
     * first few milliseconds would leave the detector blind for the rest of every second,
     * where a stride keeps whatever fits spread evenly in time. Recording and preview see the
     * full stream regardless.
     */
    fun enqueue(xyp: IntArray, ts: IntArray, count: Int) {
        if (count <= 0 || closed.get()) return
        inputEvents.addAndGet(count.toLong())

        val now = System.nanoTime()
        rateWindowEvents += count
        if (now - rateWindowStartNs >= RATE_WINDOW_NS) {
            val elapsed = (now - rateWindowStartNs).coerceAtLeast(1L)
            val rate = rateWindowEvents * 1_000_000_000L / elapsed
            // Events the sensor will produce in one 40 ms window, thinned down to what this
            // window should hold. Note the target is per window: a rate budget would spread
            // the same events over every window and make all of them sparse.
            val perWindow = rate * WINDOW_SPAN_US / 1_000_000L
            val target = targetEventsPerWindow.toLong().coerceAtLeast(1L)
            thinStride = ((perWindow + target - 1) / target).toInt().coerceIn(1, 4_000_000)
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
        // governor; thinStep keeps the first index non-negative when it does.
        val (firstIndex, nextPhase) = SslaLiteLiveEngine.thinStep(thinPhase, stride, count)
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
    @Volatile var lastError: String? = null
        private set
    @Volatile var latestFrame: AlgorithmFrame? = null
        private set
    @Volatile private var peakScore = 0f

    private val stageX = IntArray(MAX_EVENTS_PER_WINDOW)
    private val stageY = IntArray(MAX_EVENTS_PER_WINDOW)
    private val stageT = LongArray(MAX_EVENTS_PER_WINDOW)
    private val stageP = IntArray(MAX_EVENTS_PER_WINDOW)
    private var staged = 0
    private var windowStartUs = -1L
    private var idlePolls = 0
    /** Sensor time to resume at after a window filled before its span elapsed. */
    private var skipUntilUs = -1L
    private var abandonPacket = false

    /** uint32 sensor microseconds, unwrapped to a monotonic timeline. */
    private var lastRawTs = 0
    private var timestampEpoch = 0L
    private var unwrapStarted = false

    private var heldDetections: List<AlgorithmDetection> = emptyList()
    private var heldSinceNs = 0L
    private val detectionScratch = FloatArray(MAX_DETECTIONS * 5)
    private val phaseScratch = LongArray(8)

    private fun unwrap(raw: Int): Long {
        if (!unwrapStarted) { unwrapStarted = true; lastRawTs = raw }
        val previous = lastRawTs.toLong() and 0xFFFF_FFFFL
        val current = raw.toLong() and 0xFFFF_FFFFL
        if (current < previous && previous - current > 0x8000_0000L) {
            timestampEpoch += 0x1_0000_0000L
        }
        lastRawTs = raw
        return timestampEpoch + current
    }

    private fun flushWindow(force: Boolean = false) {
        if (staged == 0) { windowStartUs = -1L; return }
        // A window with a handful of events costs a whole inference and tells the model
        // nothing -- the field log showed windows of a single event between full ones. Drop
        // it and start again, unless the stream has genuinely stopped, in which case showing
        // something beats freezing on stale boxes.
        if (staged < MIN_EVENTS_TO_INFER && !force) {
            droppedEvents.addAndGet(staged.toLong())
            staged = 0
            if (skipUntilUs <= 0L) windowStartUs = -1L
            return
        }
        lastWindowEvents = staged
        val started = System.nanoTime()
        try {
            val found = MosNative.detect(
                handle, assets, stageX, stageY, stageT, stageP, staged,
                SCORE_THRESHOLD, MAX_DETECTIONS, detectionScratch, phaseScratch
            )
            val detections = ArrayList<AlgorithmDetection>(maxOf(found, 0))
            // The peak the model actually reached anywhere on the grid, not the best box that
            // survived thresholding: with nothing above the line the latter is zero, which
            // reads as a dead model rather than a quiet one.
            val peak = phaseScratch[5] / 1e9f
            for (i in 0 until maxOf(found, 0)) {
                val score = detectionScratch[i * 5]
                val cx = detectionScratch[i * 5 + 1]
                val cy = detectionScratch[i * 5 + 2]
                val w = detectionScratch[i * 5 + 3]
                val h = detectionScratch[i * 5 + 4]
                detections.add(
                    AlgorithmDetection(
                        classId = 0,
                        label = "person",
                        score = score,
                        box = AlgorithmBox(
                            (cx - w / 2f).coerceIn(0f, sensorWidth.toFloat()),
                            (cy - h / 2f).coerceIn(0f, sensorHeight.toFloat()),
                            (cx + w / 2f).coerceIn(0f, sensorWidth.toFloat()),
                            (cy + h / 2f).coerceIn(0f, sensorHeight.toFloat())
                        )
                    )
                )
            }
            peakScore = maxOf(peakScore, peak)
            detectionsTotal.addAndGet(detections.size.toLong())
            gpuNanosTotal.addAndGet(phaseScratch[1])

            // Display persistence, and only that: every window is an independent 40 ms sample
            // seen from zero state, so the model's confidence swings window to window and a
            // box that clears the threshold in one often misses it in the next. Holding the
            // previous boxes briefly stops the overlay flickering. It does not make the
            // detector more certain, and the statistics above count what the model actually
            // produced, not what stays on screen.
            val nowNs = System.nanoTime()
            val shown = if (detections.isNotEmpty()) {
                heldDetections = detections
                heldSinceNs = nowNs
                detections
            } else if (nowNs - heldSinceNs < DETECTION_PERSIST_NS) {
                heldDetections
            } else {
                heldDetections = emptyList()
                emptyList()
            }

            latestFrame = AlgorithmFrame(
                algorithmId = "mos-s",
                streamGeneration = 0L,
                windowStartTimestampUs = windowStartUs.coerceAtLeast(0L),
                windowEndTimestampUs = stageT[staged - 1],
                geometry = SensorGeometry(sensorWidth, sensorHeight),
                detections = shown,
                inferenceMs = phaseScratch[4] / 1_000_000L
            )
        } catch (t: Throwable) {
            val message = t.message ?: t.javaClass.simpleName
            if (message.contains("exceeded its capacity")) {
                // A sparse window that reduced less than the device buffers were sized for.
                // Losing this window and shrinking is the right response: the alternative is
                // sizing every layer for the full window, which pays seven times over for the
                // deepest one on every window in order to survive the rare one.
                targetEventsPerWindow =
                    (targetEventsPerWindow / 2).coerceAtLeast(MIN_EVENTS_PER_WINDOW)
                android.util.Log.i(
                    "MosLive", "window exceeded device capacity, target now $targetEventsPerWindow"
                )
            }
            lastError = message
        } finally {
            val elapsedNs = System.nanoTime() - started
            windowNanosTotal.addAndGet(elapsedNs)
            windows.incrementAndGet()
            adaptTarget(elapsedNs / 1_000_000L)
            staged = 0
            if (skipUntilUs <= 0L) windowStartUs = -1L
            // Whatever arrived while this window was being processed is already stale: the
            // next window should sample the stream as it is now, not replay a backlog. This
            // is what makes the cadence a duty cycle rather than an ever-growing queue.
            while (true) {
                val queued = readyPackets.poll() ?: break
                droppedEvents.addAndGet(queued.count.toLong())
                queued.count = 0
                freePackets.offer(queued)
            }
            abandonPacket = true
        }
    }

    /**
     * One line a second to logcat, tag MosLive.
     *
     * Without it, a field report of "it worked badly" carries no data at all: whether the
     * stream was thinned to nothing, whether the model was responding below the display
     * threshold, whether the phone was throttling, and whether windows were closing at the
     * right cadence are all invisible from the outside and all change the diagnosis.
     */
    private var nextLogNs = 0L

    /**
     * Logs whatever the last [snapshot] produced rather than taking one.
     *
     * snapshot() is a read-modify-write of the previous sample: it advances every baseline
     * and zeroes the peak. Calling it here as well as from the stats task split the deltas
     * between the two, so both readouts under-reported at random -- visible in the field log
     * as accepted rates of 0 while events were plainly flowing.
     */
    private fun logHeartbeat() {
        val now = System.nanoTime()
        if (now < nextLogNs) return
        nextLogNs = now + 1_000_000_000L
        val s = lastStats ?: return
        android.util.Log.i(
            "MosLive",
            "in ${"%.2f".format(s.inputEventsPerSec / 1e6)} MEv/s  " +
                "keep 1/${s.thinStride} -> ${s.eventsPerWindow} ev/win " +
                "(${"%.0f".format(s.acceptedEventsPerSec / 1e3)} kEv/s)  " +
                "win ${s.windowsPerSec}/s ${s.msPerWindow} ms (gpu ${s.gpuMsPerWindow})  " +
                "peak ${"%.3f".format(s.peakScore)}  det ${s.detectionsPerSec}/s  " +
                "temp ${thermalLabel()}" + (s.error?.let { "  err $it" } ?: "")
        )
    }

    private val worker = Thread {
        Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
        while (!closed.get()) {
            logHeartbeat()
            val packet = readyPackets.poll(50, TimeUnit.MILLISECONDS)
            if (packet == null) {
                // A single empty poll is just the gap between packets, not an idle stream.
                // Flushing on it produced a partial window every other time -- the sustained
                // probe showed windows alternating between ~9000 events and 279 -- each of
                // which cost a full inference and published detections from almost no data.
                // Only a stream that has really stopped should close a short window, and then
                // only so the display does not freeze on stale boxes.
                if (++idlePolls >= IDLE_POLLS_BEFORE_FLUSH) {
                    idlePolls = 0
                    try { flushWindow(force = true) } catch (t: Throwable) {
                        lastError = t.message ?: t.javaClass.simpleName
                    }
                }
                continue
            }
            idlePolls = 0
            try {
                for (i in 0 until packet.count) {
                    // A flush drops the queued backlog, which puts a gap in sensor time. The
                    // events still in hand from this packet predate that gap, so carrying
                    // them into the next window would open it in the past and close it the
                    // moment a fresh packet arrived -- the few-hundred-event runts the
                    // sustained probe kept showing. They are as stale as the queue was.
                    if (abandonPacket) { abandonPacket = false; break }
                    val packed = packet.xyp[i]
                    val timestamp = unwrap(packet.ts[i])
                    // Sensor time still inside a window that already filled up: drop rather
                    // than start a new one here. Otherwise a stride that briefly under-thins
                    // produces a full window followed by whatever was left before the 40 ms
                    // boundary -- a runt of a few hundred events that costs a whole inference
                    // and publishes detections from almost nothing.
                    if (skipUntilUs > 0L) {
                        if (timestamp < skipUntilUs) continue
                        skipUntilUs = -1L
                        windowStartUs = timestamp
                    }
                    if (windowStartUs < 0L) windowStartUs = timestamp
                    if (staged == MAX_EVENTS_PER_WINDOW) {
                        skipUntilUs = windowStartUs + WINDOW_SPAN_US
                        flushWindow()
                        continue
                    }
                    if (timestamp - windowStartUs >= WINDOW_SPAN_US) {
                        flushWindow()
                        windowStartUs = timestamp
                    }
                    stageX[staged] = packed ushr 11
                    stageY[staged] = (packed ushr 1) and 0x3FF
                    stageT[staged] = timestamp
                    stageP[staged] = if (packed and 1 != 0) 1 else -1
                    staged++
                }
            } catch (t: Throwable) {
                lastError = t.message ?: t.javaClass.simpleName
            } finally {
                packet.count = 0
                freePackets.offer(packet)
            }
        }
    }.apply { name = "mos-live"; isDaemon = true; start() }

    // ── stats ────────────────────────────────────────────────────────────────
    data class LiveStats(
        val inputEventsPerSec: Long,
        val acceptedEventsPerSec: Long,
        val droppedEventsPerSec: Long,
        val windowsPerSec: Long,
        val msPerWindow: Long,
        val gpuMsPerWindow: Long,
        val detectionsPerSec: Long,
        val peakScore: Float,
        val thinStride: Int,
        /** Events actually fed to the model in one window -- the density the accuracy tracks. */
        val eventsPerWindow: Int,
        val error: String?
    )

    // Anchored at construction, not at zero: rates are deltas over elapsed time, and a zero
    // baseline makes the first reading a division by the time since boot -- which renders as
    // "nothing is happening" on a UI that is showing its very first frame.
    private var lastStatsNs = SystemClock.elapsedRealtimeNanos()
    private var lastInput = 0L
    private var lastAccepted = 0L
    private var lastDropped = 0L
    private var lastWindows = 0L
    private var lastDetections = 0L
    private var lastWindowNanos = 0L
    private var lastGpuNanos = 0L

    /** Synchronised because the worker's heartbeat and the UI both call it; the rate
     *  bookkeeping is a read-modify-write of the previous sample. */
    @Volatile
    private var lastStats: LiveStats? = null

    @Synchronized
    fun snapshot(): LiveStats {
        val now = SystemClock.elapsedRealtimeNanos()
        val elapsed = (now - lastStatsNs).coerceAtLeast(1L)
        lastStatsNs = now
        val input = inputEvents.get(); val accepted = acceptedEvents.get()
        val dropped = droppedEvents.get(); val windowCount = windows.get()
        val detections = detectionsTotal.get()
        val windowNanos = windowNanosTotal.get(); val gpuNanos = gpuNanosTotal.get()
        val deltaWindows = (windowCount - lastWindows).coerceAtLeast(0L)
        val stats = LiveStats(
            inputEventsPerSec = (input - lastInput) * 1_000_000_000L / elapsed,
            acceptedEventsPerSec = (accepted - lastAccepted) * 1_000_000_000L / elapsed,
            droppedEventsPerSec = (dropped - lastDropped) * 1_000_000_000L / elapsed,
            windowsPerSec = deltaWindows * 1_000_000_000L / elapsed,
            msPerWindow = if (deltaWindows > 0)
                (windowNanos - lastWindowNanos) / deltaWindows / 1_000_000L else 0L,
            gpuMsPerWindow = if (deltaWindows > 0)
                (gpuNanos - lastGpuNanos) / deltaWindows / 1_000_000L else 0L,
            detectionsPerSec = (detections - lastDetections) * 1_000_000_000L / elapsed,
            peakScore = peakScore.also { peakScore = 0f },
            thinStride = thinStride,
            eventsPerWindow = lastWindowEvents,
            error = lastError
        )
        lastInput = input; lastAccepted = accepted; lastDropped = dropped
        lastWindows = windowCount; lastDetections = detections
        lastWindowNanos = windowNanos; lastGpuNanos = gpuNanos
        lastStats = stats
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
        runCatching { MosNative.destroy(handle) }
    }

    companion object {
        const val WEIGHT_FILE = "mos_s_pedro.mosw"
        /** The window the model was trained with; see the class doc for why it is not free. */
        private const val WINDOW_SPAN_US = 40_000L
        /**
         * Measured on the device, a window this size costs about 128 ms end to end (51 ms of
         * it on the GPU) -- comfortably inside the latency budget, because cost tracks active
         * patches rather than events and patches saturate. PEDRo's own windows hold about
         * 39k events at full density, so this is close to what the model was trained on and
         * lands near AP@0.5 0.55 on the density curve, against 0.07 where the engine started.
         *
         * Affordable in memory only because the device buffers are bounded per layer by the
         * measured reduction with depth: the flat bound this replaced would have needed
         * 110 MB of product scratch here, against about 28.
         */
        private const val MAX_EVENTS_PER_WINDOW = 32_768
        private const val MIN_EVENTS_PER_WINDOW = 1_500
        /** Below this a window is not worth an inference; see flushWindow. */
        private const val MIN_EVENTS_TO_INFER = 400
        /**
         * What one window is allowed to cost, and therefore -- since the window fills up to
         * that budget -- how accurate the detector is. This knob buys accuracy directly, and
         * the exchange rate is measured, on 400 samples spread across PEDRo val with the
         * project's own decode settings, so these sit on the same scale as the 0.588 it
         * reports for the full split:
         *
         *      events/window   AP@0.5   mAP@.5:.95
         *          38884        0.577      0.278      (full density)
         *          19442        0.495      0.227
         *          12962        0.392      0.168      <- roughly this engine's cap
         *           9722        0.362      0.155
         *           6481        0.262      0.100
         *           4861        0.171      0.065
         *           2431        0.068      0.026
         *
         * A 110 ms budget settles near 3000 events, around AP 0.09. At 250 ms the window
         * reaches the 12288 cap, around 0.39 -- four times the detector for a quarter of the
         * frame rate. A window covers 40 ms of sensor time either way, so what is actually
         * given up is temporal coverage: about one frame in six rather than one in three.
         * For a detector whose whole difficulty is density that is the right side of the
         * trade, and it is the one the measurements argue for rather than a default anyone
         * picked.
         */
        private const val LATENCY_BUDGET_MS = 250L
        private const val RATE_WINDOW_NS = 250_000_000L
        /** 50 ms per poll, so this is a fifth of a second of genuine silence. */
        private const val IDLE_POLLS_BEFORE_FLUSH = 4
        private const val PACKET_CAPACITY = 32_768
        private const val PACKET_POOL_SIZE = 16
        private const val SCORE_THRESHOLD = 0.30f
        /**
         * How long a box stays on screen without being re-detected. Roughly three windows at
         * the rate the engine sustains -- long enough to bridge the confidence dips between
         * independent windows, short enough that a box does not outlive what produced it.
         */
        private const val DETECTION_PERSIST_NS = 400_000_000L
        private const val MAX_DETECTIONS = 16
    }
}
