package com.example.handyevent

import java.io.File
import java.io.RandomAccessFile
import java.util.concurrent.locks.LockSupport

/**
 * Replays an EVT3 RAW file into an [EventRenderer], now seekable and layer-aware.
 *
 * Every presented slice goes through, in order: the assignment pass ([LayerAssigner], one layer
 * id per event, shared with the [SliceTap]) and its visibility compaction (when [layersApplied];
 * this is the A/B switch between the original stream and the edited one), the optional MLPF
 * research path, the [ActivityMap] that the editor's tap-to-select reads, the renderer, and an
 * optional [sliceSink] for a detector. The RAW file is only ever read.
 *
 * Seeking uses [Evt3TimeIndex]: a job resumes the decoder at the indexed state just before its
 * target, replays a short pre-roll without pacing so the first frame is already an accumulation
 * frame (preceded, when the layer set has a stateful rule, by a warm-up that only feeds the
 * assigner's surface), then either paces normally (play) or stops at the target (show one frame
 * / step).
 * Control methods are called from the UI thread; listener callbacks arrive on the playback
 * thread.
 */
class PlaybackEngine(
    private val file: File,
    private val renderer: EventPresenter,
    private val listener: Listener,
    /** Optional ordered, synchronous research path; it never uses the latest-wins queue. */
    private val mlpfDenoiser: MlpfEventDenoiser? = null,
    /** Sensor size of the recording (its `% geometry` header line); the camera's when it has none. */
    private val geometry: SensorGeometry = SensorGeometry(SensorDefaults.CAM_W, SensorDefaults.CAM_H)
) {
    interface Listener {
        /** Event-time position of the last presented slice (absolute decoder µs). */
        fun onPosition(timestampUs: Long)
        /** The paced playback reached the end of the file. */
        fun onFinished()
        fun onMlpfMetrics(metrics: MlpfDenoiserMetrics) {}
    }

    /**
     * Sees every ORIGINAL slice before the layer predicate touches it, plus the segment
     * boundaries a seek creates. All calls arrive on the playback thread.
     */
    interface SliceTap {
        /** A new segment begins; [anchorUs] is its first presented time, or `Long.MIN_VALUE` when unknown. */
        fun onSegmentStart(anchorUs: Long)
        /** [layerIds] holds, at the same indices, the layer the assignment pass gave each event. */
        fun onSlice(xyp: IntArray, ts: IntArray, layerIds: IntArray, offset: Int, count: Int, layers: LayerSet)
        /** [flush] is false when the segment was interrupted; [complete] says whether its last window was filled. */
        fun onSegmentEnd(flush: Boolean, complete: Boolean)
    }

    companion object {
        /** Small timestamp windows keep file IO chunk size out of visual pacing. */
        private const val RAW_READ_BYTES = 16 * 1024
        /** Index spans (about 20 ms of recording each) decoding ahead on the common pool. */
        private const val DECODE_LOOKAHEAD = 4
        private const val PLAYBACK_SLICE_US = 4_000L
        private const val MAX_EVENTS_PER_SLICE = 20_000
        private const val PROGRESS_INTERVAL_NS = 100_000_000L
        private const val MAX_PARK_NS = 4_000_000L
        /** Covers the renderer's two-period accumulation window so a sought frame is not blank. */
        const val FRAME_PREROLL_US = 40_000L
        private const val TAG = "PlaybackEngine"
    }

    private class Job(
        /** First event time to present at pace; negative = from the start of the file. */
        val startUs: Long,
        /** Present up to (excluding) this time, then stop without reporting "finished". */
        val stopAtUs: Long,
        val paced: Boolean
    ) {
        /** Set once a slice past the pre-roll has been presented (only then does the job move [positionUs]). */
        @Volatile var pastPreroll = false
        /**
         * Set once the job's end was handled: a window-delayed set's last window judged and presented. A job stopped
         * while it waited on the decoder ends by an exception and skips that; with windows still buffered, its last
         * window or two before [positionUs] are then missing from the activity map (nothing is missing without any).
         */
        @Volatile var flushed = false
    }

    @Volatile var speed: Float = 1.0f
        set(value) {
            field = value.coerceIn(0.1f, 8f)
            renderer.timelineRate = field
        }

    private val mlpfModeLock = Any()
    @Volatile var mlpfMode: MlpfPlaybackMode =
        if (mlpfDenoiser == null) MlpfPlaybackMode.BYPASS else MlpfPlaybackMode.SHADOW
        set(value) = synchronized(mlpfModeLock) {
            if (field != value) {
                // A mode boundary is also a benchmark boundary: never mix counters or
                // persistent causal state from a previous treatment.
                mlpfDenoiser?.reset()
                field = value
            }
        }

    /** Seek index; playback is sequential-only until it is set. */
    @Volatile var index: Evt3TimeIndex? = null
        set(value) {
            field = value
            if (value != null && firstEventUs < 0) firstEventUs = value.firstEventUs
        }

    /**
     * With an index, decode its spans ahead on the common pool ([Evt3ParallelDecoder]) instead of
     * the sequential 16 KB blocks; the events are the same token for token, the playback thread
     * only stops waiting on the decoder. Off: the sequential loop, for comparison on a device.
     */
    @Volatile var parallelDecode: Boolean = true

    /** Immutable snapshot replaced by the editor; read once per slice on the playback thread. */
    @Volatile var layers: LayerSet = LayerSet(baseEventTsUs = 0L)

    /**
     * Every event's MLPF logit for this file ([MlpfLogitCache]), or null. Read once per job and used together with
     * the [index]: each decoded span's logits are read off it and handed to the assigner, whose MLPF noise rules then
     * compare them instead of running the network (the same verdicts; what lets a dense recording with a noise layer
     * play in real time). The caller sets a cache that [MlpfLogitCache.open] verified against this file, its index
     * and its geometry, keeps it open while it is set, and restarts the job ([refreshFrame], or a seek while playing)
     * for a change to take effect.
     */
    @Volatile var mlpfCache: MlpfLogitCache? = null

    /**
     * Judge ahead of the playback thread (2026-12-11): with the [index] and [parallelDecode], every decoded span passes
     * through an [AheadStage] on the common pool before the playback thread takes it. The stage reads the span's MLPF
     * logits off the [mlpfCache], or without one computes them ([MlpfLogitPass]) when the job's layer set has an
     * enabled MLPF noise rule, and judges the whole span's layer ids with the snapshot current at the time when no
     * enabled rule needs state the stream carries (a BAF noise rule, a motion field). The playback thread then only
     * presents; a slice whose span was judged with another snapshot (an edit while playing), or met while the playback
     * thread's assigner holds a noise surface (one it inherited through a rebuild), is judged on the spot.
     * The same ids either way: the logit is a function of the stream alone and the stage skips and warms up over
     * exactly the events the playback loop does, and a stateless rule's verdict is the event's own. Read once per job.
     * Off: the assigner computes the verdicts slice by slice on the playback thread, as before.
     */
    @Volatile var judgeAhead: Boolean = true

    /** Assignment pass for the current snapshot; playback thread only, rebuilt when [layers] changes. */
    private var assigner = LayerAssigner(layers, geometry.width, geometry.height)
    /**
     * Layer ids for the slice being presented, indexed like the decoder's arrays. The parallel
     * decoder hands over whole spans (a dense 20 ms span of s4 is several hundred thousand
     * events), so this grows to the span: a fixed 150k array overflowed on the first seek on the
     * phone (2026-11-09) and silently ended the playback thread.
     */
    private var idsBuf = IntArray(150_000)

    /** A/B switch: true presents the layered (edited) stream, false the original. */
    @Volatile var layersApplied: Boolean = true

    /**
     * How far before a seek target the presentation starts ([FRAME_PREROLL_US] on the phone, whose renderer
     * accumulates at most two display periods). The desktop raises it when its window or time surface reaches
     * further back, so a still frame holds every event of its window. Read once per job.
     */
    @Volatile var framePrerollUs: Long = FRAME_PREROLL_US
        set(value) {
            field = value.coerceAtLeast(0L)
        }

    /** Counters for the current segment (since the last seek). */
    val layerStats = LayerFilterStats()

    /**
     * Wall time (ns) the current job's playback thread has waited for its next decoded span (with [judgeAhead], for the
     * span's logits too); with [spanWaitCount] waits. What a benchmark reads to tell a decode-bound job from one whose
     * own thread is the limit ([PlaybackBench]).
     */
    @Volatile var spanWaitNs: Long = 0L
        private set
    @Volatile var spanWaitCount: Long = 0L
        private set

    /** Events of the current job presented with the ids an [AheadStage] judged ([judgeAhead]); the rest were judged on the spot. */
    @Volatile var judgedAheadEvents: Long = 0L
        private set

    /** Per-pixel last event time of the presented stream; read only while paused. */
    val activity = ActivityMap(geometry.width, geometry.height)

    /** Receives every presented slice `(xyp, ts, offset, count)` on the playback thread. */
    @Volatile var sliceSink: ((IntArray, IntArray, Int, Int) -> Unit)? = null

    /** Paired detector A/B or any consumer that needs the original stream and segment boundaries. */
    @Volatile var sliceTap: SliceTap? = null

    /** Last presented event time, or -1 before anything was presented. */
    @Volatile var positionUs: Long = -1L
        private set

    /** Timestamp of the recording's first event once known (index or first decoded slice). */
    @Volatile var firstEventUs: Long = -1L
        private set

    /** True between [play] and the next pause / end of file. */
    @Volatile var isPlaying: Boolean = false
        private set

    /**
     * The job whose thread may present and report (2026-11-28). A stopped job's thread can outlive [stopThread]'s
     * one-second join when it is stalled (a busy pool, a slow presenter); with the single "running" flag this used to
     * be, it then saw the next job's "running" and went on presenting its own frame into the new one, and reported it.
     * Now it stops at its next check, and once a newer job has started it writes nothing more: no events, position,
     * report or "finished".
     */
    @Volatile private var currentJob: Job? = null
    /**
     * The job started last, set before the previous one is stopped and never cleared: a job that is not it has been
     * replaced and leaves everything to it (even while [stopThread] has cleared [currentJob] to stop the old thread).
     */
    @Volatile private var latestJob: Job? = null
    @Volatile private var thread: Thread? = null
    /** Old job threads that outlived [stopThread]'s join; a new job's thread waits for them before it starts. */
    private val lingering = java.util.concurrent.ConcurrentLinkedQueue<Thread>()

    /**
     * True while the frame on screen is complete (2026-11-28): a paused frame job has presented everything up to its
     * target, playback was paused, or it reached the end of the file. False from the start of any job until then,
     * while the [activity] map is being filled again (it is cleared when a job starts). A tap reads the activity map
     * only when this is true; otherwise it waits for the frame ([Listener.onPosition] reports it).
     */
    @Volatile var frameReady: Boolean = false
        private set

    private fun isCurrent(job: Job): Boolean = currentJob === job

    val dataOffset: Long = Evt3TimeIndex.rawDataOffset(file)

    val lastEventUs: Long get() = index?.lastEventUs ?: -1L

    // ── Control (UI thread) ────────────────────────────────────────────────

    fun play() {
        if (isPlaying) return
        val idx = index
        val from = intendedUs()
        val atEnd = idx != null && from >= 0 && from >= idx.lastEventUs
        val start = if (from < 0 || atEnd) -1L else from
        isPlaying = true
        startJob(Job(startUs = start, stopAtUs = Long.MAX_VALUE, paced = true))
    }

    fun pause() = halt(present = true)

    fun stop() {
        halt(present = false)
        renderer.stop()
    }

    /**
     * Stops the job. What the frame on screen becomes (2026-11-28): playback that got past its pre-roll stops where it
     * is, with a complete frame up to its last event. A seek made while playing that is still in its pre-roll has not
     * moved [positionUs] yet and has only part of its frame in the activity map, and a frame job cut short holds part
     * of its frame too: with [present] their target is presented, so the frame and "now" are the intended ones.
     */
    private fun halt(present: Boolean) {
        val job = currentJob
        isPlaying = false
        stopThread()
        val target = when {
            job == null || frameReady -> -1L
            !job.paced -> job.stopAtUs
            // Still in its pre-roll (a seek while playing), or a replay from the top before its first slice.
            !job.pastPreroll -> if (job.startUs >= 0) job.startUs else index?.firstEventUs ?: -1L
            // Stopped cleanly: the frame up to its last event is complete.
            job.flushed -> {
                frameReady = positionUs >= 0
                -1L
            }
            // Stopped while it waited on the decoder with a window still buffered: present the frame where it was.
            else -> positionUs
        }
        // Freeze the presented frame; without this the renderer's clock runs two periods
        // past the last event and the accumulation window empties the paused picture.
        renderer.presentationHold = true
        if (present && target >= 0) startJob(Job(startUs = target, stopAtUs = target, paced = false))
    }

    /**
     * Jumps to [targetUs]. While playing, playback continues from there; while paused, the frame
     * at that time is presented. Requires the index for anything but a restart from the top.
     */
    fun seekTo(targetUs: Long) {
        val idx = index ?: return
        val target = targetUs.coerceIn(idx.firstEventUs, idx.lastEventUs)
        if (isPlaying) {
            startJob(Job(startUs = target, stopAtUs = Long.MAX_VALUE, paced = true))
        } else {
            startJob(Job(startUs = target, stopAtUs = target, paced = false))
        }
    }

    /** Paused only: presents the frame [deltaUs] away from the current position. */
    fun stepBy(deltaUs: Long) {
        val from = intendedUs()
        if (isPlaying || from < 0) return
        seekTo(from + deltaUs)
    }

    /** Paused only: re-presents the current frame, e.g. after a layer or A/B change. */
    fun refreshFrame() {
        val at = intendedUs()
        if (isPlaying || at < 0) return
        seekTo(at)
    }

    /**
     * Where the frame on screen is meant to be (2026-11-28): the target of a frame job still presenting (a seek, a
     * step, a refresh), else the last presented position. [positionUs] only moves once a frame is complete, so a
     * refresh after an edit, a step or play that came during a seek used to go back to the frame before the seek.
     */
    private fun intendedUs(): Long {
        val job = currentJob
        return when {
            frameReady || job == null -> positionUs
            !job.paced -> job.stopAtUs
            // A seek while playing that is still in its pre-roll, or a replay from the top before its first slice
            // (as halt presents them).
            !job.pastPreroll -> if (job.startUs >= 0) job.startUs else index?.firstEventUs ?: positionUs
            else -> positionUs
        }
    }

    /** Where the frame on screen is meant to be: the last presented position, or the target of a frame still coming. */
    val intendedPositionUs: Long get() = intendedUs()

    private fun startJob(job: Job) {
        latestJob = job
        stopThread()
        frameReady = false
        currentJob = job
        thread = Thread({
            // A thread of an earlier job that outlived its stop still touches the shared state (assigner, activity
            // map, renderer): this job waits for it to end before it resets and fills them.
            if (awaitLingering(job)) runJob(job)
        }, "playback").also { it.isDaemon = true; it.start() }
    }

    private fun stopThread() {
        currentJob = null
        val t = thread ?: return
        t.interrupt()
        t.join(1_000)
        if (t.isAlive) lingering.add(t)
        thread = null
    }

    /** Waits (on the job's own thread) for every old job thread still running; false when [job] was stopped meanwhile. */
    private fun awaitLingering(job: Job): Boolean {
        while (true) {
            val t = lingering.peek() ?: return isCurrent(job)
            try {
                t.join()
            } catch (_: InterruptedException) {
                return false
            }
            lingering.remove(t)
        }
    }

    // ── Playback loop (playback thread) ───────────────────────────────────

    private fun runJob(job: Job) {
        var finishedNormally = false
        var spans: Evt3ParallelDecoder.Session? = null
        try {
            RandomAccessFile(file, "r").use { raf ->
                val decoder = Evt3Decoder()
                val idx = index
                // With a cache (and the index that numbers the events) the MLPF verdicts are read, not computed. With the
                // spans judged ahead ([judgeAhead]) a set with an MLPF noise rule has its logits computed there without one.
                val cache = if (idx != null) mlpfCache else null
                val set = layers
                val spansAhead = judgeAhead && parallelDecode && idx != null
                val computeAhead = spansAhead && cache == null &&
                    set.rules.any { it.enabled && it is LayerRule.Noise && !it.isBaf }
                val fromCache = cache != null || computeAhead
                assigner = when {
                    assigner.mlpfFromCache != fromCache ->
                        LayerAssigner(set, geometry.width, geometry.height, mlpfFromCache = fromCache)
                    set !== assigner.layers -> assigner.rebuild(set)
                    else -> assigner
                }
                assigner.reset()
                // Events older than presentFromUs are decoded but not presented; with a stateful
                // layer set those in [warmFromUs, presentFromUs) still feed the assigner's
                // surface, so the first presented verdicts equal a run from the top of the file.
                val presentFromUs: Long
                val warmFromUs: Long
                // The index entry decoding resumes at (-1: the top of the file): with a cache, the number of its first event.
                var seekEntry = -1
                if (job.startUs < 0 || idx == null) {
                    raf.seek(dataOffset)
                    presentFromUs = Long.MIN_VALUE
                    warmFromUs = Long.MIN_VALUE
                } else {
                    presentFromUs = job.startUs - framePrerollUs
                    // The logits computed ahead need the surface's memory, which the assigner then no longer counts.
                    warmFromUs = presentFromUs - maxOf(assigner.warmUpUs, if (computeAhead) MlpfEventDenoiser.MEMORY_US else 0L)
                    val seek = idx.locate(warmFromUs)
                    seekEntry = idx.entryAtOrBefore(warmFromUs)
                    raf.seek(seek.fileOffset)
                    decoder.restoreState(seek.state)
                }
                // Number of the next event of the sequential decode, and the logits of the chunk being presented.
                var nextOrdinal = cache?.ordinalOf(seekEntry) ?: 0L
                var logitBuf = ShortArray(if (cache != null) 1 shl 16 else 0)
                // Pace from the job start; the pre-roll before it is presented immediately.
                val paceFromUs = if (job.startUs < 0) Long.MIN_VALUE else job.startUs
                // With an index the spans ahead decode (and are judged, [judgeAhead]) on the common pool while this
                // thread presents.
                if (parallelDecode && idx != null) {
                    spans = Evt3ParallelDecoder(file, idx, DECODE_LOOKAHEAD).open(
                        if (job.startUs < 0) Long.MIN_VALUE else warmFromUs,
                        stage = if (spansAhead) AheadStage(cache, computeAhead, warmFromUs) else null
                    )
                }
                val spanSession = spans

                mlpfDenoiser?.reset()
                layerStats.reset()
                spanWaitNs = 0L
                spanWaitCount = 0L
                judgedAheadEvents = 0L
                activity.clear()
                renderer.timelineRate = speed
                renderer.start()
                sliceTap?.onSegmentStart(presentFromUs)

                // A VECT_12 token can expand two raw bytes into 12 events. A
                // 16 KB read therefore tops out below 100k decoded events and
                // cannot silently overflow the 150k output arrays.
                val buf = ByteArray(RAW_READ_BYTES)
                var xypBuf = if (spanSession == null) IntArray(150_000) else IntArray(0)
                var tsBuf = if (spanSession == null) IntArray(150_000) else IntArray(0)

                var anchored = false
                var lastScheduledEventUs = -1L
                var playbackDeadlineNs = 0L
                var lastProgressNs = 0L
                var lastPresentedUs = -1L
                var reachedStop = false

                while (isCurrent(job) && !reachedStop) {
                    val count: Int
                    // What the stage left with the span: its logits, and its ids when judged ahead.
                    var ahead: AheadSpan? = null
                    if (spanSession != null) {
                        val waitFrom = System.nanoTime()
                        val more = spanSession.next()
                        spanWaitNs += System.nanoTime() - waitFrom
                        spanWaitCount++
                        if (!more) {
                            finishedNormally = job.paced
                            break
                        }
                        xypBuf = spanSession.xyp
                        tsBuf = spanSession.ts
                        count = spanSession.count
                        ahead = spanSession.payload as AheadSpan?
                    } else {
                        val n = raf.read(buf)
                        if (n <= 0) {
                            finishedNormally = job.paced
                            break
                        }
                        count = decoder.decode(buf, n, xypBuf, tsBuf)
                    }
                    if (count == 0) continue
                    if (firstEventUs < 0 && idx == null && job.startUs < 0) {
                        firstEventUs = tsBuf[0].toLong()
                    }
                    // The chunk's logits, at the indices of its events: judged ahead, they come with the span; else a
                    // span starts at its entry's first event, a sequential block where the previous one ended.
                    val logits: ShortArray? = when {
                        ahead != null && ahead.hasLogits -> ahead.logits
                        cache != null -> {
                            val first = if (spanSession != null) cache.ordinalOf(spanSession.entry) else nextOrdinal
                            if (logitBuf.size < count) logitBuf = ShortArray(maxOf(count, logitBuf.size * 2))
                            cache.read(first, count, logitBuf, 0)
                            nextOrdinal = first + count
                            logitBuf
                        }
                        else -> null
                    }

                    // Skip everything older than the warm-up start, feed the warm-up to the
                    // assigner without presenting it, and present from presentFromUs on.
                    var sliceStart = 0
                    if (presentFromUs != Long.MIN_VALUE) {
                        while (sliceStart < count && tsBuf[sliceStart].toLong() < warmFromUs) sliceStart++
                        var warmEnd = sliceStart
                        while (warmEnd < count && tsBuf[warmEnd].toLong() < presentFromUs) warmEnd++
                        if (warmEnd > sliceStart) {
                            assigner.warmUp(xypBuf, tsBuf, sliceStart, warmEnd - sliceStart, logits)
                            sliceStart = warmEnd
                        }
                        if (sliceStart == count) continue
                    }

                    // File reads are deliberately decoupled from presentation. A 16 KB
                    // block can represent wildly different durations as event density
                    // changes, so schedule small timestamp slices instead of sleeping for
                    // the block's final timestamp and publishing the whole block at once.
                    while (isCurrent(job) && sliceStart < count) {
                        val sliceStartUs = tsBuf[sliceStart].toLong()
                        if (sliceStartUs >= job.stopAtUs) {
                            reachedStop = true
                            break
                        }
                        val sliceLimitUs = minOf(sliceStartUs + PLAYBACK_SLICE_US, job.stopAtUs)
                        var sliceEnd = sliceStart + 1
                        while (sliceEnd < count &&
                            sliceEnd - sliceStart < MAX_EVENTS_PER_SLICE &&
                            tsBuf[sliceEnd].toLong() < sliceLimitUs
                        ) {
                            sliceEnd++
                        }
                        val sliceEventUs = tsBuf[sliceEnd - 1].toLong()
                        val inPreroll = sliceEventUs < paceFromUs

                        if (job.paced && !inPreroll) {
                            if (!anchored) {
                                anchored = true
                                lastScheduledEventUs = sliceStartUs
                                playbackDeadlineNs = System.nanoTime()
                            }
                            val eventDeltaUs = (sliceEventUs - lastScheduledEventUs).coerceAtLeast(0L)
                            val currentSpeed = speed.coerceIn(0.1f, 8f)
                            val previousDeadlineNs = playbackDeadlineNs
                            playbackDeadlineNs += (eventDeltaUs * 1_000.0 / currentSpeed).toLong()

                            presentSlice(xypBuf, tsBuf, sliceStart, sliceEnd - sliceStart, logits, ahead)

                            while (isCurrent(job)) {
                                val nowNs = System.nanoTime()
                                val remainingNs = playbackDeadlineNs - nowNs
                                if (remainingNs <= 0L) break
                                // With no events, EventRenderer's sensor-capped clock would
                                // otherwise stop. Interpolate the recording timestamp while
                                // waiting so accumulation decay and motion remain continuous.
                                val scheduledSpanNs = playbackDeadlineNs - previousDeadlineNs
                                if (eventDeltaUs > 0L && scheduledSpanNs > 0L) {
                                    val elapsedNs = (nowNs - previousDeadlineNs)
                                        .coerceIn(0L, scheduledSpanNs)
                                    val clockUs = lastScheduledEventUs +
                                        eventDeltaUs * elapsedNs / scheduledSpanNs
                                    renderer.advanceEventClock(clockUs.toInt())
                                }
                                LockSupport.parkNanos(minOf(remainingNs, MAX_PARK_NS))
                                if (Thread.interrupted()) break
                            }
                            if (!isCurrent(job)) break
                            lastScheduledEventUs = sliceEventUs
                        } else {
                            presentSlice(xypBuf, tsBuf, sliceStart, sliceEnd - sliceStart, logits, ahead)
                        }
                        // Stopped (or replaced) while presenting: the clock and the position are no longer this job's.
                        if (!isCurrent(job)) break

                        renderer.advanceEventClock(sliceEventUs.toInt())
                        lastPresentedUs = sliceEventUs
                        if (!inPreroll) {
                            job.pastPreroll = true
                            positionUs = sliceEventUs
                            val progressNowNs = System.nanoTime()
                            if (progressNowNs - lastProgressNs >= PROGRESS_INTERVAL_NS) {
                                lastProgressNs = progressNowNs
                                listener.onPosition(sliceEventUs)
                                mlpfDenoiser?.let { listener.onMlpfMetrics(it.metricsSnapshot()) }
                            }
                        }
                        sliceStart = sliceEnd
                    }
                }

                // Once a newer job has started, this thread outlived its stop: it leaves the engine to that job.
                if (latestJob === job) {
                    // A window-stateful set still holds the last, partial window: judge and present it.
                    if (assigner.isWindowStateful) assigner.flush(windowSink)
                    job.flushed = true
                    sliceTap?.let { tap ->
                        when {
                            reachedStop -> tap.onSegmentEnd(flush = true, complete = true)
                            finishedNormally -> tap.onSegmentEnd(flush = true, complete = false)
                            else -> tap.onSegmentEnd(flush = false, complete = false)
                        }
                    }
                    if (!job.paced || reachedStop) {
                        // A frame job ends exactly at its target even when the last slice fell short
                        // of it, so the timeline and the activity map agree on "now".
                        val shownUs = if (job.stopAtUs != Long.MAX_VALUE) job.stopAtUs
                            else lastPresentedUs
                        if (shownUs >= 0) {
                            renderer.advanceEventClock(shownUs.toInt())
                            positionUs = shownUs
                        }
                        renderer.presentationHold = true
                    }
                    if (finishedNormally) renderer.presentationHold = true
                    if (isCurrent(job)) {
                        // The frame on screen is complete: a frame job reached its target, playback its end.
                        if (!job.paced || reachedStop || finishedNormally) frameReady = true
                        if (positionUs >= 0) listener.onPosition(positionUs)
                        mlpfDenoiser?.let { listener.onMlpfMetrics(it.metricsSnapshot()) }
                    }
                }
            }
        } catch (_: InterruptedException) {
            // Stopped while waiting on the decoder: with no window still buffered the frame up to positionUs is whole.
            if (latestJob === job && assigner.pending == 0) job.flushed = true
        } catch (error: Exception) {
            CoreLog.e(TAG, "playback failed", error)
            finishedNormally = job.paced
            // The job is over: what it presented is all the frame holds until the next seek, so a tap may read it,
            // and the report lets a tap that waited for this frame run.
            if (latestJob === job) {
                frameReady = true
                if (positionUs >= 0) listener.onPosition(positionUs)
            }
        } finally {
            spans?.close()
            if (Thread.currentThread() === thread) thread = null
        }
        // (The job stays "current" after it ends by itself: clearing it here could race a new job's start.)
        if (finishedNormally && latestJob === job) {
            isPlaying = false
            listener.onFinished()
        }
    }

    /** What the [AheadStage] leaves with one span buffer, indexed like the span's events. */
    private class AheadSpan {
        /** The events' MLPF logits (read off the cache or computed), when [hasLogits]. */
        var logits = ShortArray(0)
        var hasLogits = false
        /** The events' layer ids from the span's first taken event on, judged with [judgedWith]; null: not judged. */
        var ids = IntArray(0)
        var judgedWith: LayerSet? = null
        /** The span's first event at or after the stage's start (the ones before it are skipped). */
        var from = 0
        var part: MlpfLogitPass.Partition? = null
    }

    /**
     * [judgeAhead]'s pass over one job's decoded spans, on the common pool ahead of the playback thread. Per span: the
     * MLPF logits, read off [cache] or, when [compute], computed ([MlpfLogitPass]: the band partition right after the
     * decode, the surfaces carried from span to span in order), then the layer ids of the whole span with the snapshot
     * current at the time when it has no stateful rule. Events older than [fromUs] at the front of a span are skipped,
     * as the playback loop skips them, so the computed logits see exactly the events the assigner's own surface would.
     * A new stage per job: a stopped job's last spans may still be passing through it.
     */
    private inner class AheadStage(
        private val cache: MlpfLogitCache?,
        compute: Boolean,
        private val fromUs: Long
    ) : Evt3ParallelDecoder.SpanStage {
        private val pass = if (compute) MlpfLogitPass(geometry.width, geometry.height, Runtime.getRuntime().availableProcessors()) else null
        /** The ids are judged with the logits whenever the job's assigner reads them: the same verdicts. */
        private val withLogits = cache != null || compute
        /** The stage's own assigner for the snapshot judged last (process() runs one span at a time). */
        private var judge: LayerAssigner? = null
        private var lastSet: LayerSet? = null
        private var lastJudgeable = false

        override fun newPayload(): Any = AheadSpan()

        override fun prepare(xyp: IntArray, ts: IntArray, count: Int, entry: Int, payload: Any) {
            val a = payload as AheadSpan
            var from = 0
            if (fromUs != Long.MIN_VALUE) while (from < count && ts[from].toLong() < fromUs) from++
            a.from = from
            if (withLogits && a.logits.size < count) a.logits = ShortArray(maxOf(count, a.logits.size + a.logits.size / 2))
            if (pass != null) pass.partition(xyp, from, count - from, a.logits, a.part ?: pass.Partition().also { a.part = it })
        }

        override fun process(xyp: IntArray, ts: IntArray, count: Int, entry: Int, payload: Any) {
            val a = payload as AheadSpan
            a.hasLogits = false
            a.judgedWith = null
            when {
                pass != null -> pass.judge(xyp, ts, a.part!!, a.logits)
                cache != null -> cache.read(cache.ordinalOf(entry), count, a.logits, 0)
            }
            a.hasLogits = withLogits
            val n = count - a.from
            val set = layers
            if (n <= 0 || !judgeable(set)) return
            val j = judge?.takeIf { it.layers === set }
                ?: LayerAssigner(set, geometry.width, geometry.height, mlpfFromCache = withLogits).also { judge = it }
            if (a.ids.size < count) a.ids = IntArray(maxOf(count, a.ids.size + a.ids.size / 2))
            j.assign(xyp, ts, a.from, n, a.ids, if (withLogits) a.logits else null)
            a.judgedWith = set
        }

        /** True when no enabled rule of [set] needs state the stream carries (an assigner surface or window). */
        private fun judgeable(set: LayerSet): Boolean {
            if (set !== lastSet) {
                lastSet = set
                lastJudgeable = set.rules.none {
                    it.enabled && (it is LayerRule.MotionField || (it is LayerRule.Noise && (it.isBaf || !withLogits)))
                }
            }
            return lastJudgeable
        }
    }

    /**
     * Assignment pass → tap → visibility → MLPF → activity map → renderer → optional sink, all in place.
     * [logits]: the MLPF logits at the events' indices, when the job reads a cache or computes them ahead.
     * [ahead]: what the [AheadStage] left with the span, whose ids are used when judged with the current snapshot.
     */
    private fun presentSlice(
        xypBuf: IntArray,
        tsBuf: IntArray,
        offset: Int,
        inputCount: Int,
        logits: ShortArray?,
        ahead: AheadSpan?
    ) {
        val set = layers
        if (set !== assigner.layers) {
            // A buffered window belongs to the snapshot that buffered it: judge it before switching.
            if (assigner.isWindowStateful) assigner.flush(windowSink)
            assigner = assigner.rebuild(set)
        }
        // Ids are needed for the B view, for a tap, and for colouring the A view by layer.
        val needIds = layersApplied || sliceTap != null || renderer.colorByLayer
        if (needIds && ahead != null && ahead.judgedWith === set && !assigner.holdsSurface && !assigner.isWindowStateful) {
            // Judged ahead with this very snapshot, and this assigner has no state to keep current: nothing left to do.
            judgedAheadEvents += inputCount
            presentAssigned(xypBuf, tsBuf, ahead.ids, offset, inputCount)
            return
        }
        if (needIds && assigner.isWindowStateful) {
            // A motion-field verdict needs the whole window, so events come back one window late.
            assigner.offer(xypBuf, tsBuf, offset, inputCount, windowSink, logits)
            return
        }
        if (needIds) {
            val need = offset + inputCount
            if (idsBuf.size < need) idsBuf = IntArray(maxOf(need, idsBuf.size * 2))
            assigner.assign(xypBuf, tsBuf, offset, inputCount, idsBuf, logits)
            presentAssigned(xypBuf, tsBuf, idsBuf, offset, inputCount)
        } else {
            // A side without a tap: nothing to judge, but a noise surface (and a window) stays current.
            // Leaving the buffered path: whatever it still holds is presented first, judged as is.
            if (assigner.pending > 0) assigner.flush(windowSink)
            assigner.warmUp(xypBuf, tsBuf, offset, inputCount, logits)
            layerStats.input += inputCount
            layerStats.kept += inputCount
            presentFiltered(xypBuf, tsBuf, null, offset, inputCount)
        }
    }

    /** Where the window-stateful assigner hands back a judged window (its own arrays, valid during the call). */
    private val windowSink = LayerAssigner.Sink { xyp, ts, ids, offset, count ->
        presentAssigned(xyp, ts, ids, offset, count)
    }

    /** Tap → visibility compaction → the rest, for events whose layer ids are known. */
    private fun presentAssigned(xyp: IntArray, ts: IntArray, ids: IntArray, offset: Int, inputCount: Int) {
        var count = inputCount
        // The tap copies what it needs now: the compaction below rewrites the arrays in place.
        sliceTap?.onSlice(xyp, ts, ids, offset, count, assigner.layers)
        if (layersApplied) {
            count = assigner.compact(xyp, ts, ids, offset, count, layerStats)
        } else {
            layerStats.input += count
            layerStats.kept += count
        }
        presentFiltered(xyp, ts, ids, offset, count)
    }

    /** MLPF (research path) → activity map → renderer → optional sink; [ids] is null when no ids line up. */
    private fun presentFiltered(xyp: IntArray, ts: IntArray, ids: IntArray?, offset: Int, inputCount: Int) {
        var count = inputCount
        if (count == 0) return
        count = synchronized(mlpfModeLock) {
            when (mlpfMode) {
                MlpfPlaybackMode.BYPASS -> count
                MlpfPlaybackMode.SHADOW -> mlpfDenoiser?.filterInPlace(
                    xyp = xyp,
                    timestampsUs = ts,
                    count = count,
                    offset = offset,
                    emitAcceptedOnly = false
                ) ?: count
                MlpfPlaybackMode.FILTER -> mlpfDenoiser?.filterInPlace(
                    xyp = xyp,
                    timestampsUs = ts,
                    count = count,
                    offset = offset,
                    emitAcceptedOnly = true
                ) ?: count
            }
        }
        if (count == 0) return
        activity.markBatch(xyp, ts, offset, count)
        // The research path's FILTER mode compacts without the ids, which then no longer line up.
        val layerIds = if (ids != null && mlpfMode != MlpfPlaybackMode.FILTER) ids else null
        renderer.pushEventsBatch(xyp, ts, count = count, offset = offset, publishClock = false, layerIds = layerIds)
        sliceSink?.invoke(xyp, ts, offset, count)
    }
}
