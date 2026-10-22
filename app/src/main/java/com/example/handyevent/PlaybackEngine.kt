package com.example.handyevent

import java.io.File
import java.io.RandomAccessFile
import java.util.concurrent.locks.LockSupport
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

class PlaybackEngine(
    private val file: File,
    private val renderer: EventRenderer,
    private val onProgress: (Float) -> Unit,
    private val onFinished: () -> Unit,
    /** Camera µs timestamp when recording started — events before this are skipped. */
    private val eventTsAtStart: Int = 0,
    /** Optional ordered, synchronous research path; it never uses the latest-wins queue. */
    private val mlpfDenoiser: MlpfEventDenoiser? = null,
    private val onMlpfMetrics: (MlpfDenoiserMetrics) -> Unit = {}
) {
    companion object {
        /** Small timestamp windows keep file IO chunk size out of visual pacing. */
        private const val RAW_READ_BYTES = 16 * 1024
        private const val PLAYBACK_SLICE_US = 4_000L
        private const val MAX_EVENTS_PER_SLICE = 20_000
        private const val PROGRESS_INTERVAL_NS = 100_000_000L
        private const val MAX_PARK_NS = 4_000_000L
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
    @Volatile private var playing = false
    // Pause holds the loop in place instead of ending it: the file position, the EVT3
    // decoder's time base and the undelivered part of the current batch all live in the
    // loop, and re-creating them restarted every resume from the beginning of the file.
    @Volatile private var paused = false
    @Volatile private var stopRequested = false
    private val pauseLock = ReentrantLock()
    private val resumed = pauseLock.newCondition()
    @Volatile private var thread: Thread? = null

    val dataOffset: Long = findDataOffset()
    val fileDataSize: Long = (file.length() - dataOffset).coerceAtLeast(1)

    fun play() {
        if (playing) return
        renderer.timelineRate = speed
        val live = thread
        if (paused && live != null && live.isAlive) {
            pauseLock.withLock {
                paused = false
                playing = true
                resumed.signalAll()
            }
            return
        }
        paused = false
        stopRequested = false
        playing = true
        mlpfDenoiser?.reset()
        android.util.Log.i("PlaybackEngine", "play() dataOffset=$dataOffset fileSize=${file.length()} eventTsAtStart=$eventTsAtStart")
        renderer.start()
        thread = Thread({ playLoop() }, "playback").also { it.isDaemon = true; it.start() }
    }

    /** Hold playback at the current event; [play] continues from the same position. */
    fun pause() {
        if (!playing) return
        pauseLock.withLock {
            playing = false
            paused = true
        }
    }

    fun stop() {
        pauseLock.withLock {
            stopRequested = true
            playing = false
            paused = false
            resumed.signalAll()
        }
        thread?.interrupt()
        thread?.join(500)
        thread = null
        renderer.stop()
    }

    val isPlaying get() = playing

    /** True while playback is held mid-file, so [play] resumes rather than restarts. */
    val isPaused get() = paused && thread?.isAlive == true

    /** Blocks while paused; returns the time held so pacing deadlines can be shifted by it. */
    private fun holdWhilePaused(): Long {
        if (!paused) return 0L
        val heldFromNs = System.nanoTime()
        pauseLock.withLock {
            while (paused && !stopRequested) resumed.await()
        }
        return System.nanoTime() - heldFromNs
    }

    // ── Playback loop ──────────────────────────────────────────────────────
    private fun playLoop() {
        try {
            RandomAccessFile(file, "r").use { raf ->
                raf.seek(dataOffset)
                // A VECT_12 token can expand two raw bytes into 12 events. A
                // 16 KB read therefore tops out below 100k decoded events and
                // cannot silently overflow the 150k output arrays.
                val buf    = ByteArray(RAW_READ_BYTES)
                val xypBuf = IntArray(150_000)
                val tsBuf  = IntArray(150_000)
                val decoder = Evt3Decoder(eventTsAtStart.toLong().takeIf { it > 0L })

                var eventStartUs = -1L
                var lastScheduledEventUs = -1L
                var playbackDeadlineNs = 0L
                var lastProgressNs = 0L

                var iterCount = 0
                while (!stopRequested) {
                    playbackDeadlineNs += holdWhilePaused()
                    if (stopRequested) break
                    val n = raf.read(buf)
                    if (n <= 0) {
                        android.util.Log.w("PlaybackEngine", "read returned $n at iter=$iterCount, ending")
                        playing = false
                        paused = false
                        onFinished(); break
                    }

                    val count = decoder.decode(buf, n, xypBuf, tsBuf)
                    if (iterCount < 5) {
                        android.util.Log.i("PlaybackEngine", "iter=$iterCount read=$n decoded=$count " +
                            (if (count > 0) "tsFirst=${tsBuf[0]} tsLast=${tsBuf[count-1]}" else ""))
                    }
                    iterCount++
                    if (count > 0) {
                        // Skip pre-recording events (those before the button press)
                        var firstValid = 0
                        if (eventTsAtStart > 0 && eventStartUs < 0) {
                            while (firstValid < count && tsBuf[firstValid] < eventTsAtStart) firstValid++
                            if (firstValid == count) continue   // whole batch is pre-recording
                        }

                        // Use FIRST event of first valid batch as pace start
                        if (eventStartUs < 0) {
                            eventStartUs = tsBuf[firstValid].toLong()
                            lastScheduledEventUs = eventStartUs
                            playbackDeadlineNs = System.nanoTime()
                            android.util.Log.i("PlaybackEngine", "eventStartUs=$eventStartUs (anchor)")
                        }

                        // File reads are deliberately decoupled from presentation. A 64 KB
                        // block can represent wildly different durations as event density
                        // changes, so schedule small timestamp slices instead of sleeping for
                        // the block's final timestamp and publishing the whole block at once.
                        var sliceStart = firstValid
                        while (!stopRequested && sliceStart < count) {
                            playbackDeadlineNs += holdWhilePaused()
                            if (stopRequested) break
                            val sliceStartUs = tsBuf[sliceStart].toLong()
                            val sliceLimitUs = sliceStartUs + PLAYBACK_SLICE_US
                            var sliceEnd = sliceStart + 1
                            while (sliceEnd < count &&
                                sliceEnd - sliceStart < MAX_EVENTS_PER_SLICE &&
                                tsBuf[sliceEnd].toLong() < sliceLimitUs
                            ) {
                                sliceEnd++
                            }

                            val sliceEventUs = tsBuf[sliceEnd - 1].toLong()
                            val eventDeltaUs = (sliceEventUs - lastScheduledEventUs).coerceAtLeast(0L)
                            val currentSpeed = speed.coerceIn(0.1f, 8f)
                            var previousDeadlineNs = playbackDeadlineNs
                            playbackDeadlineNs += (eventDeltaUs * 1_000.0 / currentSpeed).toLong()

                            // Queue the complete slice before its timestamp is due. The
                            // renderer's independent clock will consume it at the correct
                            // periodic frame boundary, so file IO never directly presents.
                            val inputSliceCount = sliceEnd - sliceStart
                            val renderedCount = synchronized(mlpfModeLock) {
                                when (mlpfMode) {
                                    MlpfPlaybackMode.BYPASS -> inputSliceCount
                                    MlpfPlaybackMode.SHADOW -> mlpfDenoiser?.filterInPlace(
                                        xyp = xypBuf,
                                        timestampsUs = tsBuf,
                                        count = inputSliceCount,
                                        offset = sliceStart,
                                        emitAcceptedOnly = false
                                    ) ?: inputSliceCount
                                    MlpfPlaybackMode.FILTER -> mlpfDenoiser?.filterInPlace(
                                        xyp = xypBuf,
                                        timestampsUs = tsBuf,
                                        count = inputSliceCount,
                                        offset = sliceStart,
                                        emitAcceptedOnly = true
                                    ) ?: inputSliceCount
                                }
                            }
                            if (renderedCount > 0) {
                                renderer.pushEventsBatch(
                                    xypBuf,
                                    tsBuf,
                                    count = renderedCount,
                                    offset = sliceStart,
                                    publishClock = false
                                )
                            }

                            while (!stopRequested) {
                                val heldNs = holdWhilePaused()
                                if (heldNs > 0L) {
                                    // Resume where the pause left the clock, not after a jump.
                                    playbackDeadlineNs += heldNs
                                    previousDeadlineNs += heldNs
                                }
                                if (stopRequested) break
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
                            if (stopRequested) break

                            renderer.advanceEventClock(sliceEventUs.toInt())
                            lastScheduledEventUs = sliceEventUs
                            sliceStart = sliceEnd
                        }
                    }

                    val progressNowNs = System.nanoTime()
                    if (progressNowNs - lastProgressNs >= PROGRESS_INTERVAL_NS) {
                        lastProgressNs = progressNowNs
                        val progress = (raf.filePointer - dataOffset).toFloat() / fileDataSize
                        onProgress(progress.coerceIn(0f, 1f))
                        mlpfDenoiser?.let { onMlpfMetrics(it.metricsSnapshot()) }
                    }
                }
                mlpfDenoiser?.let { onMlpfMetrics(it.metricsSnapshot()) }
            }
        } catch (_: InterruptedException) {
        } catch (error: Exception) {
            playing = false
            android.util.Log.e("PlaybackEngine", "playback failed", error)
            onFinished()
        } finally {
            if (Thread.currentThread() === thread) thread = null
        }
    }

    // ── Find byte offset where binary data starts (after "% end\n") ────────
    private fun findDataOffset(): Long {
        return try {
            val header = ByteArray(4096)
            val n = file.inputStream().use { it.read(header) }
            val s = String(header, 0, n, Charsets.US_ASCII)
            val idx = s.indexOf("% end\n")
            if (idx >= 0) (idx + "% end\n".length).toLong() else 0L
        } catch (_: Exception) { 0L }
    }
}
