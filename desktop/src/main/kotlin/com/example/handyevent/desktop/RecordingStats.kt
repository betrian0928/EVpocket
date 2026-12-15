package com.example.handyevent.desktop

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.example.handyevent.Evt3EventHistogram
import com.example.handyevent.Evt3TimeIndex
import com.example.handyevent.LayerCensus
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import com.example.handyevent.MlpfLogitCache
import com.example.handyevent.SensorGeometry
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit

/**
 * What the timeline knows about the open recording besides its rules, computed in the background:
 *
 * - **event counts**: the exact number of events per 4,096 µs tick ([Evt3EventHistogram]), one token scan of the RAW
 *   when it opens (s4: under a second);
 * - **the census**: each layer's events per bin over the whole recording ([LayerCensus]), one assignment pass from
 *   the top, run again shortly after the enabled rules change (showing, hiding or renaming a layer keeps it). With an
 *   MLPF rule and no verdict cache that pass computes every verdict (s4: about a minute on every core), so it then
 *   waits until the cache is there or [censusNow] asks for it; otherwise it starts on its own (s4: about 4 s).
 *
 * Results are Compose state written on the UI thread through [post]; one for another recording, or a census for rules
 * that changed meanwhile, is dropped. The jobs run one at a time on a low-priority thread.
 */
class RecordingStats(private val post: (() -> Unit) -> Unit) {
    companion object {
        /** A rule change waits this long for the next one before the census starts again. */
        const val CENSUS_DEBOUNCE_MS = 300L
        /**
         * What the census pass reaches with MLPF verdicts computed, events per second: s4, 24 cores, 8 threads, 27 M since
         * the table judge (2026-12-11, 9 s for its 247 M events; 4.6 M before).
         */
        const val UNCACHED_MLPF_EVENTS_PER_S = 27e6
        private const val PAUSE_POLL_MS = 50L
    }

    /** Events per tick, once counted; null before (and for a recording whose count failed). */
    var histogram by mutableStateOf<Evt3EventHistogram?>(null)
        private set
    /** 0..1 while the events are being counted, else null. */
    var histogramProgress by mutableStateOf<Float?>(null)
        private set
    /** The census on show: complete, or still filling while [censusRunning]. Null when there is none yet. */
    var census by mutableStateOf<LayerCensus?>(null)
        private set
    var censusRunning by mutableStateOf(false)
        private set
    /** Why the rules on show have no census yet (it waits for the MLPF cache), or null. */
    var censusWaiting by mutableStateOf<String?>(null)
        private set
    /** Why the last census failed, or null. */
    var censusError by mutableStateOf<String?>(null)
        private set

    private val executor: ScheduledExecutorService = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "recording-stats").apply {
            isDaemon = true
            priority = Thread.MIN_PRIORITY
        }
    }

    // UI thread only.
    private var raw: File? = null
    private var index: Evt3TimeIndex? = null
    private var geometry: SensorGeometry? = null
    private var set: LayerSet? = null
    private var cache: MlpfLogitCache? = null
    /** The enabled rules of the last census asked for (running, done or waiting for the cache). */
    private var requested: List<LayerRule>? = null
    /** Bumped by every open and close: the event count of another recording stops and its result is dropped. */
    @Volatile private var recording = 0
    /** Bumped by every open, close and rule change: a census carrying an older value stops and is dropped. */
    @Volatile private var generation = 0

    /** While true (the recording plays) the jobs wait where they are: playback keeps the cores and the disk. */
    @Volatile var paused = false

    /** A census's cancel check: waits while [paused], then tells whether [gen] is still current. */
    private fun stale(gen: Int): Boolean {
        while (paused && generation == gen) Thread.sleep(PAUSE_POLL_MS)
        return generation != gen
    }

    /** The event count's cancel check: the same, against [recording]. */
    private fun staleRecording(rec: Int): Boolean {
        while (paused && recording == rec) Thread.sleep(PAUSE_POLL_MS)
        return recording != rec
    }

    /** Counts the events of [file] in the background; the census follows the rules handed to [update]. */
    fun open(file: File, idx: Evt3TimeIndex, g: SensorGeometry) {
        close()
        raw = file
        index = idx
        geometry = g
        val rec = recording
        histogramProgress = 0f
        executor.execute {
            var lastPercent = -1
            val result = runCatching {
                Evt3EventHistogram.build(
                    file, idx,
                    onProgress = { f ->
                        val percent = (f * 100).toInt()
                        if (percent != lastPercent) {
                            lastPercent = percent
                            post { if (recording == rec && histogramProgress != null) histogramProgress = f }
                        }
                    },
                    isCancelled = { staleRecording(rec) }
                )
            }
            post {
                if (recording == rec) {
                    histogramProgress = null
                    histogram = result.getOrNull()
                }
            }
        }
    }

    fun close() {
        recording++
        generation++
        raw = null
        index = null
        geometry = null
        set = null
        cache = null
        requested = null
        histogram = null
        histogramProgress = null
        census = null
        censusRunning = false
        censusWaiting = null
        censusError = null
    }

    /**
     * The layer set or the MLPF cache changed: a census for other rules is replaced, [CENSUS_DEBOUNCE_MS] after the
     * last change; one waiting for the cache starts once the cache is there.
     */
    fun update(next: LayerSet, mlpfCache: MlpfLogitCache?) {
        if (raw == null) return
        set = next
        cache = mlpfCache
        val rules = next.rules.filter { it.enabled }
        val current = census
        if (current != null && current.countsFor(next)) {
            if (rules == requested) return
            // Back to the rules on show before the census for the others started (an undo within the debounce):
            // a complete census holds again, so the queued one is called off; one that was cut short is counted again.
            if (current.complete) {
                generation++
                requested = rules
                censusRunning = false
                censusWaiting = null
                censusError = null
                return
            }
            schedule(force = false)
            return
        }
        if (rules == requested && !(censusWaiting != null && !slowWithout(next, mlpfCache))) return
        schedule(force = false)
    }

    /** Runs the census for the rules on show now, even when it computes MLPF verdicts. */
    fun censusNow() {
        if (raw == null || set == null) return
        schedule(force = true)
    }

    /** True when a census of [s] must compute MLPF verdicts: an enabled MLPF rule and no cache. */
    private fun slowWithout(s: LayerSet, c: MlpfLogitCache?): Boolean =
        c == null && s.rules.any { it.enabled && it is LayerRule.Noise && !it.isBaf }

    private fun schedule(force: Boolean) {
        val file = raw ?: return
        val idx = index ?: return
        val g = geometry ?: return
        val s = set ?: return
        val c = cache
        generation++
        val gen = generation
        requested = s.rules.filter { it.enabled }
        // An error belongs to the census of the rules it was for, not to these.
        censusError = null
        if (!force && slowWithout(s, c)) {
            // The old census no longer matches; it stays away until this one is asked for or the cache is there.
            census = null
            censusRunning = false
            censusWaiting = String.format(
                Locale.US, "按层统计要逐事件现算 MLPF（约 %.0f s）：有了判定缓存会自动统计",
                idx.eventCount / UNCACHED_MLPF_EVENTS_PER_S
            )
            return
        }
        censusWaiting = null
        val cacheFile = c?.file
        executor.schedule({
            if (generation != gen) return@schedule
            val next = LayerCensus.forIndex(s, idx)
            post {
                if (generation == gen) {
                    census = next
                    censusRunning = true
                }
            }
            val outcome = runCatching {
                // A handle of its own: the session closes its cache when the recording closes, and the engine's
                // reads share one buffer under a lock.
                val own = cacheFile?.let { MlpfLogitCache.open(it, file, idx, g) ?: error("判定缓存打不开") }
                own.use { next.run(file, idx, g, it, parallelism = maxOf(2, Runtime.getRuntime().availableProcessors() / 3)) { stale(gen) } }
            }
            post {
                if (generation == gen) {
                    censusRunning = false
                    if (outcome.getOrNull() != true) {
                        census = null
                        censusError = outcome.exceptionOrNull()?.let { "按层统计失败：${it.message ?: it.javaClass.simpleName}" }
                    }
                }
            }
        }, CENSUS_DEBOUNCE_MS, TimeUnit.MILLISECONDS)
    }
}
