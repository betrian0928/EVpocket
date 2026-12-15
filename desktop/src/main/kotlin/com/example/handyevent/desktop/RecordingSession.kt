package com.example.handyevent.desktop

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.example.handyevent.AutoLayerAnalyzer
import com.example.handyevent.ClusterSelector
import com.example.handyevent.EvLayersCli
import com.example.handyevent.Evt3ParallelDecoder
import com.example.handyevent.EventLayer
import com.example.handyevent.Evt3TimeIndex
import com.example.handyevent.ImuMotionField
import com.example.handyevent.KeyframeTracker
import com.example.handyevent.LayerEdits
import com.example.handyevent.LayerFilterStats
import com.example.handyevent.LayerKind
import com.example.handyevent.LayerPalette
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import com.example.handyevent.MlpfLogitCache
import com.example.handyevent.PlaybackEngine
import com.example.handyevent.SensorDefaults
import com.example.handyevent.SensorGeometry
import java.awt.EventQueue
import java.io.File
import java.util.Locale

/** The status line while a click waits for its frame (the phone says the same). */
private const val WAITING_FOR_FRAME = "画面还在刷新，刷完就选"

/**
 * One open recording on the PC: the RAW, its seek index, the phone's [PlaybackEngine] presenting into a
 * [DesktopPresenter], and the layer set with its sidecar and undo stack. It does what the phone's playback screen
 * (`PlaybackFragment`) does with the same core classes: the same index, the same assignment pass and A/B switch, the
 * same automatic layering, the same sidecar format. One difference on purpose: edits are not written on every change
 * as on the phone; the sidecar is written when the user saves, so opening a supplier's or an experiment's sidecar
 * never rewrites it by accident.
 *
 * Everything the UI reads is Compose state, written only through [post] (the UI thread). The engine, the index build,
 * sidecar reads and the automatic layering run on their own threads and post their results; a result that arrives
 * after another recording was opened is dropped.
 */
class RecordingSession(
    private val post: (() -> Unit) -> Unit = { EventQueue.invokeLater(it) }
) {
    companion object {
        /** The phone's frame steps (`PlaybackFragment.STEP_US / LONG_STEP_US`). */
        const val STEP_US = 10_000L
        const val LONG_STEP_US = 100_000L
        const val UNDO_DEPTH = 50
        val SPEEDS = listOf(0.25f, 0.5f, 1f, 2f, 4f)
        val WINDOWS_US = listOf(5_000L, 10_000L, 20_000L, 40_000L, 100_000L)
        /** The fade tail of a playing frame, at most (`EventRenderer.effectiveFadeTailMs`). */
        const val MAX_FADE_US = 20_000L
        /** A seek while scrubbing waits at least this long after the previous one (the phone uses 80 ms). */
        const val SCRUB_MIN_INTERVAL_MS = 40L
        private const val AUTO_DECODE_LOOKAHEAD = 4
        /** The phone's IMU supplier defaults until calibrated (`PlaybackFragment.IMU_FOCAL_PX / IMU_WINDOW_US`). */
        const val IMU_FOCAL_PX = 950.0
        const val IMU_WINDOW_US = 40_000L
        /** Lines of a supplier's output kept for the panel (the whole output is in the run's log file). */
        const val SUPPLIER_LOG_LINES = 400
        /** Room left on the disk after writing an MLPF cache, at least. */
        const val CACHE_FREE_MARGIN_BYTES = 1L shl 30
        /** Follow ([KeyframeTracker]): the phone's tap window, one step per window. */
        const val FOLLOW_WINDOW_US = 40_000
        const val FOLLOW_STEP_US = 40_000L

        /** Where MLPF caches go when `-Dhandyevent.cacheDir` says so; null: next to each RAW (like its `.idx`). */
        fun cacheDir(): File? = System.getProperty("handyevent.cacheDir")?.takeIf { it.isNotBlank() }?.let { File(it) }
    }

    /** The recording's event counts and layer census, for the timeline ([RecordingStats]). */
    val stats = RecordingStats(post)

    /** What the timeline shows: viewport, follow, lane scroll ([TimelineState]). */
    val timeline = TimelineState()

    // ── Recording ─────────────────────────────────────────────────────────
    var raw by mutableStateOf<File?>(null)
        private set
    var geometry by mutableStateOf(SensorGeometry(SensorDefaults.CAM_W, SensorDefaults.CAM_H))
        private set
    var index by mutableStateOf<Evt3TimeIndex?>(null)
        private set
    /** Index build progress 0..1 while it runs, else null. */
    var indexProgress by mutableStateOf<Float?>(null)
        private set
    var presenter by mutableStateOf<DesktopPresenter?>(null)
        private set
    private var engine: PlaybackEngine? = null

    /**
     * The engine's position (decoder µs; -1 before anything was shown): updated with every presented slice while
     * playing, and never set by the pre-roll before a seek target, so the timeline's playhead moves smoothly and never
     * jumps back after a seek.
     */
    val enginePositionUs: Long get() = engine?.positionUs ?: -1L
    /** Identity of the current recording; background results carrying another one are dropped. */
    @Volatile private var openToken: Any? = null

    // ── Transport ─────────────────────────────────────────────────────────
    /** Position relative to the first event (µs). */
    var positionRelUs by mutableStateOf(0L)
        private set
    val durationUs: Long get() = index?.durationUs ?: 0L
    private var playingState by mutableStateOf(false)
    var isPlaying: Boolean
        get() = playingState
        private set(value) {
            playingState = value
            // The background statistics wait while the recording plays, so playback keeps every core it needs.
            stats.paused = value
        }
    var speed by mutableStateOf(1f)
        private set
    private var scrubbing = false
    private var lastScrubSeekMs = 0L

    // ── View ──────────────────────────────────────────────────────────────
    /** A/B: true shows the edited stream (hidden layers removed), false the original; the phone starts on B too. */
    var layersApplied by mutableStateOf(true)
        private set
    var colorByLayer by mutableStateOf(false)
        private set
    var mode by mutableStateOf(DesktopPresenter.Mode.ACCUMULATION)
        private set
    /** Accumulation window of a still frame; a playing frame takes at least two display periods (as on the phone). */
    var windowUs by mutableStateOf(10_000L)
        private set

    // ── Layers ────────────────────────────────────────────────────────────
    var layerSet by mutableStateOf<LayerSet?>(null)
        private set
    /** The sidecar the layers came from or were last saved to; null until then. */
    var sidecarFile by mutableStateOf<File?>(null)
        private set
    var dirty by mutableStateOf(false)
        private set
    private val undoStack = ArrayDeque<LayerSet>()
    var canUndo by mutableStateOf(false)
        private set
    /** The sets undone, newest first: [redo] brings them back; a new edit clears them (the history forks). */
    private val redoStack = ArrayDeque<LayerSet>()
    var canRedo by mutableStateOf(false)
        private set
    var autoRunning by mutableStateOf(false)
        private set
    @Volatile private var autoCancelled = false

    /** The layer picked in the list or on the timeline: its outlines are drawn bold, its rules summarised. */
    var selectedLayerId by mutableStateOf(0)
        private set
    /** The rule picked on the timeline or in the list (its layer is picked with it); 0 = none. Its block has grips. */
    var selectedRuleId by mutableStateOf(0)
        private set
    /**
     * While a rule is dragged on the timeline: the set before the drag. The drag shows each step at once (the lanes,
     * the B view) and becomes one undoable edit when it ends ([endRuleEdit]); null otherwise.
     */
    var ruleEditBase by mutableStateOf<LayerSet?>(null)
        private set
    private var lastRulePreviewMs = 0L
    /** Draw the rules' outlines over the frame (as the phone's overlay does). */
    var showOutlines by mutableStateOf(true)
        private set
    /** The side panel's tab: 0 = layers, 1 = suppliers. */
    var sideTab by mutableStateOf(0)

    // ── Edit mode (the phone's: select a region, give it a time window, cut / isolate / label it) ─────────
    var editMode by mutableStateOf(false)
        private set
    /** The selected region, or null. */
    var pendingBox by mutableStateOf<LayerEdits.Selection?>(null)
        private set
    /** The selection's window, µs relative to the first event; -1 when none is set. */
    var pendingT0 by mutableStateOf(-1L)
        private set
    var pendingT1 by mutableStateOf(-1L)
        private set
    /** What the selection is (cluster size, box), or why nothing was selected. */
    var pendingInfo by mutableStateOf("")
        private set
    /**
     * The tap's keyframe time ([LayerEdits.keyTimeFor] of the frame it was made on), -1 without a selection: a
     * commit puts its keyframe there and "＋关键帧" adds it there, even after stepping on before pressing it.
     */
    private var pendingKeyUs = -1L
    /** Whether the selection was made in the B view: a follow of its track looks at that view. */
    private var pendingViewB = false
    /** The window the selection's shape was measured over (the frame's accumulation window). */
    private var pendingTapWindowUs = FOLLOW_WINDOW_US
    /** Where each committed tap was made ([KeyframeTracker.TapView]), by its track's rule id: what a follow looks at. */
    private val tapViews = HashMap<Int, KeyframeTracker.TapView>()

    // ── Suppliers ─────────────────────────────────────────────────────────
    /** The `tools` folder with `suppliers.json`, when one was found. */
    val toolsDir: File? = SupplierManifest.toolsDir()
    /** The Python suppliers the manifest lists. */
    var supplierSpecs by mutableStateOf<List<SupplierManifest.Spec>>(emptyList())
        private set
    /** Why the manifest could not be read, or null. */
    var supplierManifestProblem by mutableStateOf<String?>(null)
        private set
    /** The supplier run on show (running or finished), or null. */
    var supplierRun by mutableStateOf<SupplierRun?>(null)
        private set
    /** What `python` turned out to be (path, version, numpy), once probed. */
    var pythonInfo by mutableStateOf<String?>(null)
        private set

    init {
        reloadSuppliers()
    }

    // ── MLPF verdict cache ────────────────────────────────────────────────
    /**
     * The recording's cached MLPF logits ([MlpfLogitCache]), handed to the engine so that its MLPF noise rules read
     * their verdicts instead of computing them (the same verdicts); null when there is none or it is stale.
     */
    var mlpfCache by mutableStateOf<MlpfLogitCache?>(null)
        private set
    /** Progress 0..1 while the cache is being built, else null. */
    var mlpfCacheProgress by mutableStateOf<Float?>(null)
        private set
    @Volatile private var mlpfCacheCancelled = false

    /** Where the open recording's cache is or would be written. */
    val mlpfCacheTarget: File? get() = raw?.let { MlpfLogitCache.fileFor(it, cacheDir()) }

    /** Bytes the open recording's cache takes (two per event). */
    val mlpfCacheBytes: Long get() = index?.let { MlpfLogitCache.expectedBytes(it) } ?: 0L

    /** True when an enabled rule is an MLPF noise rule: those are the verdicts the cache saves computing. */
    val usesMlpf: Boolean get() = layerSet?.rules?.any { it.enabled && it is LayerRule.Noise && !it.isBaf } == true

    // ── Playback rate ─────────────────────────────────────────────────────
    /** Recording time over wall time while playing (the last two seconds), else null: 1.0 keeps up at 1×. */
    var playRate by mutableStateOf<Float?>(null)
        private set
    private val rateMeter = RateMeter()

    // ── Status ────────────────────────────────────────────────────────────
    /** What the last action did or why it failed. */
    var notice by mutableStateOf("打开一个 EVT3 RAW 文件：按钮、Ctrl+O，或把文件拖进窗口")
        private set

    /** Events per layer of the current segment (since the last seek), from the engine's slice tap. */
    val layerCounts = LayerCounter()

    /** Input and kept events of the current segment (the engine's own counters). */
    val layerStats: LayerFilterStats? get() = engine?.layerStats

    /** Time (decoder µs) of the last still frame the engine finished presenting; for scripts and tests. */
    @Volatile var lastStillFrameUs: Long = -1L
        private set
    /** Still frames finished since the recording was opened; a refresh of the same frame counts too. */
    @Volatile var stillFrames: Long = 0L
        private set

    // ── Opening and closing ───────────────────────────────────────────────

    fun open(file: File) {
        close()
        val token = Any()
        openToken = token
        val g = EvLayersCli.geometryOf(file, null)
        val p = DesktopPresenter(g.width, g.height).also {
            it.colorByLayer = colorByLayer
            it.mode = mode
        }
        val e = PlaybackEngine(file, p, listenerFor(token), mlpfDenoiser = null, geometry = g).also {
            it.speed = speed
            it.layersApplied = layersApplied
            it.sliceTap = layerCounts
        }
        raw = file
        geometry = g
        presenter = p
        engine = e
        updatePreroll()
        indexProgress = 0f
        notice = "正在建立时间索引…"
        Thread({
            var lastPercent = -1
            val built = runCatching {
                Evt3TimeIndex.loadOrBuild(
                    file,
                    onProgress = { f ->
                        val percent = (f * 100).toInt()
                        if (percent != lastPercent) {
                            lastPercent = percent
                            post { if (openToken === token) indexProgress = f }
                        }
                    },
                    isCancelled = { openToken !== token }
                )
            }
            val idx = built.getOrNull()
            val sidecar = if (idx != null) Sidecars.find(file) else null
            val loaded = if (idx != null && sidecar != null) runCatching { Sidecars.load(sidecar, idx.firstEventUs) } else null
            // An MLPF cache built earlier (and still matching this RAW, index, sensor and model) is used right away.
            val cache = if (idx != null) runCatching { MlpfLogitCache.open(MlpfLogitCache.fileFor(file, cacheDir()), file, idx, g) }.getOrNull() else null
            post {
                if (openToken === token) onIndexReady(file, idx, built.exceptionOrNull(), sidecar, loaded, cache) else cache?.close()
            }
        }, "evt-index").apply { isDaemon = true; start() }
    }

    private fun onIndexReady(
        file: File,
        idx: Evt3TimeIndex?,
        error: Throwable?,
        sidecar: File?,
        loaded: Result<LayerSet>?,
        cache: MlpfLogitCache?
    ) {
        indexProgress = null
        if (idx == null) {
            notice = if (error != null) "建立索引失败：${error.message ?: error.javaClass.simpleName}" else "索引已取消"
            return
        }
        index = idx
        engine?.index = idx
        if (cache != null) {
            mlpfCache = cache
            engine?.mlpfCache = cache
        }
        timeline.reset(idx.durationUs)
        stats.open(file, idx, geometry)
        val set = loaded?.getOrNull()
        sidecarFile = if (set != null) sidecar else null
        install(set ?: LayerSet(baseEventTsUs = idx.firstEventUs), markDirty = false)
        notice = when {
            loaded == null -> "没有图层文件；保存时写到 ${Sidecars.defaultTarget(file).name}"
            set == null -> "图层文件 ${sidecar?.name} 读不了：${loaded.exceptionOrNull()?.message}"
            else -> "图层文件 ${sidecar?.name}：${set.layers.size} 层，${set.rules.size} 条规则"
        } + if (cache != null) "；MLPF 判定缓存在用" else ""
        // First frame: one window into the recording, so it is a full accumulation.
        seekRel(windowUs)
    }

    /** Stops playback and forgets the recording (unsaved edits are the caller's business). */
    fun close() {
        openToken = null
        autoCancelled = true
        mlpfCacheCancelled = true
        stats.close()
        timeline.reset(0L)
        // A scrub that was going on would otherwise keep ignoring the next recording's positions.
        scrubbing = false
        engine?.let {
            it.sliceTap = null
            it.stop()
        }
        engine = null
        // Closed only once the engine, which reads it, has stopped.
        mlpfCache?.close()
        mlpfCache = null
        mlpfCacheProgress = null
        playRate = null
        presenter = null
        raw = null
        index = null
        indexProgress = null
        layerSet = null
        sidecarFile = null
        dirty = false
        undoStack.clear()
        canUndo = false
        redoStack.clear()
        canRedo = false
        positionRelUs = 0L
        isPlaying = false
        lastStillFrameUs = -1L
        stillFrames = 0L
        selectedLayerId = 0
        selectedRuleId = 0
        ruleEditBase = null
        editMode = false
        pendingBox = null
        pendingT0 = -1L
        pendingT1 = -1L
        pendingInfo = ""
        pendingKeyUs = -1L
        deferredSelection = null
        tapViews.clear()
        supplierRun?.let { run -> if (run.status == SupplierRun.Status.RUNNING) run.process?.cancel() }
        supplierRun = null
    }

    private fun listenerFor(token: Any) = object : PlaybackEngine.Listener {
        override fun onPosition(timestampUs: Long) {
            // A frame job (seek or step while paused) reports its target once, when the frame is complete.
            val playing = engine?.isPlaying == true
            if (openToken === token && !playing) {
                lastStillFrameUs = timestampUs
                stillFrames++
            }
            val rate = if (playing) rateMeter.sample(System.nanoTime(), timestampUs) else null
            post {
                val idx = index
                // A report made while playing that arrives after the pause would move the position back.
                if (openToken === token && idx != null && !scrubbing && !(playing && !isPlaying)) {
                    positionRelUs = (timestampUs - idx.firstEventUs).coerceIn(0L, idx.durationUs)
                }
                if (openToken === token) playRate = if (isPlaying) rate else null
                // A tap that waited for this frame runs now (it waits again if yet another job has started).
                val e = engine
                if (openToken === token && e != null && e.frameReady && !e.isPlaying) {
                    deferredSelection?.let { selection ->
                        deferredSelection = null
                        selection()
                    }
                }
            }
        }

        override fun onFinished() {
            post {
                if (openToken === token) {
                    isPlaying = false
                    playRate = null
                }
            }
        }
    }

    // ── Transport ─────────────────────────────────────────────────────────

    fun togglePlay() {
        val e = engine ?: return
        if (index == null) return
        rateMeter.reset()
        // A tap still waiting for a frame does not carry over to playback, nor to the frame playback stops at.
        dropDeferredSelection()
        if (e.isPlaying) {
            e.pause()
            isPlaying = false
            playRate = null
            // The last report can be up to ~100 ms (times the speed) behind the frame on screen; the engine's own
            // position is that frame's, so steps, [ ] and the timeline go on from there. (Paused during a seek's
            // pre-roll, the engine presents the seek's frame instead: its intended position is that one.)
            val idx = index
            val at = e.intendedPositionUs
            if (idx != null && at >= 0) positionRelUs = (at - idx.firstEventUs).coerceIn(0L, idx.durationUs)
        } else {
            e.play()
            isPlaying = true
        }
    }

    /** Jumps to [relUs] after the first event; playing continues from there, paused shows that frame. */
    fun seekRel(relUs: Long) {
        val e = engine ?: return
        val idx = index ?: return
        val rel = relUs.coerceIn(0L, idx.durationUs)
        positionRelUs = rel
        rateMeter.reset()
        // A tap still waiting for the old frame does not carry over to another one.
        dropDeferredSelection()
        e.seekTo(idx.firstEventUs + rel)
    }

    /** Paused only: the frame [deltaUs] away. */
    fun step(deltaUs: Long) {
        if (isPlaying) return
        seekRel(positionRelUs + deltaUs)
    }

    /** A drag on the timeline: seeks at most every [SCRUB_MIN_INTERVAL_MS], and always on release. */
    fun scrub(relUs: Long, released: Boolean) {
        // A release always ends the scrub, even one that arrives while the next recording's index is still loading.
        if (released) scrubbing = false
        val idx = index ?: return
        val rel = relUs.coerceIn(0L, idx.durationUs)
        positionRelUs = rel
        scrubbing = !released
        dropDeferredSelection()
        val nowMs = System.currentTimeMillis()
        if (released || nowMs - lastScrubSeekMs >= SCRUB_MIN_INTERVAL_MS) {
            lastScrubSeekMs = nowMs
            rateMeter.reset()
            engine?.seekTo(idx.firstEventUs + rel)
        }
    }

    /** Zooms the timeline by [factor] (> 1: in) about the playhead, or about the view's centre when it is off view. */
    fun zoomTimeline(factor: Double) {
        if (index == null) return
        timeline.zoomAbout(positionRelUs.toDouble(), factor)
    }

    fun changeSpeed(value: Float) {
        speed = value
        engine?.speed = value
    }

    // ── View ──────────────────────────────────────────────────────────────

    fun toggleAb() {
        layersApplied = !layersApplied
        engine?.layersApplied = layersApplied
        refreshFrame()
    }

    /** Layer colours travel with the events, so a still frame is presented again to pick them up. */
    fun toggleColorByLayer() {
        colorByLayer = !colorByLayer
        presenter?.colorByLayer = colorByLayer
        refreshFrame()
    }

    fun changeMode(value: DesktopPresenter.Mode) {
        mode = value
        presenter?.mode = value
        updatePreroll()
        refreshFrame()
    }

    fun changeWindow(value: Long) {
        windowUs = value.coerceAtLeast(1_000L)
        updatePreroll()
        refreshFrame()
    }

    /** A still frame must reach back over its whole window (or the time surface's horizon). */
    private fun updatePreroll() {
        val reach = if (mode == DesktopPresenter.Mode.TIME_SURFACE) DesktopPresenter.MAX_AGE_MS * 1_000L else windowUs + MAX_FADE_US
        engine?.framePrerollUs = maxOf(PlaybackEngine.FRAME_PREROLL_US, reach)
    }

    private fun refreshFrame() {
        val e = engine ?: return
        if (!e.isPlaying) e.refreshFrame()
    }

    /**
     * The window and fade for a frame drawn now: the still-frame window while paused; while playing, at least two
     * display periods of recording time with one period of fade, as the phone's renderer does against holes.
     */
    fun frameWindow(framePeriodNs: Long): Pair<Long, Long> {
        if (!isPlaying) return windowUs to 0L
        val periodUs = (framePeriodNs / 1_000L * speed).toLong().coerceAtLeast(1L)
        return maxOf(windowUs, 2 * periodUs) to periodUs.coerceIn(8_000L, MAX_FADE_US)
    }

    // ── Layer set ─────────────────────────────────────────────────────────

    private fun install(set: LayerSet, markDirty: Boolean) {
        val previous = layerSet
        layerSet = set
        if (markDirty) dirty = true
        if (selectedRuleId != 0 && set.rules.none { it.id == selectedRuleId }) selectedRuleId = 0
        stats.update(set, mlpfCache)
        val e = engine ?: return
        e.layers = set
        presenter?.setLayerPalette(LayerPalette.of(set))
        if (!e.isPlaying) {
            e.refreshFrame()
        } else if (set.isStateful && previous?.isStateful != true) {
            // A stateful rule appearing mid-play would start from an empty surface; seeking to "now" replays the warm-up.
            e.seekTo(e.intendedPositionUs)
        }
    }

    /** Installs [next] as an undoable edit. */
    fun apply(next: LayerSet) {
        // A rule drag still going on becomes its own edit first.
        endRuleEdit()
        val current = layerSet ?: return
        if (next == current) return
        pushUndo(current)
        install(next, markDirty = true)
    }

    /** [set] onto the undo stack; a new edit ([keepRedo] false) also drops what could be redone. */
    private fun pushUndo(set: LayerSet, keepRedo: Boolean = false) {
        undoStack.addFirst(set)
        while (undoStack.size > UNDO_DEPTH) undoStack.removeLast()
        canUndo = true
        if (!keepRedo && redoStack.isNotEmpty()) {
            redoStack.clear()
            canRedo = false
        }
    }

    fun undo() {
        // During a drag, undo cancels it: back to the set from before the drag, without touching the stacks.
        ruleEditBase?.let { base ->
            ruleEditBase = null
            install(base, markDirty = false)
            return
        }
        val previous = undoStack.removeFirstOrNull() ?: return
        canUndo = undoStack.isNotEmpty()
        layerSet?.let {
            redoStack.addFirst(it)
            while (redoStack.size > UNDO_DEPTH) redoStack.removeLast()
            canRedo = true
        }
        if (previous.layer(selectedLayerId) == null) selectedLayerId = 0
        install(previous, markDirty = true)
    }

    /** Brings back the last undone edit (Ctrl+Y); nothing during a rule drag or after a new edit since the undo. */
    fun redo() {
        if (ruleEditBase != null) return
        val next = redoStack.removeFirstOrNull() ?: return
        canRedo = redoStack.isNotEmpty()
        layerSet?.let { pushUndo(it, keepRedo = true) }
        if (next.layer(selectedLayerId) == null) selectedLayerId = 0
        install(next, markDirty = true)
    }

    fun setLayerVisible(id: Int, visible: Boolean) {
        layerSet?.let { apply(it.withLayerVisible(id, visible)) }
    }

    fun setBaseVisible(visible: Boolean) {
        layerSet?.let { apply(it.withBaseVisible(visible)) }
    }

    fun solo(id: Int) {
        layerSet?.let { apply(it.solo(id)) }
    }

    fun showAll() {
        layerSet?.let { apply(it.showAll()) }
    }

    fun renameLayer(id: Int, name: String) {
        val trimmed = name.trim()
        if (trimmed.isEmpty()) return
        layerSet?.let { apply(it.withLayerRenamed(id, trimmed)) }
    }

    fun deleteLayer(id: Int) {
        if (selectedLayerId == id) selectedLayerId = 0
        layerSet?.let { apply(it.withoutLayer(id)) }
    }

    /** Picks [id] in the list (again: unpicks it); 0 picks nothing. A picked rule of another layer is unpicked. */
    fun selectLayer(id: Int) {
        selectedLayerId = if (selectedLayerId == id || layerSet?.layer(id) == null) 0 else id
        if (selectedRule?.layerId != selectedLayerId) selectedRuleId = 0
    }

    // ── Existing rules (the timeline's grips and the rule card; the spans come from the core's LayerEdits) ─────

    /** The picked rule as the set on show has it, or null. */
    val selectedRule: LayerRule? get() = if (selectedRuleId == 0) null else layerSet?.rules?.firstOrNull { it.id == selectedRuleId }

    /**
     * Picks rule [id] and its layer; an id the set does not have unpicks the rule and keeps the layer. With [reveal]
     * a rule off the timeline's view is brought into it.
     */
    fun selectRule(id: Int, reveal: Boolean = false) {
        val set = layerSet ?: return
        val rule = set.rules.firstOrNull { it.id == id }
        if (rule == null) {
            selectedRuleId = 0
            return
        }
        selectedRuleId = id
        if (set.layer(rule.layerId) != null) selectedLayerId = rule.layerId
        if (reveal && index != null) {
            val a = LaneModel.clamp(rule.t0Us, durationUs)
            val b = LaneModel.clamp(rule.t1Us, durationUs)
            val v = timeline.viewport
            if (b < v.startUs || a > v.endUs) {
                timeline.viewport = v.showing(a, b, 0.1)
                if (isPlaying) timeline.follow = false
            }
        }
    }

    /** A drag of a rule on the timeline begins: the set now is what [endRuleEdit] makes the undo step of. */
    fun beginRuleEdit() {
        if (ruleEditBase == null) ruleEditBase = layerSet
    }

    /**
     * One step of a rule drag: [rule] in place of the rule with its id in the set from before the drag, on show at
     * once (lanes, B view); a paused frame is presented again at most every [SCRUB_MIN_INTERVAL_MS], or not at all
     * when [refreshFrame] is false (the caller scrubs, which presents it). The census waits for the drag to end.
     */
    fun previewRule(rule: LayerRule, refreshFrame: Boolean = true) {
        val base = ruleEditBase ?: return
        if (base.rules.none { it.id == rule.id }) return
        val next = base.withRuleReplaced(rule)
        if (next == layerSet) return
        layerSet = next
        val e = engine ?: return
        e.layers = next
        if (refreshFrame && !e.isPlaying) {
            val nowMs = System.currentTimeMillis()
            if (nowMs - lastRulePreviewMs >= SCRUB_MIN_INTERVAL_MS) {
                lastRulePreviewMs = nowMs
                e.refreshFrame()
            }
        }
    }

    /** The drag ends: what it made is one undoable edit (nothing when the rule is back where it was). */
    fun endRuleEdit() {
        val base = ruleEditBase ?: return
        ruleEditBase = null
        val now = layerSet ?: return
        if (now == base) {
            // The engine may hold a step of the drag.
            install(base, markDirty = false)
            return
        }
        pushUndo(base)
        install(now, markDirty = true)
        selectedRule?.let { notice = "规则 #${it.id} → ${ruleSpanText(it, durationUs)}" }
    }

    fun setRuleEnabled(id: Int, enabled: Boolean) {
        val set = layerSet ?: return
        if (set.rules.none { it.id == id }) return
        apply(set.withRuleEnabled(id, enabled))
        notice = "规则 #$id " + if (enabled) "已启用" else "已停用（不再分层，图层还在）"
    }

    fun deleteRule(id: Int) {
        val set = layerSet ?: return
        if (set.rules.none { it.id == id }) return
        apply(set.withoutRule(id))
        notice = "已删除规则 #$id（Ctrl+Z 撤销）"
    }

    /** The picked rule starts at the frame on screen, or as near as it can. */
    fun setRuleStartHere() = retimeSelected { LayerEdits.withStart(it, positionRelUs, durationUs) }

    /** The picked rule ends at the frame on screen, or as near as it can. */
    fun setRuleEndHere() = retimeSelected { LayerEdits.withEnd(it, positionRelUs, durationUs) }

    private fun retimeSelected(change: (LayerRule) -> LayerRule) {
        val set = layerSet ?: return
        val rule = selectedRule ?: return
        val next = change(rule)
        if (next === rule) {
            notice = "规则 #${rule.id} 没有变：${retimeLimit(rule)}"
            return
        }
        apply(set.withRuleReplaced(next))
        notice = "规则 #${rule.id} → ${ruleSpanText(next, durationUs)}"
    }

    fun toggleOutlines() {
        showOutlines = !showOutlines
    }

    // ── Edit mode ─────────────────────────────────────────────────────────

    /** Enters or leaves edit mode; entering pauses playback, leaving drops the selection (as on the phone). */
    fun toggleEditMode() {
        if (!editMode && index == null) return
        editMode = !editMode
        if (editMode && isPlaying) togglePlay()
        if (!editMode) clearPending()
    }

    /**
     * Selects the cluster under sensor pixel ([x], [y]) in the frame on screen: [ClusterSelector] on the engine's
     * activity map, over the pixels whose last event is at most one window old (what the still frame shows; the
     * phone uses its renderer's 40 ms). Pauses playback first.
     */
    fun selectAt(x: Int, y: Int) {
        if (!editMode) return
        val e = engine ?: return
        if (e.isPlaying) togglePlay()
        if (deferUntilFrameReady(e) { selectAt(x, y) }) return
        val nowUs = e.positionUs
        if (nowUs < 0) return
        val window = windowUs.toInt()
        val sel = ClusterSelector.selectAt(e.activity, x, y, nowUs.toInt(), window)
        if (sel == null) {
            pendingInfo = LayerEdits.emptyTapText(layerSet, selectedLayerId, selectedRuleId, layersApplied, window.toLong())
            return
        }
        setPending(LayerEdits.Selection.of(sel), sel.summary(), nowUs)
    }

    /** Selects the half-open box (a marquee); it becomes a box rule, without a shape. */
    fun selectBox(x0: Int, y0: Int, x1: Int, y1: Int) {
        if (!editMode) return
        val e = engine ?: return
        if (e.isPlaying) togglePlay()
        if (deferUntilFrameReady(e) { selectBox(x0, y0, x1, y1) }) return
        val nowUs = e.positionUs
        if (nowUs < 0 || x1 <= x0 || y1 <= y0) return
        val n = ClusterSelector.countActive(e.activity, x0, y0, x1, y1, nowUs.toInt(), windowUs.toInt())
        setPending(
            LayerEdits.Selection(x0, y0, x1, y1),
            String.format(Locale.US, "框选 %d×%d @ (%d,%d) · 当前 %,d 活跃像素", x1 - x0, y1 - y0, x0, y0, n),
            nowUs
        )
    }

    /**
     * A tap or marquee made while the frame on screen is still being presented (a refresh after an edit, a seek) waits
     * for it (2026-11-28): the engine clears the activity map when a job starts and fills it as it presents, so a tap
     * read then saw part of the frame, or none of it. It runs when the engine reports the frame complete; a seek or
     * scrub of the user's in between drops it. True when [selection] was deferred.
     */
    private fun deferUntilFrameReady(e: PlaybackEngine, selection: () -> Unit): Boolean {
        if (e.frameReady) return false
        deferredSelection = selection
        // The previous selection is not what this click asked for: ✂ or ＋关键帧 meanwhile must not commit it.
        pendingBox = null
        pendingKeyUs = -1L
        pendingInfo = WAITING_FOR_FRAME
        return true
    }

    /** A tap or marquee waiting for the frame ([deferUntilFrameReady]); null when none waits. */
    private var deferredSelection: (() -> Unit)? = null

    /** Drops a tap still waiting for its frame (a seek, scrub or play of the user's), and the status line's promise of it. */
    private fun dropDeferredSelection() {
        if (deferredSelection == null) return
        deferredSelection = null
        if (pendingInfo == WAITING_FOR_FRAME) pendingInfo = ""
    }

    /** True while a tap or marquee waits for the frame on screen to be complete. */
    val selectionDeferred: Boolean get() = deferredSelection != null

    /** [nowUs]: the engine's position the selection was made at (absolute µs, as the activity map holds them). */
    private fun setPending(box: LayerEdits.Selection, info: String, nowUs: Long) {
        pendingBox = box
        pendingInfo = info
        // From the engine's own position, the one the selection was measured at (not a position posted earlier).
        pendingKeyUs = LayerEdits.keyTimeFor(nowUs - (index?.firstEventUs ?: 0L), windowUs)
        pendingTapWindowUs = windowUs.toInt()
        pendingViewB = layersApplied
        if (pendingT0 < 0) {
            val t0 = LayerEdits.defaultWindowStart(positionRelUs)
            setPendingWindow(t0, t0 + LayerEdits.DEFAULT_WINDOW_US)
        }
    }

    private fun setPendingWindow(t0: Long, t1: Long) {
        val (a, b) = LayerEdits.clampWindow(t0, t1, durationUs)
        pendingT0 = a
        pendingT1 = b
    }

    // The window buttons are the core's (LayerEdits), the same the phone's edit row calls.

    /** The window keeps its start (or takes the default one) and gets [lengthUs]. */
    fun setPendingWindowLength(lengthUs: Long) {
        if (index == null) return
        setPendingWindow(LayerEdits.windowOfLength(pendingT0, positionRelUs, lengthUs))
    }

    /** The window starts at the frame on screen; a later end is kept, else it ends 10 ms after. */
    fun setPendingStartHere() {
        if (index == null) return
        setPendingWindow(LayerEdits.windowStartingAt(positionRelUs, pendingT1))
    }

    /** The window ends at the frame on screen; the start is kept at least 10 ms before, else one pre-roll before. */
    fun setPendingEndHere() {
        if (index == null) return
        setPendingWindow(LayerEdits.windowEndingAt(positionRelUs, pendingT0))
    }

    /** The window keeps its start (or takes the default one) and runs to the end of the recording. */
    fun setPendingToEnd() {
        if (index == null) return
        setPendingWindow(LayerEdits.windowToEnd(pendingT0, positionRelUs, durationUs))
    }

    private fun setPendingWindow(window: Pair<Long, Long>) = setPendingWindow(window.first, window.second)

    /** The window from the timeline (an edge dragged, a range drawn), clamped as every other window is. */
    fun setPendingWindowRange(t0Us: Long, t1Us: Long) {
        if (index == null || !editMode) return
        setPendingWindow(t0Us, t1Us)
    }

    fun clearPending() {
        pendingBox = null
        pendingT0 = -1L
        pendingT1 = -1L
        pendingInfo = ""
        pendingKeyUs = -1L
        // ✕ (and leaving edit mode) also drops a click still waiting for its frame.
        deferredSelection = null
    }

    /** Commits the selection over its window as a new layer ([LayerEdits.commit]), one undoable edit. */
    fun commit(kind: LayerEdits.Commit) {
        val set = layerSet ?: return
        val box = pendingBox
        if (box == null || pendingT0 < 0) {
            pendingInfo = "先点选或框选一个区域"
            return
        }
        val t0 = pendingT0
        val t1 = pendingT1
        val result = LayerEdits.commit(set, box, t0, t1, kind, keyUs = if (pendingKeyUs >= 0) pendingKeyUs else t0)
        selectedLayerId = result.layerId
        // The new rule is the picked one: "＋关键帧", "－关键帧" and "跟踪" act on the picked rule before the layer's,
        // and a rule picked earlier (by a follow, on the timeline) would otherwise still be the target.
        selectedRuleId = result.rule.id
        val committed = result.rule
        if (committed is LayerRule.Track) {
            tapViews[committed.id] = KeyframeTracker.TapView(
                committed.id, result.layerId, set, pendingViewB, pendingTapWindowUs, committed.keys.single()
            )
        }
        clearPending()
        apply(result.set)
        val what = when (kind) {
            LayerEdits.Commit.CUT -> "剪掉"
            LayerEdits.Commit.ISOLATE -> "隔离"
            LayerEdits.Commit.LABEL -> "标注"
        }
        notice = String.format(
            Locale.US, "%s → 层 %d（%s，%.3f–%.3f s）", what, result.layerId,
            if (result.rule is LayerRule.Track) "按形状" else "框", t0 / 1e6, t1 / 1e6
        )
    }

    /** The track the pending selection would become a keyframe of ([LayerEdits.keyTarget]), or null. */
    val keyTarget: LayerRule.Track? get() = layerSet?.let { LayerEdits.keyTarget(it, selectedLayerId, selectedRuleId) }

    /**
     * Adds the pending selection to the selected track as a keyframe in the middle of the window it was tapped on
     * ([LayerEdits.addKey]), one undoable edit: a few taps on a moving object make a cut that follows it. Right after a
     * tap is committed its layer is selected, so stepping on and tapping the object again is all it takes.
     */
    fun addKey() {
        val set = layerSet ?: return
        val box = pendingBox
        val track = keyTarget
        if (box == null || track == null) {
            pendingInfo = if (box == null) "先点选或框选一个区域" else "先选中一条轨迹（点选提交的层，或时间线上的一条轨迹）"
            return
        }
        // The frame the shape was measured on, not the one on screen now (the selection survives stepping on).
        val t = if (pendingKeyUs >= 0) pendingKeyUs else LayerEdits.keyTimeFor(positionRelUs, windowUs)
        val result = LayerEdits.addKey(set, track, box, t, holdUs = (windowUs / 2).coerceAtLeast(1L), replaceWithinUs = windowUs / 2)
        selectedLayerId = result.layerId
        selectedRuleId = result.rule.id
        clearPending()
        apply(result.set)
        val keys = (result.rule as LayerRule.Track).keys
        notice = String.format(
            Locale.US, "关键帧 → 层 %d：共 %d 帧，这一帧在 %.3f s（%.3f–%.3f s）",
            result.layerId, keys.size, t / 1e6, result.rule.t0Us / 1e6, result.rule.t1Us / 1e6
        )
    }

    /**
     * Removes the selected track's keyframe nearest to the frame on screen (its measurement time, within one follow
     * step), one undoable edit ([LayerEdits.removeKey]): the way to drop one bad step of a follow and keep the rest.
     */
    fun removeKey() {
        val set = layerSet ?: return
        val track = keyTarget
        if (track == null) {
            pendingInfo = "先选中一条轨迹（点选提交的层，或时间线上的一条轨迹）"
            return
        }
        // The keyframe whose shape the overlay draws at the frame on screen (the nearest one, ties to the later).
        val t = positionRelUs
        val result = LayerEdits.removeKey(set, track, t, FOLLOW_STEP_US)
        if (result == null) {
            notice = if (track.keys.size < 2) "这条轨迹只有一个关键帧，不能再删" else
                String.format(Locale.US, "%.3f s 附近 %d ms 内没有这条轨迹的关键帧", t / 1e6, FOLLOW_STEP_US / 1000)
            return
        }
        val left = (result.rule as LayerRule.Track).keys
        val removed = track.keys.first { k -> left.none { it == k } }
        // The tap's record stays with the track: moved onto the nearest keyframe left when its own one goes.
        tapViews[track.id]?.let { tap ->
            if (tap.key == removed || removed in tap.also) {
                val survivor = left.minByOrNull { Math.abs(it.tUs - removed.tUs) }!!
                tapViews[track.id] = tap.alsoMatching(survivor)
            }
        }
        selectedLayerId = result.layerId
        selectedRuleId = result.rule.id
        apply(result.set)
        notice = String.format(
            Locale.US, "删掉关键帧 → 层 %d：去掉 %.3f s 那一帧，还剩 %d 帧（%.3f–%.3f s 不变）",
            result.layerId, removed.tUs / 1e6, left.size, result.rule.t0Us / 1e6, result.rule.t1Us / 1e6
        )
    }

    /**
     * Jumps to the selected track's next ([direction] > 0) or previous keyframe: the frame at its time, where the
     * overlay draws that keyframe's shape and "－关键帧" or a new tap + "＋关键帧" act on exactly it.
     */
    fun seekToKey(direction: Int) {
        val track = keyTarget ?: return
        val now = positionRelUs
        val key = if (direction > 0) track.keys.firstOrNull { it.tUs > now } else track.keys.lastOrNull { it.tUs < now }
        if (key == null) {
            notice = if (direction > 0) "后面没有这条轨迹的关键帧了" else "前面没有这条轨迹的关键帧了"
            return
        }
        seekRel(key.tUs)
        val i = track.keys.indexOf(key)
        notice = String.format(Locale.US, "关键帧 %d / %d：%.3f s", i + 1, track.keys.size, key.tUs / 1e6)
    }

    /** True while [followSelectedTrack] runs; a second call cancels it. */
    var followRunning by mutableStateOf(false)
        private set
    @Volatile private var followCancelled = false

    /**
     * Follows the selected track's object from its last keyframe to the track's end ([KeyframeTracker.follow], in the
     * background: 40 ms windows every 40 ms, the phone's tap window) and adds every step as a keyframe, one undoable
     * edit. So a tap committed over a window, then "follow", gives a cut that moves with the object for that window.
     * It looks at the view the object was tapped in ([KeyframeTracker.View.forFollow]): in a B view that hides other
     * objects and the noise, those stay out of the follow too. A second call while it runs cancels it; when the track
     * changed meanwhile (undone, retimed, given a keyframe) the result is dropped, not merged into what is there now.
     */
    fun followSelectedTrack() {
        if (followRunning) {
            followCancelled = true
            return
        }
        val file = raw ?: return
        val idx = index ?: return
        val set = layerSet ?: return
        val track = LayerEdits.keyTarget(set, selectedLayerId, selectedRuleId)
        if (track == null) {
            notice = "先选中一条轨迹（点选提交的层，或时间线上的一条轨迹）"
            return
        }
        followRunning = true
        followCancelled = false
        val tap = tapViews[track.id]?.takeIf { it.matches(track) }
        val view = KeyframeTracker.View.forFollow(set, track, layersApplied, tap, mlpfCache)
        // The window the last keyframe's shape was measured over: the tap's when it is the committed one, else the
        // shorter of the frame's window and the follow's (a later tap, or an earlier follow's step).
        val keyWindow = if (tap != null && track.keys.last() == tap.key) tap.windowUs else minOf(windowUs.toInt(), FOLLOW_WINDOW_US)
        // The same for the first keyframe, which a walk back starts from.
        val firstKeyWindow = if (tap != null && track.keys.first() == tap.key) tap.windowUs else minOf(windowUs.toInt(), FOLLOW_WINDOW_US)
        notice = String.format(
            Locale.US, "正在跟踪层 %d 的物体，到 %.3f s，看%s…（再点一次取消）", track.layerId, track.t1Us / 1e6, view.label
        )
        val token = openToken
        val g = geometry
        Thread({
            val started = System.nanoTime()
            // Where it has got to, at most every quarter second (a step is a few ms on a quiet stretch).
            var shownAt = 0L
            val progress = { tRel: Long, keys: Int, back: Boolean ->
                val now = System.nanoTime()
                if (now - shownAt > 250_000_000L) {
                    shownAt = now
                    post {
                        if (followRunning && openToken === token) notice = String.format(
                            Locale.US, "正在跟踪层 %d：%s %.2f s（%s %.2f s），%d 个关键帧，看%s…（再点一次取消）",
                            track.layerId, if (back) "往回到" else "已到", tRel / 1e6, if (back) "起点" else "终点",
                            (if (back) track.t0Us else track.t1Us) / 1e6, keys, view.label
                        )
                    }
                }
            }
            val outcome = runCatching {
                KeyframeTracker.follow(
                    file, idx, g, track, FOLLOW_WINDOW_US, FOLLOW_STEP_US, view = view, keyWindowUs = keyWindow, firstKeyWindowUs = firstKeyWindow, onStep = progress
                ) {
                    followCancelled || openToken !== token
                }
            }
            val seconds = (System.nanoTime() - started) / 1e9
            post {
                followRunning = false
                if (openToken !== token) return@post
                val run = outcome.getOrElse { e ->
                    notice = "跟踪失败：${e.message ?: e.javaClass.simpleName}"
                    return@post
                }
                // The set may have changed meanwhile. Rules are immutable, so the same object means the same track: a
                // track undone and committed again under the same id, retimed or given a keyframe is another one, and
                // the steps (measured from the old one's last keyframe) are dropped rather than merged into it.
                val current = layerSet ?: return@post
                val now = current.rules.firstOrNull { it.id == track.id }
                if (now !== track) {
                    notice = "跟踪的结果没有加上：跟踪期间这条轨迹改过了（撤销、改时间或加了关键帧），请重新跟踪"
                    return@post
                }
                // Cancelled (often because it drifted): nothing it found is added.
                if (run.stop == KeyframeTracker.Stop.CANCELLED || run.backStop == KeyframeTracker.Stop.CANCELLED) {
                    notice = "跟踪已取消，没有加关键帧"
                    return@post
                }
                if (run.steps.isEmpty()) {
                    notice = "跟踪：没有新的关键帧（往后 ${run.stop.label}${run.backStop?.let { "，往回 ${it.label}" } ?: ""}）"
                    return@post
                }
                val result = LayerEdits.addKeys(current, track, run.steps, holdUs = FOLLOW_WINDOW_US / 2L)
                selectedLayerId = result.layerId
                selectedRuleId = track.id
                apply(result.set)
                val skipped = if (run.coasted > 0) "（其间 ${run.coasted} 步没接上，按预测跳过）" else ""
                val back = when {
                    run.backSteps > 0 -> "，其中 ${run.backSteps} 个在原来的第一帧之前（往回 ${run.backStop?.label}）"
                    run.backStop != null && run.backStop != KeyframeTracker.Stop.END -> "（往回没有接上：${run.backStop?.label}）"
                    else -> ""
                }
                val keys = (result.rule as LayerRule.Track).keys
                notice = String.format(
                    Locale.US, "跟踪 → 层 %d：加了 %d 个关键帧%s%s，%.3f–%.3f s（往后 %s，看%s，用时 %.1f s）",
                    result.layerId, run.steps.size, skipped, back, keys.first().tUs / 1e6, keys.last().tUs / 1e6,
                    run.stop.label, view.label, seconds
                )
            }
        }, "follow").apply { isDaemon = true; start() }
    }

    // ── Sidecar ───────────────────────────────────────────────────────────

    /** Reads [file] (in the background) and installs it as an undoable edit; it becomes the save target. */
    fun openSidecar(file: File) {
        val idx = index ?: return
        val token = openToken
        notice = "正在读取 ${file.name}…"
        Thread({
            val loaded = runCatching { Sidecars.load(file, idx.firstEventUs) }
            post {
                if (openToken !== token) return@post
                loaded.onSuccess { set ->
                    apply(set)
                    sidecarFile = file
                    dirty = false
                    notice = "图层文件 ${file.name}：${set.layers.size} 层，${set.rules.size} 条规则"
                }.onFailure { t ->
                    notice = "图层文件 ${file.name} 读不了：${t.message ?: t.javaClass.simpleName}"
                }
            }
        }, "sidecar-read").apply { isDaemon = true; start() }
    }

    /** Where [save] writes: the current sidecar, else the recording's default name. */
    val saveTarget: File? get() = sidecarFile ?: raw?.let { Sidecars.defaultTarget(it) }

    fun save(): Boolean = saveTarget?.let { saveAs(it) } ?: false

    fun saveAs(file: File): Boolean {
        val set = layerSet ?: return false
        return runCatching { Sidecars.write(file, set) }.fold(
            onSuccess = {
                sidecarFile = file.absoluteFile
                dirty = false
                notice = "已保存 ${file.name}（${set.layers.size} 层，${set.rules.size} 条规则）"
                true
            },
            onFailure = { t ->
                notice = "保存失败：${t.message ?: t.javaClass.simpleName}"
                false
            }
        )
    }

    // ── Automatic layering ────────────────────────────────────────────────

    /**
     * The phone's automatic layering ([AutoLayerAnalyzer] with its default configuration, two passes over the whole
     * RAW); the result replaces earlier automatic layers as one undoable edit. A second call while it runs cancels it.
     */
    fun runAutoLayering() {
        val idx = index ?: return
        val file = raw ?: return
        if (autoRunning) {
            autoCancelled = true
            notice = "自动分层：正在取消…"
            return
        }
        autoRunning = true
        autoCancelled = false
        notice = "自动分层：统计遍 0%"
        val token = openToken
        val g = geometry
        Thread({
            val analyzer = AutoLayerAnalyzer(baseUs = idx.firstEventUs, width = g.width, height = g.height)
            val outcome = runCatching {
                decodeWhole(file, idx, "统计遍") { xyp, ts, count -> analyzer.offerStatistics(xyp, ts, 0, count) }
                analyzer.finishStatistics()
                decodeWhole(file, idx, "运动遍") { xyp, ts, count -> analyzer.offerMotion(xyp, ts, 0, count) }
                analyzer.finish()
            }
            post {
                autoRunning = false
                if (openToken !== token) return@post
                if (autoCancelled) {
                    notice = "自动分层已取消"
                } else {
                    outcome.onSuccess { result ->
                        layerSet?.let { apply(it.withAutoLayers(result)) }
                        notice = result.report.describe()
                    }.onFailure { t ->
                        notice = "自动分层失败：${t.message ?: t.javaClass.simpleName}"
                    }
                }
            }
        }, "auto-layers").apply { isDaemon = true; start() }
    }

    // ── MLPF verdict cache ────────────────────────────────────────────────

    /**
     * Computes the recording's MLPF cache in the background ([MlpfLogitCache.build] on every core) and hands it to the
     * engine when it is done; the frame on screen, or the playback, goes on reading the verdicts off it. Refused when
     * the disk that holds [mlpfCacheTarget] would keep less than [CACHE_FREE_MARGIN_BYTES] free.
     */
    fun buildMlpfCache() {
        val file = raw ?: return
        val idx = index ?: return
        if (mlpfCacheProgress != null || mlpfCache != null) return
        val target = mlpfCacheTarget ?: return
        val need = MlpfLogitCache.expectedBytes(idx)
        val dir = target.absoluteFile.parentFile
        val free = generateSequence(dir) { it.parentFile }.firstOrNull { it.exists() }?.usableSpace ?: 0L
        if (free < need + CACHE_FREE_MARGIN_BYTES) {
            notice = String.format(
                Locale.US, "判定缓存约 %,.0f MB，%s 所在的盘只剩 %,.0f MB：可用 -Dhandyevent.cacheDir=<目录> 换个位置",
                need / 1e6, dir, free / 1e6
            )
            return
        }
        mlpfCacheCancelled = false
        mlpfCacheProgress = 0f
        notice = "正在生成 MLPF 判定缓存（判定只取决于事件流：算一次，以后播放直接读）…"
        val token = openToken
        val g = geometry
        Thread({
            val started = System.nanoTime()
            var lastPercent = -1
            val outcome = runCatching {
                MlpfLogitCache.build(
                    file, idx, g, target,
                    onProgress = { f ->
                        val percent = (f * 100).toInt()
                        if (percent != lastPercent) {
                            lastPercent = percent
                            post { if (openToken === token && mlpfCacheProgress != null) mlpfCacheProgress = f }
                        }
                    },
                    isCancelled = { mlpfCacheCancelled || openToken !== token }
                )
            }
            val seconds = (System.nanoTime() - started) / 1e9
            post {
                val cache = outcome.getOrNull()
                if (openToken !== token) {
                    cache?.close()
                    return@post
                }
                mlpfCacheProgress = null
                val error = outcome.exceptionOrNull()
                when {
                    error != null -> notice = "生成判定缓存失败：${error.message ?: error.javaClass.simpleName}"
                    cache == null -> notice = "判定缓存已取消"
                    else -> {
                        installMlpfCache(cache)
                        notice = String.format(
                            Locale.US, "MLPF 判定缓存已生成：%,d 个事件，%,.0f MB，用时 %.1f s（%s）",
                            cache.eventCount, cache.sizeBytes / 1e6, seconds, cache.file.path
                        )
                    }
                }
            }
        }, "mlpf-cache").apply { isDaemon = true; start() }
    }

    fun cancelMlpfCache() {
        if (mlpfCacheProgress == null) return
        mlpfCacheCancelled = true
        notice = "判定缓存：正在取消…"
    }

    /** Hands [cache] to the engine and restarts the current job, which reads the engine's cache once. */
    private fun installMlpfCache(cache: MlpfLogitCache) {
        mlpfCache = cache
        layerSet?.let { stats.update(it, cache) }
        val e = engine ?: return
        e.mlpfCache = cache
        if (e.isPlaying) e.seekTo(e.intendedPositionUs) else e.refreshFrame()
    }

    private fun decodeWhole(file: File, index: Evt3TimeIndex, label: String, sink: (IntArray, IntArray, Int) -> Unit) {
        val spans = (index.entryCount + 1).coerceAtLeast(1)
        var done = 0
        var lastPercent = -1
        Evt3ParallelDecoder(file, index, AUTO_DECODE_LOOKAHEAD).decode(Long.MIN_VALUE) { xyp, ts, count ->
            sink(xyp, ts, count)
            done++
            val percent = (done * 100 / spans).coerceAtMost(100)
            if (percent != lastPercent) {
                lastPercent = percent
                post { if (autoRunning && !autoCancelled) notice = "自动分层：$label $percent%" }
            }
            !autoCancelled
        }
        if (autoCancelled) throw InterruptedException("cancelled")
    }

    // ── Suppliers ─────────────────────────────────────────────────────────

    fun reloadSuppliers() {
        val dir = toolsDir
        if (dir == null) {
            supplierSpecs = emptyList()
            supplierManifestProblem = "没找到 tools/${SupplierManifest.FILE_NAME}（可用 -Dhandyevent.tools=<tools 目录> 指定）"
            return
        }
        runCatching { SupplierManifest.load(dir) }.fold(
            onSuccess = {
                supplierSpecs = it
                supplierManifestProblem = null
            },
            onFailure = {
                supplierSpecs = emptyList()
                supplierManifestProblem = "${SupplierManifest.FILE_NAME} 读不了：${it.message}"
            }
        )
    }

    /** Asks the configured Python for its path, version and numpy, once, in the background. */
    fun probePython() {
        if (pythonInfo != null) return
        pythonInfo = "正在检查 Python…"
        val python = SupplierManifest.python()
        Thread({
            val text = runCatching {
                val p = ProcessBuilder(
                    python, "-I", "-X", "utf8", "-c",
                    "import sys; print(sys.executable, sys.version.split()[0], end=' '); import numpy; print('numpy', numpy.__version__)"
                ).redirectErrorStream(true).start()
                val out = p.inputStream.bufferedReader(Charsets.UTF_8).readText().trim()
                if (p.waitFor() == 0) out else "Python（$python）出错：" + out.lines().lastOrNull().orEmpty()
            }.getOrElse { "找不到 Python（$python）：${it.message}" }
            post { pythonInfo = text }
        }, "python-probe").apply { isDaemon = true; start() }
    }

    /** The whole recording as whole windows of [windowUs] from its first event. */
    fun segmentWhole(windowUs: Long): SupplierSegment? {
        val idx = index ?: return null
        val n = (idx.lastEventUs + 1 - idx.firstEventUs) / windowUs
        return if (n >= 1) SupplierSegment(idx.firstEventUs, idx.firstEventUs + n * windowUs, windowUs) else null
    }

    /** The edit selection's time window, as whole windows of [windowUs]. */
    fun segmentPending(windowUs: Long): SupplierSegment? {
        val idx = index ?: return null
        if (pendingT0 < 0) return null
        val n = (pendingT1 - pendingT0) / windowUs
        return if (n >= 1) SupplierSegment(idx.firstEventUs + pendingT0, idx.firstEventUs + pendingT0 + n * windowUs, windowUs) else null
    }

    /** [seconds] from the frame on screen (to the end at most), as whole windows of [windowUs]. */
    fun segmentFromHere(seconds: Double, windowUs: Long): SupplierSegment? {
        val idx = index ?: return null
        val start = idx.firstEventUs + positionRelUs
        val end = minOf(start + (seconds * 1e6).toLong(), idx.lastEventUs + 1)
        val n = (end - start) / windowUs
        return if (n >= 1) SupplierSegment(start, start + n * windowUs, windowUs) else null
    }

    /** `[fromS, toS)` seconds after the first event (clipped to the recording), as whole windows of [windowUs]. */
    fun segmentRange(fromS: Double, toS: Double, windowUs: Long): SupplierSegment? {
        val idx = index ?: return null
        val start = idx.firstEventUs + (fromS * 1e6).toLong().coerceIn(0L, idx.durationUs)
        val end = minOf(idx.firstEventUs + (toS * 1e6).toLong(), idx.lastEventUs + 1)
        val n = (end - start) / windowUs
        return if (n >= 1) SupplierSegment(start, start + n * windowUs, windowUs) else null
    }

    /** Starts [spec] on the open recording with [values] (parameter name to value) over [segment]. */
    fun startSupplier(spec: SupplierManifest.Spec, values: Map<String, String>, segment: SupplierSegment?) {
        val file = raw ?: return
        val set = layerSet ?: return
        val idx = index ?: return
        val tools = toolsDir ?: return
        if (supplierRun?.status == SupplierRun.Status.RUNNING) {
            notice = "已有供应商在运行"
            return
        }
        val job = runCatching { SupplierJob.prepare(spec, file, set, values, segment, tools, SupplierManifest.python()) }
            .getOrElse { t ->
                notice = "${spec.name}：${t.message ?: t.javaClass.simpleName}"
                return
            }
        val run = SupplierRun(spec.name, job, set, System.currentTimeMillis())
        supplierRun = run
        val token = openToken
        val base = idx.firstEventUs
        run.process = runCatching {
            SupplierProcess(
                job,
                onLine = { line ->
                    post {
                        if (supplierRun === run) {
                            run.log += line
                            if (run.log.size > SUPPLIER_LOG_LINES) run.log.removeRange(0, run.log.size - SUPPLIER_LOG_LINES)
                        }
                    }
                },
                onExit = { code -> post { if (supplierRun === run && openToken === token) finishSupplier(run, code, base, token) } }
            )
        }.getOrElse { t ->
            run.status = SupplierRun.Status.FAILED
            run.endedAtMs = System.currentTimeMillis()
            run.message = "启动失败：${t.message ?: t.javaClass.simpleName}（Python：${SupplierManifest.python()}）"
            null
        }
        if (run.process != null) notice = "${spec.name}：运行中，输出在 ${job.runDir.path}"
    }

    private fun finishSupplier(run: SupplierRun, code: Int, base: Long, token: Any?) {
        val job = run.job
        run.endedAtMs = System.currentTimeMillis()
        run.report = job.reportFile()?.let { runCatching { it.readText() }.getOrNull() }
        when {
            run.process?.cancelled == true -> {
                run.status = SupplierRun.Status.CANCELLED
                run.message = "已取消"
            }
            code != 0 -> {
                run.status = SupplierRun.Status.FAILED
                run.message = "退出码 $code，见日志（${job.logFile.path}）"
            }
            else -> {
                val file = job.resultFile()
                if (file == null) {
                    run.status = SupplierRun.Status.FAILED
                    run.message = "供应商没有写出 *_layers.json（${job.outDir.path}）"
                    return
                }
                run.message = "正在读取 ${file.name}…"
                Thread({
                    val loaded = runCatching { Sidecars.load(file, base) }
                    post {
                        if (supplierRun !== run || openToken !== token) return@post
                        loaded.onSuccess { result ->
                            val added = if (job.spec.output == SupplierManifest.Output.FULL) LayerEdits.addedBy(result, job.input) else result
                            run.result = result
                            run.added = added
                            run.resultFile = file
                            run.status = SupplierRun.Status.DONE
                            run.message = "结果：新增 ${added.layers.size} 层、${added.rules.size} 条规则（${file.name}）"
                        }.onFailure { t ->
                            run.status = SupplierRun.Status.FAILED
                            run.message = "${file.name} 读不了：${t.message ?: t.javaClass.simpleName}"
                        }
                    }
                }, "supplier-result").apply { isDaemon = true; start() }
            }
        }
    }

    fun cancelSupplier() {
        supplierRun?.takeIf { it.status == SupplierRun.Status.RUNNING }?.process?.cancel()
    }

    /** Forgets a finished run (its folder stays). */
    fun dismissSupplierRun() {
        if (supplierRun?.status != SupplierRun.Status.RUNNING) supplierRun = null
    }

    /**
     * Uses the finished run's result as one undoable edit: [replace] puts the supplier's set in place of the current
     * one (for a `full` supplier that is the current set plus its additions); otherwise its additions are merged into
     * the current set, the layers it replaces dropped first. A result whose motion-field rules would not share one
     * window grid is refused.
     */
    fun applySupplierResult(replace: Boolean) {
        val run = supplierRun ?: return
        val result = run.result ?: return
        val added = run.added ?: return
        val current = layerSet ?: return
        val candidate = if (replace) result else LayerEdits.merge(LayerEdits.withoutLayersOfTypes(current, run.job.spec.replaces), added)
        LayerEdits.motionGridProblem(candidate)?.let {
            notice = "不能载入：$it"
            return
        }
        apply(candidate)
        run.applied = if (replace) "已替换当前图层" else "已合并到当前图层"
        notice = "${run.title}：${run.applied}（新增 ${added.layers.size} 层、${added.rules.size} 条规则）"
    }

    // ── Built-in suppliers (core code, in this process) ───────────────────

    /**
     * Adds a noise layer: the BAF ([baf]: [radius], [dtTicks] surface ticks of 1,024 µs, at least [minSupport]
     * supporting neighbours) or the MLPF verdict (logit threshold [thresholdLogit128] in 1/128), the rule kinds the
     * phone's automatic layering and the strength sweep use; on top of every rule, so it carves whatever it judges.
     */
    fun addNoiseRule(baf: Boolean, radius: Int, dtTicks: Int, minSupport: Int, thresholdLogit128: Int, hidden: Boolean) {
        val set = layerSet ?: return
        val layerId = set.nextLayerId()
        val name = if (baf) "噪声（BAF r$radius dt$dtTicks s$minSupport）" else "噪声（MLPF logit<$thresholdLogit128）"
        val rule = runCatching {
            if (baf) {
                LayerRule.Noise(id = set.nextRuleId(), layerId = layerId, model = LayerRule.Noise.BAF, radius = radius, dtTicks = dtTicks, minSupport = minSupport)
            } else {
                LayerRule.Noise(id = set.nextRuleId(), layerId = layerId, thresholdLogit128 = thresholdLogit128)
            }
        }.getOrElse {
            notice = "噪声规则：${it.message}"
            return
        }
        selectedLayerId = layerId
        selectedRuleId = rule.id
        apply(set.withLayer(EventLayer(layerId, name, LayerSet.paletteColor(layerId), visible = !hidden, kind = LayerKind.NOISE)).withRule(rule))
        notice = "$name → 层 $layerId" + if (hidden) "（已隐藏：B 视图里去掉它判成噪声的事件）" else ""
    }

    /** True when the recording's folder has the phone's `imu.bin` (a session recorded with IMU). */
    val imuAvailable: Boolean get() = raw?.absoluteFile?.parentFile?.let { File(it, "imu.bin").isFile } == true

    /**
     * The phone's IMU supplier (`PlaybackFragment.addImuMotionField`): a background motion-field rule from the
     * session's `imu.bin` over the recording, below every other rule; an existing motion-field rule's window grid is
     * followed. Focal length and axes are the uncalibrated defaults ([IMU_FOCAL_PX], gy / -gx).
     */
    fun addImuMotionField() {
        val set = layerSet ?: return
        val idx = index ?: return
        val dir = raw?.absoluteFile?.parentFile ?: return
        if (!File(dir, "imu.bin").isFile) {
            notice = "IMU 运动场：录像目录没有 imu.bin"
            return
        }
        val existing = set.rules.filterIsInstance<LayerRule.MotionField>().firstOrNull { it.enabled }
        val windowUs = existing?.windowUs ?: IMU_WINDOW_US
        val startRel = existing?.t0Us ?: 0L
        val endRel = maxOf(idx.durationUs, existing?.t1Us ?: 0L)
        val layerId = set.nextLayerId()
        val base = idx.firstEventUs
        val rule = ImuMotionField.ruleForSession(
            dir, base + startRel, base + endRel, base,
            ImuMotionField.Config(IMU_FOCAL_PX, windowUs = windowUs), set.nextRuleId(), layerId
        )
        if (rule == null) {
            notice = "IMU 运动场：meta.json 没有 clock_offset_us，或区间内没有陀螺样本"
            return
        }
        val layer = EventLayer(layerId, "背景（IMU）", LayerSet.paletteColor(layerId), visible = true, kind = LayerKind.BACKGROUND)
        selectedLayerId = layerId
        selectedRuleId = rule.id
        apply(set.withLayer(layer).withRuleFirst(rule))
        notice = "IMU 运动场：${rule.windows} 窗，${rule.present.count { it }} 窗有陀螺样本，f = ${IMU_FOCAL_PX.toInt()} px，轴 gy / −gx（未标定）"
    }

    // ── Text ──────────────────────────────────────────────────────────────

    /** One line about the recording for the title bar. */
    fun describeRecording(): String {
        val file = raw ?: return ""
        val idx = index ?: return file.name
        return String.format(
            Locale.US, "%s · %d×%d · %,d 事件 · %.2f s", file.name, geometry.width, geometry.height, idx.eventCount, idx.durationUs / 1e6
        )
    }
}

/** One supplier run on show in the panel: its process, its output so far, and its result once read. */
class SupplierRun(
    val title: String,
    val job: SupplierJob,
    /** The current set when the run started: a full result replaces it, so edits made meanwhile would be lost. */
    val startSet: LayerSet,
    val startedAtMs: Long
) {
    enum class Status { RUNNING, DONE, FAILED, CANCELLED }

    var status by mutableStateOf(Status.RUNNING)
    /** The last lines the supplier printed. */
    val log = mutableStateListOf<String>()
    var message by mutableStateOf("")
    /** The supplier's own summary file, when it wrote one. */
    var report by mutableStateOf<String?>(null)
    /** The supplier's set, re-expressed against the recording's first event. */
    var result by mutableStateOf<LayerSet?>(null)
    /** What it adds: for a full supplier the result minus its input, else the result itself. */
    var added by mutableStateOf<LayerSet?>(null)
    var resultFile by mutableStateOf<File?>(null)
    /** How the result was used, once it was. */
    var applied by mutableStateOf<String?>(null)
    var endedAtMs by mutableStateOf(0L)
    internal var process: SupplierProcess? = null
}

/**
 * Counts the events of each layer in the current segment: [PlaybackEngine.SliceTap] sees every original slice with
 * the assignment pass's ids (before the B view drops hidden layers), and a seek starts a new segment.
 */
class LayerCounter : PlaybackEngine.SliceTap {
    private val lock = Any()
    private var counts = LongArray(64)
    private var total = 0L

    override fun onSegmentStart(anchorUs: Long) {
        synchronized(lock) {
            counts.fill(0L)
            total = 0L
        }
    }

    override fun onSlice(xyp: IntArray, ts: IntArray, layerIds: IntArray, offset: Int, count: Int, layers: LayerSet) {
        synchronized(lock) {
            for (i in offset until offset + count) {
                val id = layerIds[i]
                if (id < 0) continue
                if (id >= counts.size) counts = counts.copyOf(maxOf(id + 1, counts.size * 2))
                counts[id]++
            }
            total += count
        }
    }

    override fun onSegmentEnd(flush: Boolean, complete: Boolean) {}

    /** Counts per layer id (index = id; 0 is the base) and the total. */
    fun snapshot(): Pair<LongArray, Long> = synchronized(lock) { counts.copyOf() to total }
}

/**
 * Recording time over wall time from the engine's position reports (about every 100 ms while playing, on the
 * playback thread), over the last two seconds: what the frame overlay shows as "实时 N×". [reset] (any thread) starts
 * over, after a pause or a seek.
 */
internal class RateMeter {
    private val ns = LongArray(64)
    private val us = LongArray(64)
    private var head = 0
    private var size = 0
    @Volatile private var epoch = 0
    private var seen = 0

    fun reset() {
        epoch++
    }

    /** Takes the report of [tUs] at [nowNs]; the rate once at least 0.4 s of reports are in, else null. */
    fun sample(nowNs: Long, tUs: Long): Float? {
        val e = epoch
        if (seen != e) {
            seen = e
            size = 0
        }
        if (size > 0 && tUs < us[(head - 1 + us.size) % us.size]) size = 0
        ns[head] = nowNs
        us[head] = tUs
        head = (head + 1) % ns.size
        if (size < ns.size) size++
        var k = (head - size + ns.size) % ns.size
        var left = size
        while (left > 1 && nowNs - ns[k] > 2_000_000_000L) {
            k = (k + 1) % ns.size
            left--
        }
        val dtNs = nowNs - ns[k]
        if (dtNs < 400_000_000L) return null
        return ((tUs - us[k]) * 1_000.0 / dtNs).toFloat()
    }
}
