package com.example.handyevent

import android.graphics.Rect
import android.graphics.Typeface
import android.media.MediaPlayer
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.LayoutInflater
import android.view.SurfaceView
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.HorizontalScrollView
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.VideoView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.fragment.app.Fragment
import java.io.File
import java.util.ArrayDeque
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.abs

/** Read size for the automatic-layering passes over the RAW; the arrays hold its worst-case expansion. */
/** Index spans the automatic layering decodes ahead (about 20 ms of recording each). */
private const val AUTO_DECODE_LOOKAHEAD = 4

/** The status line while a tap waits for its frame (the desktop says the same). */
private const val WAITING_FOR_FRAME = "画面还在刷新，刷完就选"

/**
 * Recording playback with the layer editor.
 *
 * Playback starts sequentially at once; a seek index ([Evt3TimeIndex]) is loaded or built in
 * the background and, once ready, enables scrubbing, frame stepping and editing. Edits are a
 * [LayerSet] kept next to the recording as `layers.json`; the RAW file is never touched.
 */
class PlaybackFragment : Fragment(), PlaybackEngine.Listener, EditOverlayView.Callback,
    EditTimelineView.Callback {

    companion object {
        fun newInstance(path: String) = PlaybackFragment().apply {
            arguments = Bundle().apply { putString("path", path) }
        }

        private const val STEP_US = 10_000L
        private const val LONG_STEP_US = 100_000L

        /** IMU supplier defaults until calibrated: IMX636 4.86 um pitch behind a ~4.6 mm lens is about 950 px. */
        private const val IMU_FOCAL_PX = 950.0
        private const val IMU_WINDOW_US = 40_000L
        /** The renderer's effective accumulation at 60 Hz, so a tap selects what is on screen. */
        private const val SELECT_WINDOW_US = 40_000
        /** Space a verdict cache must leave free on the phone's storage (the desktop keeps 1 GiB). */
        private const val CACHE_FREE_MARGIN_BYTES = 512L shl 20
        private const val SCRUB_MIN_INTERVAL_MS = 80L
        private const val UNDO_DEPTH = 50
    }

    private lateinit var renderer: EventRenderer
    private lateinit var engine: PlaybackEngine
    private lateinit var overlay: EditOverlayView
    private lateinit var timeline: EditTimelineView
    private lateinit var btnPlayPause: ImageButton
    private lateinit var btnEditMode: Button
    private lateinit var btnAb: Button
    private lateinit var btnLayerColors: Button
    private lateinit var btnMlpfMode: Button
    private lateinit var btnUndo: Button
    private lateinit var btnRedo: Button
    private lateinit var btnAddKey: Button
    private lateinit var btnRemoveKey: Button
    private lateinit var btnLayerFollow: Button
    private var followRunning = false
    @Volatile private var followCancelled = false
    private lateinit var btnLayerToggle: Button
    private lateinit var tvTime: TextView
    private lateinit var tvMlpfStats: TextView
    private lateinit var tvEditStatus: TextView
    private lateinit var layerChipsScroll: HorizontalScrollView
    private lateinit var layerChips: LinearLayout
    private lateinit var layerActionRow: LinearLayout
    private lateinit var editWindowRow: LinearLayout
    private lateinit var editActionRow: LinearLayout

    private var videoView: VideoView? = null
    private var mediaPlayer: MediaPlayer? = null
    private var rgbOffsetMs = 0L
    private var playbackSpeed = 1.0f
    private val videoStartRunnable = Runnable { videoView?.start() }

    private val handler = Handler(Looper.getMainLooper())
    private val io = Executors.newSingleThreadExecutor()

    private lateinit var rawFile: File
    /** Sensor size of the recording: its `% geometry` header line, else the camera's. */
    private var geometry = SensorGeometry(EventRenderer.CAM_W, EventRenderer.CAM_H)
    /** A dataset's sample grid (`slot_us` in the header): the detector then windows by sample. */
    private var sampleSlotUs: Long? = null
    private lateinit var layersFile: File
    private var metaDurationUs = 0L
    private var index: Evt3TimeIndex? = null
    @Volatile private var indexCancelled = false

    /** Timestamp of the recording's first event; everything the UI shows is relative to it. */
    private var baseUs = -1L
    private var positionRelUs = -1L
    private var scrubbing = false
    private var lastScrubSeekMs = 0L
    private var pendingScrubRel = -1L
    private val scrubRunnable = Runnable { flushScrub() }

    private var layerSet: LayerSet? = null
    private val undo = ArrayDeque<LayerSet>()
    /** The sets undone, newest first: 重做 brings them back; a new edit clears them (the history forks). */
    private val redo = ArrayDeque<LayerSet>()
    private var editMode = false
    private var selectedLayerId = 0
    private var pendingBox: Rect? = null
    /** The tapped cluster's shape over [pendingBox]; null for a marquee, which stays a box. */
    private var pendingMask: PixelMask? = null
    private var pendingT0 = -1L
    private var pendingT1 = -1L
    private var pendingInfo = ""
    /**
     * The tap's keyframe time ([LayerEdits.keyTimeFor] of the frame it was made on), -1 without a selection: a commit
     * puts its keyframe there and "＋关键帧" adds it there, even after stepping on before pressing it.
     */
    private var pendingKeyUs = -1L
    /** Whether the selection was made in the B view: a follow of its track looks at that view. */
    private var pendingViewB = false
    /** Where each committed tap was made ([KeyframeTracker.TapView]), by its track's rule id: what a follow looks at. */
    private val tapViews = HashMap<Int, KeyframeTracker.TapView>()
    /**
     * The set from before a drag of a rule's end on the timeline (2026-11-28), null when none runs: the drag shows each
     * step at once, and its release makes the whole drag one undo step on top of this.
     */
    private var ruleDragBase: LayerSet? = null

    @Volatile private var autoCancelled = false
    private var autoRunning = false
    private var autoStatus = ""

    /**
     * The recording's MLPF verdict cache (`events.mlpf` beside the RAW, the core's [MlpfLogitCache], the same file the
     * desktop writes): with it a layer set's MLPF noise rule reads each event's verdict instead of running the model
     * per event, which on the desktop took s4 with the phone's auto layers from 0.15× to 0.99× real time. Opened when
     * the index is ready; long-press on the MLPF chip builds it (or cancels a build).
     */
    private var mlpfCache: MlpfLogitCache? = null
    /**
     * A cache opened or built in the background on its way to the main thread. Whoever empties it owns the cache: the
     * post that installs it, or closes it when the page is gone, cancelled or already has one; [onDestroyView] for a
     * post that was dropped; the background thread itself when it sees the page gone after handing over.
     */
    private val mlpfCacheHandover = java.util.concurrent.atomic.AtomicReference<MlpfLogitCache?>(null)
    /** Set by [onDestroyView] before it drops the pending posts: a background thread then closes what it handed over. */
    @Volatile private var pageGone = false
    @Volatile private var mlpfCacheCancelled = false
    private var mlpfCacheBuilding = false
    private var mlpfCacheStatus = ""

    override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, state: Bundle?): View =
        inflater.inflate(R.layout.fragment_playback, container, false)

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        // Ensure controls bar is always visible above gesture navigation bar
        ViewCompat.setOnApplyWindowInsetsListener(view) { _, insets ->
            val navBottom = insets.getInsets(WindowInsetsCompat.Type.navigationBars()).bottom
            view.findViewById<LinearLayout>(R.id.playbackControlsBar)
                .updatePadding(bottom = navBottom + (12 * resources.displayMetrics.density).toInt())
            insets
        }

        val path = arguments?.getString("path") ?: return
        rawFile = File(path)
        layersFile = File(rawFile.parentFile, LayerSet.SIDECAR_NAME)
        val activity = requireActivity() as MainActivity

        renderer = EventRenderer(view.findViewById<SurfaceView>(R.id.surfaceViewPlayback))
        // A dataset converted to EVT3 says how large its sensor is; a phone recording does not and keeps the camera's.
        geometry = runCatching { EvLayersCli.geometryOf(rawFile, null) }.getOrNull()
            ?.takeIf { it.width in 1..EventRenderer.CAM_W && it.height in 1..EventRenderer.CAM_H }
            ?: SensorGeometry(EventRenderer.CAM_W, EventRenderer.CAM_H)
        sampleSlotUs = runCatching { EvLayersCli.sampleSlotUs(rawFile) }.getOrNull()
        renderer.setSourceSize(geometry.width, geometry.height)

        val meta = activity.recordingManager.readMeta(rawFile)
        metaDurationUs = (meta?.get("duration_ms")?.toLongOrNull() ?: 0L) * 1_000L
        rgbOffsetMs = meta?.get("rgb_offset_ms")?.toLongOrNull() ?: 0L
        val rgbFileName = meta?.get("rgb_file")
        val mp4File = if (rgbFileName != null) File(rawFile.parentFile, rgbFileName) else null

        if (mp4File?.exists() == true) {
            videoView = view.findViewById<VideoView>(R.id.videoViewRgb).also { vv ->
                vv.visibility = View.VISIBLE
                vv.setVideoPath(mp4File.absolutePath)
                vv.setOnPreparedListener { mp ->
                    mediaPlayer = mp
                    mp.isLooping = false
                    applyVideoSpeed(mp)
                }
            }
        }

        engine = PlaybackEngine(
            file = rawFile,
            renderer = renderer,
            listener = this,
            mlpfDenoiser = MlpfEventDenoiser(geometry.width, geometry.height),
            geometry = geometry
        )

        overlay = view.findViewById(R.id.editOverlay)
        overlay.sourceWidth = geometry.width
        overlay.sourceHeight = geometry.height
        timeline = view.findViewById(R.id.editTimeline)
        btnPlayPause = view.findViewById(R.id.btnPlayPause)
        btnEditMode = view.findViewById(R.id.btnEditMode)
        btnAb = view.findViewById(R.id.btnAb)
        btnMlpfMode = view.findViewById(R.id.btnMlpfMode)
        btnUndo = view.findViewById(R.id.btnUndo)
        btnRedo = view.findViewById(R.id.btnRedo)
        btnAddKey = view.findViewById(R.id.btnAddKey)
        btnRemoveKey = view.findViewById(R.id.btnRemoveKey)
        btnLayerFollow = view.findViewById(R.id.btnLayerFollow)
        btnLayerFollow.setOnClickListener { followSelectedTrack() }
        btnLayerToggle = view.findViewById(R.id.btnLayerToggle)
        tvTime = view.findViewById(R.id.tvPlaybackTime)
        tvMlpfStats = view.findViewById(R.id.tvMlpfStats)
        tvEditStatus = view.findViewById(R.id.tvEditStatus)
        layerChipsScroll = view.findViewById(R.id.layerChipsScroll)
        layerChips = view.findViewById(R.id.layerChips)
        layerActionRow = view.findViewById(R.id.layerActionRow)
        editWindowRow = view.findViewById(R.id.editWindowRow)
        editActionRow = view.findViewById(R.id.editActionRow)

        overlay.callback = this
        overlay.rotationDegrees = renderer.manualRotation
        timeline.callback = this
        timeline.durationUs = metaDurationUs
        timeline.scrubEnabled = false

        val sessionName = meta?.get("start_time")
            ?.replaceFirst(" ", " · ")
            ?: if (rawFile.name == "events.raw") rawFile.parentFile?.name ?: rawFile.nameWithoutExtension
            else rawFile.nameWithoutExtension
        view.findViewById<TextView>(R.id.tvPlaybackTitle).text =
            sessionName + (if (mp4File?.exists() == true) "  ·  EVENT + RGB" else "  ·  EVENT") +
                if (geometry.width != EventRenderer.CAM_W || geometry.height != EventRenderer.CAM_H) "  ·  ${geometry.width}×${geometry.height}" else ""

        btnPlayPause.setOnClickListener { if (engine.isPlaying) pauseAll() else playAll() }
        view.findViewById<Button>(R.id.btnStepBack).apply {
            setOnClickListener { step(-STEP_US) }
            setOnLongClickListener { step(-LONG_STEP_US); true }
        }
        view.findViewById<Button>(R.id.btnStepForward).apply {
            setOnClickListener { step(STEP_US) }
            setOnLongClickListener { step(LONG_STEP_US); true }
        }
        btnEditMode.isEnabled = false
        btnEditMode.text = "索引中…"
        btnEditMode.setOnClickListener { setEditMode(!editMode) }
        btnAb.setOnClickListener { toggleAb() }
        btnLayerColors = view.findViewById(R.id.btnLayerColors)
        btnLayerColors.setOnClickListener { toggleLayerColors() }

        updateMlpfModeUi()
        btnMlpfMode.setOnClickListener {
            engine.mlpfMode = engine.mlpfMode.next()
            updateMlpfModeUi()
            if (engine.mlpfMode == MlpfPlaybackMode.BYPASS) {
                tvMlpfStats.setText(R.string.mlpf_stats_bypass)
            } else {
                tvMlpfStats.setText(R.string.mlpf_stats_waiting)
            }
        }
        // The chip's mode is the research denoiser; the long press is about the noise rule's verdicts (the cache).
        btnMlpfMode.setOnLongClickListener {
            if (mlpfCacheBuilding) mlpfCacheCancelled = true else buildMlpfCache()
            true
        }

        // Speed chips with selected-state visual
        val speedBtns = listOf(
            view.findViewById<Button>(R.id.btnSpeed05),
            view.findViewById(R.id.btnSpeed1),
            view.findViewById(R.id.btnSpeed2),
            view.findViewById(R.id.btnSpeed4)
        )
        fun setSpeed(s: Float, activeIdx: Int) {
            engine.speed = s
            playbackSpeed = s
            mediaPlayer?.let(::applyVideoSpeed)
            speedBtns.forEachIndexed { i, b ->
                b.isSelected = (i == activeIdx)
                b.setTextColor(if (i == activeIdx) 0xFF000814.toInt() else 0xCCFFFFFF.toInt())
            }
        }
        setSpeed(1.0f, 1)
        speedBtns[0].setOnClickListener { setSpeed(0.5f, 0) }
        speedBtns[1].setOnClickListener { setSpeed(1.0f, 1) }
        speedBtns[2].setOnClickListener { setSpeed(2.0f, 2) }
        speedBtns[3].setOnClickListener { setSpeed(4.0f, 3) }

        // Pending-selection time window
        // (the window commands are the core's LayerEdits, shared with the desktop's edit mode)
        view.findViewById<Button>(R.id.btnSetT0).setOnClickListener {
            if (positionRelUs < 0) return@setOnClickListener
            setPendingWindow(LayerEdits.windowStartingAt(positionRelUs, pendingT1))
        }
        view.findViewById<Button>(R.id.btnSetT1).setOnClickListener {
            if (positionRelUs < 0) return@setOnClickListener
            setPendingWindow(LayerEdits.windowEndingAt(positionRelUs, pendingT0))
        }
        view.findViewById<Button>(R.id.btnWin01).setOnClickListener { setWindowLength(LayerEdits.WINDOW_LENGTHS_US[0]) }
        view.findViewById<Button>(R.id.btnWin05).setOnClickListener { setWindowLength(LayerEdits.WINDOW_LENGTHS_US[1]) }
        view.findViewById<Button>(R.id.btnWin2).setOnClickListener { setWindowLength(LayerEdits.WINDOW_LENGTHS_US[2]) }
        view.findViewById<Button>(R.id.btnWinEnd).setOnClickListener {
            setPendingWindow(LayerEdits.windowToEnd(pendingT0, positionRelUs, durationRel()))
        }

        // Pending-selection actions
        view.findViewById<Button>(R.id.btnCut).setOnClickListener { commitPending(LayerEdits.Commit.CUT) }
        view.findViewById<Button>(R.id.btnIsolate).setOnClickListener { commitPending(LayerEdits.Commit.ISOLATE) }
        view.findViewById<Button>(R.id.btnLabel).setOnClickListener { commitPending(LayerEdits.Commit.LABEL) }
        btnAddKey.setOnClickListener { addKeyToSelectedTrack() }
        btnRemoveKey.setOnClickListener { removeKeyFromSelectedTrack() }
        btnUndo.setOnClickListener { undoLast() }
        btnRedo.setOnClickListener { redoLast() }
        view.findViewById<Button>(R.id.btnClearPending).setOnClickListener { clearPending() }
        view.findViewById<Button>(R.id.btnAutoLayers).setOnClickListener { runAutoLayering() }
        view.findViewById<Button>(R.id.btnImuLayer).setOnClickListener { addImuMotionField() }

        // Selected-layer actions
        btnLayerToggle.setOnClickListener {
            val set = layerSet ?: return@setOnClickListener
            val layer = set.layer(selectedLayerId) ?: return@setOnClickListener
            applyLayerSet(set.withLayerVisible(layer.id, !layer.visible))
        }
        view.findViewById<Button>(R.id.btnLayerSolo).setOnClickListener {
            val set = layerSet ?: return@setOnClickListener
            if (set.layer(selectedLayerId) != null) applyLayerSet(set.solo(selectedLayerId))
        }
        view.findViewById<Button>(R.id.btnLayerShowAll).setOnClickListener {
            val set = layerSet ?: return@setOnClickListener
            applyLayerSet(set.showAll())
        }
        view.findViewById<Button>(R.id.btnLayerDelete).setOnClickListener {
            val set = layerSet ?: return@setOnClickListener
            if (set.layer(selectedLayerId) == null) return@setOnClickListener
            val next = set.withoutLayer(selectedLayerId)
            selectedLayerId = 0
            applyLayerSet(next)
        }

        view.findViewById<ImageButton>(R.id.btnPlaybackBack).setOnClickListener {
            (requireActivity() as MainActivity).closePlayback()
        }

        startIndexBuild()
        playAll()
    }

    // ── Seek index ─────────────────────────────────────────────────────────

    private fun startIndexBuild() {
        tvEditStatus.text = "正在建立时间索引…"
        Thread({
            var lastPercent = -1
            val built = Evt3TimeIndex.loadOrBuild(
                rawFile,
                onProgress = { p ->
                    val percent = (p * 100).toInt()
                    if (percent != lastPercent) {
                        lastPercent = percent
                        handler.post {
                            if (view != null && index == null) {
                                tvEditStatus.text = "正在建立时间索引… $percent%"
                            }
                        }
                    }
                },
                isCancelled = { indexCancelled }
            )
            handler.post { if (view != null && built != null) onIndexReady(built) }
        }, "evt-index").apply { isDaemon = true; start() }
    }

    private fun onIndexReady(built: Evt3TimeIndex) {
        index = built
        engine.index = built
        baseUs = built.firstEventUs
        timeline.durationUs = built.durationUs
        timeline.scrubEnabled = true
        btnEditMode.isEnabled = true
        btnEditMode.text = "编辑"
        ensureLayerSet()
        tvEditStatus.text = "索引就绪 · ${fmt(built.eventCount)} 事件 · ${"%.2f".format(built.durationUs / 1e6)} s · ${built.entryCount} 个定位点"
        refreshLayerUi()
        updateTimeText()
        openMlpfCache(built)
    }

    // ── MLPF verdict cache ────────────────────────────────────────────────

    /** Opens `events.mlpf` when it was built for this RAW, index, sensor and model (the core checks all four). */
    private fun openMlpfCache(built: Evt3TimeIndex) {
        val file = rawFile
        val g = geometry
        Thread({
            val cache = runCatching { MlpfLogitCache.open(MlpfLogitCache.fileFor(file), file, built, g) }.getOrNull()
            handOverMlpfCache(cache)
            handler.post {
                val taken = mlpfCacheHandover.getAndSet(null)
                if (view == null || mlpfCache != null) {
                    taken?.close()
                } else if (taken != null) {
                    installMlpfCache(taken)
                    mlpfCacheStatus = "MLPF 判定缓存在用：噪声规则直接读判定"
                    updateStatus()
                } else {
                    refreshMlpfCacheHint()
                }
            }
            // The page went away meanwhile (onDestroyView drops pending posts): close what nobody will take.
            if (pageGone) mlpfCacheHandover.getAndSet(null)?.close()
        }, "mlpf-cache-open").apply { isDaemon = true; start() }
    }

    /** Puts [cache] in [mlpfCacheHandover]; one left there by an earlier open or build is closed. */
    private fun handOverMlpfCache(cache: MlpfLogitCache?) {
        if (cache != null) mlpfCacheHandover.getAndSet(cache)?.close()
    }

    private fun installMlpfCache(cache: MlpfLogitCache) {
        mlpfCache = cache
        engine.mlpfCache = cache
        // The assigner swaps to the cached verdicts on its next job; a seek or a refresh starts that job now.
        if (engine.isPlaying) engine.seekTo(engine.intendedPositionUs) else engine.refreshFrame()
    }

    /** A layer set that runs MLPF per event without a cache plays slowly: say so, and how to fix it. */
    private fun refreshMlpfCacheHint() {
        if (mlpfCache != null || mlpfCacheBuilding) return
        val set = layerSet
        val idx = index
        val needsModel = set != null && set.rules.any { it is LayerRule.Noise && it.enabled && it.model == LayerRule.Noise.MODEL }
        mlpfCacheStatus = if (needsModel && idx != null) {
            String.format(
                Locale.US, "噪声规则要逐事件跑 MLPF，播放会慢：长按「MLPF」生成判定缓存（约 %,.0f MB，算一次）",
                MlpfLogitCache.expectedBytes(idx) / 1e6
            )
        } else ""
        updateStatus()
    }

    /**
     * Computes the cache on every core in the background ([MlpfLogitCache.build], the desktop's code) and installs
     * it; refused when the recording's disk would keep less than [CACHE_FREE_MARGIN_BYTES] free.
     */
    private fun buildMlpfCache() {
        val idx = index ?: return
        if (mlpfCache != null) {
            mlpfCacheStatus = "MLPF 判定缓存已在用"
            updateStatus()
            return
        }
        val file = rawFile
        val target = MlpfLogitCache.fileFor(file)
        val need = MlpfLogitCache.expectedBytes(idx)
        val free = target.absoluteFile.parentFile?.usableSpace ?: 0L
        if (free < need + CACHE_FREE_MARGIN_BYTES) {
            mlpfCacheStatus = String.format(
                Locale.US, "判定缓存约 %,.0f MB，存储只剩 %,.0f MB，没有生成", need / 1e6, free / 1e6
            )
            updateStatus()
            return
        }
        mlpfCacheBuilding = true
        mlpfCacheCancelled = false
        mlpfCacheStatus = "正在生成 MLPF 判定缓存… 0%（再长按取消）"
        updateStatus()
        val g = geometry
        Thread({
            val started = SystemClock.elapsedRealtime()
            var lastPercent = -1
            val outcome = runCatching {
                MlpfLogitCache.build(
                    file, idx, g, target,
                    onProgress = { f ->
                        val percent = (f * 100).toInt()
                        if (percent != lastPercent) {
                            lastPercent = percent
                            handler.post {
                                if (view != null && mlpfCacheBuilding) {
                                    mlpfCacheStatus = "正在生成 MLPF 判定缓存… $percent%（再长按取消）"
                                    updateStatus()
                                }
                            }
                        }
                    },
                    isCancelled = { mlpfCacheCancelled }
                )
            }
            val seconds = (SystemClock.elapsedRealtime() - started) / 1000.0
            handOverMlpfCache(outcome.getOrNull())
            handler.post {
                val taken = mlpfCacheHandover.getAndSet(null)
                if (view == null) {
                    taken?.close()
                    return@post
                }
                mlpfCacheBuilding = false
                val error = outcome.exceptionOrNull()
                val cache = taken?.takeIf { !mlpfCacheCancelled && mlpfCache == null }
                if (cache == null) taken?.close()
                mlpfCacheStatus = when {
                    error != null -> "生成判定缓存失败：${error.message ?: error.javaClass.simpleName}"
                    mlpfCache != null -> "MLPF 判定缓存已在用"
                    cache == null -> "判定缓存已取消"
                    else -> {
                        installMlpfCache(cache)
                        String.format(
                            Locale.US, "MLPF 判定缓存已生成：%,d 个事件，%,.0f MB，用时 %.1f s",
                            cache.eventCount, cache.sizeBytes / 1e6, seconds
                        )
                    }
                }
                updateStatus()
            }
            // The page went away meanwhile (onDestroyView drops pending posts): close what nobody will take.
            if (pageGone) mlpfCacheHandover.getAndSet(null)?.close()
        }, "mlpf-cache").apply { isDaemon = true; start() }
    }

    private fun ensureLayerSet() {
        if (layerSet != null) return
        val loaded = if (layersFile.isFile) {
            runCatching { LayerSet.fromJson(layersFile.readText()).rebased(baseUs) }
                .onFailure { android.util.Log.w("PlaybackFragment", "layers.json unreadable", it) }
                .getOrNull()
        } else null
        val set = loaded ?: LayerSet(baseEventTsUs = baseUs)
        layerSet = set
        engine.layers = set
        renderer.setLayerPalette(LayerPalette.of(set))
    }

    // ── Engine callbacks (playback thread → main) ─────────────────────────

    override fun onPosition(timestampUs: Long) {
        handler.post {
            if (view == null) return@post
            if (baseUs < 0) baseUs = engine.firstEventUs.takeIf { it >= 0 } ?: timestampUs
            if (!scrubbing) {
                positionRelUs = (timestampUs - baseUs).coerceAtLeast(0L)
                timeline.positionUs = positionRelUs
                updateTimeText()
                refreshOverlayBoxes()
            }
            updateStatus()
            // A tap that waited for this frame runs now (it waits again if yet another job has started).
            if (engine.frameReady && !engine.isPlaying) {
                deferredSelection?.let { selection ->
                    deferredSelection = null
                    selection()
                }
            }
        }
    }

    override fun onFinished() {
        handler.post {
            if (view == null) return@post
            btnPlayPause.setImageResource(R.drawable.ic_play_arrow)
            btnPlayPause.contentDescription = "重新播放"
            mediaPlayer?.pause()
        }
    }

    override fun onMlpfMetrics(metrics: MlpfDenoiserMetrics) {
        handler.post { if (view != null) showMlpfMetrics(metrics) }
    }

    // ── Transport ─────────────────────────────────────────────────────────

    private fun playAll() {
        // A tap still waiting for a frame does not carry over to playback.
        dropDeferredSelection()
        engine.play()
        btnPlayPause.setImageResource(R.drawable.ic_pause)
        btnPlayPause.contentDescription = "暂停回放"
        syncVideo(start = true)
    }

    private fun pauseAll() {
        engine.pause()
        btnPlayPause.setImageResource(R.drawable.ic_play_arrow)
        btnPlayPause.contentDescription = "继续回放"
        handler.removeCallbacks(videoStartRunnable)
        videoView?.pause()
        // Re-present the paused instant as one clean 40 ms window: the frame and the activity map
        // then describe the same interval.
        if (index != null) engine.refreshFrame()
    }

    private fun step(deltaUs: Long) {
        if (index == null) return
        if (engine.isPlaying) pauseAll()
        if (positionRelUs < 0) return
        dropDeferredSelection()
        positionRelUs = (positionRelUs + deltaUs).coerceIn(0L, durationRel())
        timeline.positionUs = positionRelUs
        updateTimeText()
        engine.stepBy(deltaUs)
        syncVideo(start = false)
    }

    /** Puts the RGB video where the events are; positive rgb_offset_ms means it started later. */
    private fun syncVideo(start: Boolean) {
        val vv = videoView ?: return
        handler.removeCallbacks(videoStartRunnable)
        val eventMs = positionRelUs.coerceAtLeast(0L) / 1_000L
        val videoMs = eventMs - rgbOffsetMs
        if (videoMs < 0) {
            vv.seekTo(0)
            if (start) handler.postDelayed(videoStartRunnable, -videoMs)
        } else {
            vv.seekTo(videoMs.toInt())
            if (start) vv.start()
        }
    }

    private fun applyVideoSpeed(player: MediaPlayer) {
        runCatching { player.playbackParams = player.playbackParams.setSpeed(playbackSpeed) }
    }

    private fun durationRel(): Long = index?.durationUs ?: metaDurationUs

    private fun updateTimeText() {
        tvTime.text = "%.2fs / %.2fs".format(positionRelUs.coerceAtLeast(0L) / 1e6, durationRel() / 1e6)
    }

    // ── Timeline callbacks ────────────────────────────────────────────────

    override fun onScrub(timeUs: Long, released: Boolean) {
        if (baseUs < 0) return
        // A tap still waiting for the old frame does not carry over to another one.
        dropDeferredSelection()
        scrubbing = !released
        positionRelUs = timeUs
        updateTimeText()
        refreshOverlayBoxes()
        val now = SystemClock.uptimeMillis()
        if (released || now - lastScrubSeekMs >= SCRUB_MIN_INTERVAL_MS) {
            lastScrubSeekMs = now
            pendingScrubRel = -1L
            handler.removeCallbacks(scrubRunnable)
            engine.seekTo(baseUs + timeUs)
            if (released) syncVideo(start = engine.isPlaying)
        } else {
            pendingScrubRel = timeUs
            handler.removeCallbacks(scrubRunnable)
            handler.postDelayed(scrubRunnable, SCRUB_MIN_INTERVAL_MS)
        }
    }

    /**
     * Ends a scrub that its gesture will not release (a drag of a rule's end ended from elsewhere): the last throttled
     * position is sought, and the playhead and the time follow the engine again.
     */
    private fun endScrubbing() {
        if (!scrubbing) return
        handler.removeCallbacks(scrubRunnable)
        flushScrub()
        scrubbing = false
    }

    private fun flushScrub() {
        val t = pendingScrubRel
        if (t < 0 || baseUs < 0) return
        pendingScrubRel = -1L
        lastScrubSeekMs = SystemClock.uptimeMillis()
        engine.seekTo(baseUs + t)
    }

    override fun onSpanTap(layerId: Int) {
        selectedLayerId = if (selectedLayerId == layerId) 0 else layerId
        refreshLayerUi()
    }

    // ── Retiming a rule on the timeline (2026-11-28; the core's LayerEdits.withStart / withEnd, as on the PC) ──

    override fun onSpanEdgeBegin(ruleId: Int, start: Boolean): Boolean {
        val set = layerSet ?: return false
        if (!editMode || followRunning || ruleDragBase != null || set.rules.none { it.id == ruleId }) return false
        if (engine.isPlaying) pauseAll()
        ruleDragBase = set
        return true
    }

    override fun onSpanEdge(ruleId: Int, start: Boolean, timeUs: Long, released: Boolean) {
        val base = ruleDragBase ?: return
        val rule = base.rules.firstOrNull { it.id == ruleId } ?: return
        val duration = durationRel()
        val next = if (start) LayerEdits.withStart(rule, timeUs, duration) else LayerEdits.withEnd(rule, timeUs, duration)
        val shown = base.withRuleReplaced(next)
        if (shown != layerSet) {
            // Each step is on show at once (timeline, outlines, the frame below); saved and undoable on release.
            layerSet = shown
            engine.layers = shown
            refreshTimelineSpans()
        }
        val edgeUs = (if (start) next.t0Us else next.t1Us).coerceIn(0L, duration)
        // A motion field rounds to whole windows; anything further off means the end stopped at a limit.
        val slack = if (rule is LayerRule.MotionField) rule.windowUs / 2 + 1 else 1_000L
        val stuck = abs(edgeUs - timeUs.coerceIn(0L, duration)) > slack
        val frame = ruleEdgeFrame(next, start, duration)
        timeline.positionUs = frame
        onScrub(frame, released)
        if (!released) {
            pendingInfo = String.format(Locale.US, "规则 #%d %s %.3f s", ruleId, if (start) "起点" else "终点", edgeUs / 1e6) +
                if (stuck) "（${LayerEdits.retimeLimitText(rule)}）" else " · 松手生效"
        } else {
            ruleDragBase = null
            layerSet = base
            if (shown != base) applyLayerSet(shown) else installLayerSet(base)
            pendingInfo = if (shown != base) {
                "规则 #$ruleId → ${LayerEdits.spanText(next, duration)}（撤销可退回）"
            } else {
                "规则 #$ruleId 没有变：${LayerEdits.retimeLimitText(rule)}"
            }
        }
        updateStatus()
    }

    override fun onSpanEdgeTap(ruleId: Int, start: Boolean) {
        val rule = layerSet?.rules?.firstOrNull { it.id == ruleId } ?: return
        if (engine.isPlaying) pauseAll()
        val duration = durationRel()
        val frame = ruleEdgeFrame(rule, start, duration)
        timeline.positionUs = frame
        onScrub(frame, released = true)
        pendingInfo = String.format(
            Locale.US, "规则 #%d %s %.3f s（%s）· 拖这个把手改", ruleId, if (start) "起点" else "终点",
            (if (start) rule.t0Us else rule.t1Us).coerceIn(0L, duration) / 1e6, LayerEdits.spanText(rule, duration)
        )
        updateStatus()
    }

    /** The frame that shows a rule's end: the first window inside it for its start, the last one for its end. */
    private fun ruleEdgeFrame(rule: LayerRule, start: Boolean, duration: Long): Long {
        val t0 = rule.t0Us.coerceIn(0L, duration)
        val t1 = rule.t1Us.coerceIn(0L, duration)
        return if (start) minOf(t0 + SELECT_WINDOW_US, t1) else t1
    }

    /**
     * Ends a drag of a rule's end that the timeline did not finish: kept as one undo step ([keep]: before another edit
     * lands on top of it, or when edit mode closes), or dropped (an undo during the drag).
     */
    private fun endRuleDrag(keep: Boolean) {
        val base = ruleDragBase ?: return
        ruleDragBase = null
        // The rest of the gesture does nothing now, so its release will not end the scrub its steps began.
        endScrubbing()
        val shown = layerSet ?: return
        layerSet = base
        if (keep && shown != base) applyLayerSet(shown) else installLayerSet(base)
    }

    // ── Edit mode and selection ───────────────────────────────────────────

    private fun setEditMode(on: Boolean) {
        if (on && index == null) return
        editMode = on
        if (on && engine.isPlaying) pauseAll()
        overlay.interactive = on
        overlay.hint = if (on) "点选集团，或拖动框选 · 再设定时间窗 · ✂ 删除 / 隔离 / 标注" else null
        btnEditMode.isSelected = on
        btnEditMode.setTextColor(
            ContextCompat.getColor(requireContext(), if (on) R.color.brand_cyan else R.color.text_secondary)
        )
        editWindowRow.visibility = if (on) View.VISIBLE else View.GONE
        editActionRow.visibility = if (on) View.VISIBLE else View.GONE
        if (!on) {
            endRuleDrag(keep = true)
            clearPending()
        }
        // The selected layer's spans get end grips on the timeline only here, where undo is at hand.
        timeline.spanEditing = on
        refreshLayerUi()
    }

    /**
     * A tap or marquee made while the frame is still being presented (a refresh after an edit, a seek) waits for it
     * (2026-11-28): the engine clears its activity map when a job starts and fills it as it presents, so a tap read
     * then saw part of the frame, or none of it. It runs when the engine reports the frame complete; a scrub drops it.
     */
    private var deferredSelection: (() -> Unit)? = null

    /** Drops a tap still waiting for its frame (a scrub, step or play), and the status line's promise of it. */
    private fun dropDeferredSelection() {
        if (deferredSelection == null) return
        deferredSelection = null
        if (pendingInfo == WAITING_FOR_FRAME) {
            pendingInfo = ""
            updateStatus()
        }
    }

    private fun deferUntilFrameReady(selection: () -> Unit): Boolean {
        if (engine.frameReady) return false
        deferredSelection = selection
        // The previous selection is not what this tap asked for: 删除 or ＋关键帧 meanwhile must not commit it.
        pendingBox = null
        pendingMask = null
        pendingKeyUs = -1L
        pendingInfo = WAITING_FOR_FRAME
        refreshPendingUi()
        return true
    }

    override fun onTap(sensorX: Int, sensorY: Int) {
        if (!editMode) return
        if (engine.isPlaying) pauseAll()
        if (deferUntilFrameReady { onTap(sensorX, sensorY) }) return
        val nowUs = engine.positionUs
        if (nowUs < 0) return
        val sel = ClusterSelector.selectAt(engine.activity, sensorX, sensorY, nowUs.toInt(), SELECT_WINDOW_US)
        if (sel == null) {
            pendingInfo = LayerEdits.emptyTapText(layerSet, selectedLayerId, 0, engine.layersApplied, SELECT_WINDOW_US.toLong())
            updateStatus()
            return
        }
        pendingMask = sel.mask
        setPendingBox(Rect(sel.x0, sel.y0, sel.x1, sel.y1), sel.summary(), nowUs)
    }

    override fun onMarquee(x0: Int, y0: Int, x1: Int, y1: Int) {
        if (!editMode) return
        if (engine.isPlaying) pauseAll()
        if (deferUntilFrameReady { onMarquee(x0, y0, x1, y1) }) return
        val nowUs = engine.positionUs
        if (nowUs < 0) return
        val n = ClusterSelector.countActive(engine.activity, x0, y0, x1, y1, nowUs.toInt(), SELECT_WINDOW_US)
        pendingMask = null
        setPendingBox(Rect(x0, y0, x1, y1), "框选 ${x1 - x0}×${y1 - y0} @ ($x0,$y0) · 当前 ${fmt(n.toLong())} 活跃像素", nowUs)
    }

    /** [nowUs]: the engine's position the selection was made at (absolute µs, as the activity map holds them). */
    private fun setPendingBox(rect: Rect, info: String, nowUs: Long) {
        pendingBox = rect
        pendingInfo = info
        // From the engine's own position, the one the selection was measured at: positionRelUs is the last posted
        // position, up to a frame or so behind a tap that paused playback.
        pendingKeyUs = if (baseUs >= 0) LayerEdits.keyTimeFor(nowUs - baseUs, SELECT_WINDOW_US.toLong()) else -1L
        pendingViewB = engine.layersApplied
        if (pendingT0 < 0) {
            val t0 = LayerEdits.defaultWindowStart(positionRelUs)
            setPendingWindow(t0, t0 + LayerEdits.DEFAULT_WINDOW_US)
        } else {
            refreshPendingUi()
        }
    }

    private fun setPendingWindow(t0: Long, t1: Long) {
        val (start, end) = LayerEdits.clampWindow(t0, t1, durationRel())
        pendingT0 = start
        pendingT1 = end
        refreshPendingUi()
    }

    private fun setPendingWindow(window: Pair<Long, Long>) = setPendingWindow(window.first, window.second)

    private fun setWindowLength(lengthUs: Long) {
        setPendingWindow(LayerEdits.windowOfLength(pendingT0, positionRelUs, lengthUs))
    }

    private fun refreshPendingUi() {
        val label = if (pendingBox != null && pendingT0 >= 0) {
            "%.2fs → %.2fs".format(pendingT0 / 1e6, pendingT1 / 1e6)
        } else ""
        overlay.setPending(pendingBox, label, pendingMask)
        if (pendingT0 >= 0) timeline.setPending(pendingT0, pendingT1) else timeline.clearPending()
        refreshAddKeyButton()
        updateStatus()
    }

    /** The selected layer's track, the one a new keyframe goes to ([LayerEdits.keyTarget]). */
    private fun keyTarget(): LayerRule.Track? = layerSet?.let { LayerEdits.keyTarget(it, selectedLayerId) }

    private fun refreshAddKeyButton() {
        val target = keyTarget()
        val can = pendingBox != null && target != null
        btnAddKey.isEnabled = can
        btnAddKey.alpha = if (can) 1f else 0.4f
        val canRemove = (target?.keys?.size ?: 0) > 1
        btnRemoveKey.isEnabled = canRemove
        btnRemoveKey.alpha = if (canRemove) 1f else 0.4f
        val follow = followRunning || (target != null && index != null)
        btnLayerFollow.isEnabled = follow
        btnLayerFollow.alpha = if (follow) 1f else 0.4f
        btnLayerFollow.text = if (followRunning) "跟踪中…" else "跟踪"
    }

    /**
     * Follows the selected layer's track from its last keyframe to its end ([KeyframeTracker.follow] in the background;
     * the tap's 40 ms window, one step per window) and adds the steps as keyframes, one undoable edit. It looks at the
     * view the object was tapped in ([KeyframeTracker.View.forFollow], the desktop's rule). Tapping the chip again while
     * it runs cancels it; a track that changed meanwhile (undone, given a keyframe) keeps what it has.
     */
    private fun followSelectedTrack() {
        if (followRunning) {
            followCancelled = true
            return
        }
        val idx = index ?: return
        val track = keyTarget()
        if (track == null) {
            pendingInfo = "先选中一条轨迹（点选提交的层）"
            updateStatus()
            return
        }
        val set = layerSet ?: return
        followRunning = true
        followCancelled = false
        refreshAddKeyButton()
        val followView = KeyframeTracker.View.forFollow(set, track, engine.layersApplied, tapViews[track.id]?.takeIf { it.matches(track) }, mlpfCache)
        pendingInfo = String.format(
            Locale.US, "正在跟踪层 %d 的物体，到 %.2f s，看%s…（再点「跟踪中」取消）", track.layerId, track.t1Us / 1e6, followView.label
        )
        updateStatus()
        val file = rawFile
        val g = geometry
        Thread({
            // Where it has got to, at most every quarter second.
            var shownAt = 0L
            val progress = { tRel: Long, keys: Int, back: Boolean ->
                val now = SystemClock.elapsedRealtime()
                if (now - shownAt > 250L) {
                    shownAt = now
                    handler.post {
                        if (view != null && followRunning) {
                            pendingInfo = String.format(
                                Locale.US, "正在跟踪层 %d：%s %.2f s（%s %.2f s），%d 个关键帧，看%s…（再点「跟踪中」取消）",
                                track.layerId, if (back) "往回到" else "已到", tRel / 1e6, if (back) "起点" else "终点",
                                (if (back) track.t0Us else track.t1Us) / 1e6, keys, followView.label
                            )
                            updateStatus()
                        }
                    }
                }
            }
            val outcome = runCatching {
                KeyframeTracker.follow(
                    file, idx, g, track, SELECT_WINDOW_US, SELECT_WINDOW_US.toLong(), view = followView, onStep = progress
                ) { followCancelled }
            }
            handler.post {
                if (view == null) return@post
                followRunning = false
                val run = outcome.getOrNull()
                val current = layerSet
                // Rules are immutable: the same object is the same track; another one (undone and committed again
                // under the id, or given a keyframe meanwhile) does not get steps measured from the old one.
                val same = current?.rules?.firstOrNull { it.id == track.id } === track
                pendingInfo = when {
                    run == null -> "跟踪失败：${outcome.exceptionOrNull()?.message ?: "?"}"
                    current == null || !same -> "跟踪的结果没有加上：跟踪期间这条轨迹改过了，请重新跟踪"
                    // Cancelled (often because it drifted): nothing it found is added.
                    run.stop == KeyframeTracker.Stop.CANCELLED || run.backStop == KeyframeTracker.Stop.CANCELLED -> "跟踪已取消，没有加关键帧"
                    run.steps.isEmpty() -> "跟踪：没有新的关键帧（往后 ${run.stop.label}${run.backStop?.let { "，往回 ${it.label}" } ?: ""}）"
                    else -> {
                        val result = LayerEdits.addKeys(current, track, run.steps, holdUs = SELECT_WINDOW_US / 2L)
                        selectedLayerId = result.layerId
                        applyLayerSet(result.set)
                        val skipped = if (run.coasted > 0) "（其间 ${run.coasted} 步没接上，按预测跳过）" else ""
                        val back = when {
                            run.backSteps > 0 -> "，其中 ${run.backSteps} 个在原来的第一帧之前"
                            run.backStop != null && run.backStop != KeyframeTracker.Stop.END -> "（往回没有接上：${run.backStop?.label}）"
                            else -> ""
                        }
                        val keys = (result.rule as LayerRule.Track).keys
                        String.format(
                            Locale.US, "跟踪 → 层 %d：加了 %d 个关键帧%s%s，%.2f–%.2f s（往后 %s，看%s）",
                            result.layerId, run.steps.size, skipped, back, keys.first().tUs / 1e6, keys.last().tUs / 1e6,
                            run.stop.label, followView.label
                        )
                    }
                }
                refreshAddKeyButton()
                updateStatus()
            }
        }, "follow").apply { isDaemon = true; start() }
    }

    /**
     * The pending selection as a keyframe of the selected layer's track, in the middle of the tap's 40 ms window
     * ([LayerEdits.addKey], the desktop's command): commit a tap, step on, tap the object again, add — the cut follows.
     */
    private fun addKeyToSelectedTrack() {
        val set = layerSet ?: return
        val box = pendingBox
        val track = keyTarget()
        if (box == null || track == null || positionRelUs < 0) {
            pendingInfo = if (box == null) "先点选一个区域" else "先选中一条轨迹（点选提交的层）"
            updateStatus()
            return
        }
        // The frame the shape was measured on, not the one on screen now (the selection survives stepping on).
        val t = if (pendingKeyUs >= 0) pendingKeyUs else LayerEdits.keyTimeFor(positionRelUs, SELECT_WINDOW_US.toLong())
        val result = LayerEdits.addKey(
            set, track, LayerEdits.Selection(box.left, box.top, box.right, box.bottom, pendingMask), t,
            holdUs = SELECT_WINDOW_US / 2L,
            replaceWithinUs = SELECT_WINDOW_US / 2L
        )
        selectedLayerId = result.layerId
        clearPending()
        applyLayerSet(result.set)
        val rule = result.rule
        pendingInfo = String.format(
            Locale.US, "关键帧 → 层 %d：共 %d 帧，这一帧在 %.2f s（%.2f–%.2f s）",
            result.layerId, (rule as LayerRule.Track).keys.size, t / 1e6, rule.t0Us / 1e6, rule.t1Us / 1e6
        )
        updateStatus()
    }

    /**
     * Drops the selected layer's track keyframe nearest to the frame on screen (its 40 ms measurement window's middle,
     * within one step), one undoable edit ([LayerEdits.removeKey], the desktop's command).
     */
    private fun removeKeyFromSelectedTrack() {
        val set = layerSet ?: return
        val track = keyTarget() ?: return
        if (positionRelUs < 0) return
        // The keyframe whose shape the overlay draws at the frame on screen (the nearest one, ties to the later).
        val t = positionRelUs
        val result = LayerEdits.removeKey(set, track, t, SELECT_WINDOW_US.toLong())
        if (result == null) {
            pendingInfo = if (track.keys.size < 2) "这条轨迹只有一个关键帧，不能再删" else
                String.format(Locale.US, "%.2f s 附近 %d ms 内没有这条轨迹的关键帧", t / 1e6, SELECT_WINDOW_US / 1000)
            updateStatus()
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
        applyLayerSet(result.set)
        pendingInfo = String.format(
            Locale.US, "删掉关键帧 → 层 %d：去掉 %.2f s 那一帧，还剩 %d 帧（%.2f–%.2f s 不变）",
            result.layerId, removed.tUs / 1e6, left.size, result.rule.t0Us / 1e6, result.rule.t1Us / 1e6
        )
        updateStatus()
    }

    private fun clearPending() {
        pendingBox = null
        pendingMask = null
        pendingT0 = -1L
        pendingT1 = -1L
        pendingInfo = ""
        pendingKeyUs = -1L
        // 取消 (and leaving edit mode) also drops a tap still waiting for its frame.
        deferredSelection = null
        refreshPendingUi()
    }

    /**
     * The selection over its window as a new layer with one rule ([LayerEdits.commit], the core's, shared with the
     * desktop): a tapped cluster keeps its pixel shape as a one-keyframe track, a marquee becomes a box rule.
     */
    private fun commitPending(kind: LayerEdits.Commit) {
        val set = layerSet ?: return
        val box = pendingBox
        if (box == null || pendingT0 < 0) {
            pendingInfo = "先点选或框选一个区域"
            updateStatus()
            return
        }
        val result = LayerEdits.commit(
            set,
            LayerEdits.Selection(box.left, box.top, box.right, box.bottom, pendingMask),
            pendingT0,
            pendingT1,
            kind,
            keyUs = if (pendingKeyUs >= 0) pendingKeyUs else pendingT0
        )
        selectedLayerId = result.layerId
        val committed = result.rule
        if (committed is LayerRule.Track) {
            tapViews[committed.id] = KeyframeTracker.TapView(
                committed.id, result.layerId, set, pendingViewB, SELECT_WINDOW_US, committed.keys.single()
            )
        }
        clearPending()
        applyLayerSet(result.set)
    }

    // ── Layer set lifecycle ───────────────────────────────────────────────

    private fun applyLayerSet(next: LayerSet) {
        // A drag of a rule's end still under way becomes its own step first; [next] was made from what it showed.
        if (ruleDragBase != null) endRuleDrag(keep = true)
        // An edit that changes nothing (全部显示 with everything shown) is no step: it must not clear what redo holds.
        if (next == layerSet) return
        layerSet?.let {
            undo.push(it)
            while (undo.size > UNDO_DEPTH) undo.removeLast()
        }
        redo.clear()
        installLayerSet(next)
    }

    private fun undoLast() {
        // During a drag of a rule's end, undo cancels it: back to the set from before the drag, the stacks untouched.
        if (ruleDragBase != null) {
            endRuleDrag(keep = false)
            return
        }
        val previous = undo.pollFirst() ?: return
        layerSet?.let {
            redo.push(it)
            while (redo.size > UNDO_DEPTH) redo.removeLast()
        }
        if (previous.layer(selectedLayerId) == null) selectedLayerId = 0
        installLayerSet(previous)
    }

    private fun redoLast() {
        if (ruleDragBase != null) return
        val next = redo.pollFirst() ?: return
        layerSet?.let {
            undo.push(it)
            while (undo.size > UNDO_DEPTH) undo.removeLast()
        }
        if (next.layer(selectedLayerId) == null) selectedLayerId = 0
        installLayerSet(next)
    }

    private fun installLayerSet(set: LayerSet) {
        // A set installed from elsewhere while an end drag runs (a reload) ends the drag; its last step is dropped.
        if (ruleDragBase != null) {
            ruleDragBase = null
            endScrubbing()
        }
        val previous = layerSet
        layerSet = set
        engine.layers = set
        renderer.setLayerPalette(LayerPalette.of(set))
        saveSidecar(set)
        refreshLayerUi()
        refreshMlpfCacheHint()
        if (!engine.isPlaying) {
            engine.refreshFrame()
        } else if (set.isStateful && previous?.isStateful != true) {
            // A noise rule appearing mid-play would start from an empty surface; seeking to
            // "now" replays the warm-up so its first verdicts are exact.
            engine.seekTo(engine.intendedPositionUs)
        }
    }

    private fun saveSidecar(set: LayerSet) {
        val text = set.toJson()
        val target = layersFile
        io.execute {
            runCatching {
                val tmp = File(target.parentFile, target.name + ".tmp")
                tmp.writeText(text)
                if (!tmp.renameTo(target)) {
                    target.delete()
                    tmp.renameTo(target)
                }
            }.onFailure { android.util.Log.e("PlaybackFragment", "cannot write layers.json", it) }
        }
    }

    // ── Automatic layering ───────────────────────────────────────────────

    /**
     * Two sequential passes over the whole RAW on a background thread ([AutoLayerAnalyzer]);
     * the result lands in the layer set as ordinary layers and rules (undoable, saved to the
     * sidecar). A second tap while it runs cancels it.
     */
    private fun runAutoLayering() {
        val idx = index ?: return
        if (autoRunning) {
            autoCancelled = true
            autoStatus = "自动分层：正在取消…"
            updateStatus()
            return
        }
        autoRunning = true
        autoCancelled = false
        autoStatus = "自动分层：统计遍 0%"
        updateStatus()
        val base = baseUs
        val file = rawFile
        val size = geometry
        Thread({
            val analyzer = AutoLayerAnalyzer(baseUs = base, width = size.width, height = size.height)
            val outcome = runCatching {
                decodeWhole(file, idx, "统计遍") { xyp, ts, count -> analyzer.offerStatistics(xyp, ts, 0, count) }
                analyzer.finishStatistics()
                decodeWhole(file, idx, "运动遍") { xyp, ts, count -> analyzer.offerMotion(xyp, ts, 0, count) }
                analyzer.finish()
            }
            handler.post {
                autoRunning = false
                if (view == null) return@post
                if (autoCancelled) {
                    autoStatus = "自动分层已取消"
                } else {
                    outcome.onSuccess { result ->
                        autoStatus = result.report.describe()
                        layerSet?.let { applyLayerSet(it.withAutoLayers(result)) }
                    }.onFailure { t ->
                        android.util.Log.e("PlaybackFragment", "auto layering failed", t)
                        autoStatus = "自动分层失败：${t.message ?: t.javaClass.simpleName}"
                    }
                }
                updateStatus()
            }
        }, "auto-layers").apply { isDaemon = true; start() }
    }

    /**
     * The phone-side motion-field supplier: a background rule from the session's `imu.bin` over the
     * recording ([ImuMotionField]), inserted below every existing rule so objects, noise and hot
     * pixels keep carving it; an existing motion-field rule's window grid is followed, since all of
     * them must share one. Focal length and gyro axes are the uncalibrated defaults
     * ([IMU_FOCAL_PX], gy / -gx) until a recording with IMU has been fitted against CMax
     * (`tools/imu_motion_field.py --calibrate`); the rule's `source` records them.
     */
    private fun addImuMotionField() {
        val set = layerSet ?: return
        val dir = rawFile.parentFile ?: return
        if (!File(dir, "imu.bin").isFile) {
            autoStatus = "IMU 运动场：录像目录没有 imu.bin"
            updateStatus()
            return
        }
        val existing = set.rules.filterIsInstance<LayerRule.MotionField>().firstOrNull { it.enabled }
        val windowUs = existing?.windowUs ?: IMU_WINDOW_US
        val startRel = existing?.t0Us ?: 0L
        val endRel = maxOf(durationRel(), existing?.t1Us ?: 0L)
        val layerId = set.nextLayerId()
        val rule = ImuMotionField.ruleForSession(
            dir, baseUs + startRel, baseUs + endRel, baseUs,
            ImuMotionField.Config(IMU_FOCAL_PX, windowUs = windowUs), set.nextRuleId(), layerId
        )
        if (rule == null) {
            autoStatus = "IMU 运动场：meta.json 没有 clock_offset_us，或区间内没有陀螺样本"
            updateStatus()
            return
        }
        val layer = EventLayer(layerId, "背景（IMU）", LayerSet.paletteColor(layerId), visible = true, kind = LayerKind.BACKGROUND)
        applyLayerSet(set.withLayer(layer).withRuleFirst(rule))
        val sampled = rule.present.count { it }
        autoStatus = "IMU 运动场：${rule.windows} 窗，${sampled} 窗有陀螺样本，f = ${IMU_FOCAL_PX.toInt()} px，轴 gy / −gx（未标定）"
        updateStatus()
    }

    /**
     * Decodes the whole RAW in file order on the calling thread, the index spans ahead decoding
     * on the common pool ([Evt3ParallelDecoder]); progress on the status line is spans done.
     */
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
                handler.post {
                    if (view != null && autoRunning && !autoCancelled) {
                        autoStatus = "自动分层：$label $percent%"
                        updateStatus()
                    }
                }
            }
            !autoCancelled
        }
        if (autoCancelled) throw InterruptedException("cancelled")
    }

    private fun toggleAb() {
        val applied = !engine.layersApplied
        engine.layersApplied = applied
        btnAb.text = if (applied) "B 编辑后" else "A 原始"
        btnAb.isSelected = !applied
        btnAb.setTextColor(
            ContextCompat.getColor(requireContext(), if (applied) R.color.brand_cyan else R.color.brand_amber)
        )
        if (!engine.isPlaying) engine.refreshFrame()
        updateStatus()
    }

    /**
     * Colour by layer: every presented event is drawn in its layer's chip colour (OFF events
     * pulled towards the background), base events keep the polarity colours. Works on the A view
     * too, which shows the segmentation without removing anything.
     */
    private fun toggleLayerColors() {
        val on = !renderer.colorByLayer
        renderer.colorByLayer = on
        btnLayerColors.isSelected = on
        btnLayerColors.text = if (on) "◉ 分层色" else "◐ 分层色"
        // Slots travel with the events, so a paused frame presented without ids has none yet.
        if (!engine.isPlaying) engine.refreshFrame()
    }

    // ── Layer UI ──────────────────────────────────────────────────────────

    private fun refreshLayerUi() {
        val set = layerSet
        layerChips.removeAllViews()
        val hasLayers = set != null && set.layers.isNotEmpty()
        layerChipsScroll.visibility = if (hasLayers || editMode) View.VISIBLE else View.GONE
        if (set != null) {
            layerChips.addView(
                makeChip(
                    text = (if (set.baseVisible) "◼ " else "◻ ") + "原始",
                    color = ContextCompat.getColor(requireContext(), R.color.text_secondary),
                    selected = false,
                    onClick = { applyLayerSet(set.withBaseVisible(!set.baseVisible)) },
                    onLongClick = null
                )
            )
            for (layer in set.layers) {
                layerChips.addView(
                    makeChip(
                        text = (if (layer.visible) "◼ " else "◻ ") + layer.name,
                        color = layer.colorArgb,
                        selected = layer.id == selectedLayerId,
                        onClick = {
                            selectedLayerId = if (selectedLayerId == layer.id) 0 else layer.id
                            refreshLayerUi()
                        },
                        onLongClick = {
                            applyLayerSet(set.withLayerVisible(layer.id, !layer.visible))
                            true
                        }
                    )
                )
            }
        }
        val selected = set?.layer(selectedLayerId)
        layerActionRow.visibility = if (selected != null) View.VISIBLE else View.GONE
        if (selected != null) btnLayerToggle.text = if (selected.visible) "隐藏" else "显示"
        btnUndo.isEnabled = undo.isNotEmpty()
        btnUndo.alpha = if (undo.isNotEmpty()) 1f else 0.4f
        btnRedo.isEnabled = redo.isNotEmpty()
        btnRedo.alpha = if (redo.isNotEmpty()) 1f else 0.4f
        refreshAddKeyButton()
        refreshOverlayBoxes()
        refreshTimelineSpans()
        updateStatus()
    }

    private fun makeChip(
        text: String,
        color: Int,
        selected: Boolean,
        onClick: () -> Unit,
        onLongClick: (() -> Boolean)?
    ): Button = Button(requireContext()).apply {
        this.text = text
        setTextColor(color)
        textSize = 12f
        isAllCaps = false
        setTypeface(typeface, Typeface.BOLD)
        // Same as the EditChip style: a 48 dp touch area around a 40 dp visible chip.
        setBackgroundResource(R.drawable.bg_chip_touch)
        isSelected = selected
        minWidth = resources.getDimensionPixelSize(R.dimen.chip_touch_min_width)
        minimumWidth = minWidth
        minHeight = 0
        minimumHeight = 0
        setPadding(dp(10), 0, dp(10), 0)
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            resources.getDimensionPixelSize(R.dimen.chip_touch_height)
        ).apply {
            marginEnd = dp(6)
        }
        setOnClickListener { onClick() }
        if (onLongClick != null) setOnLongClickListener { onLongClick() }
    }

    /** The rules' outlines at the current position ([LayerEdits.outlinesAt], the core's, shared with the desktop). */
    private fun refreshOverlayBoxes() {
        val set = layerSet
        if (set == null) {
            overlay.setBoxes(emptyList())
            return
        }
        overlay.setBoxes(
            LayerEdits.outlinesAt(set, positionRelUs, selectedLayerId, geometry.width, geometry.height).map { o ->
                EditOverlayView.Box(
                    id = o.ruleId,
                    x0 = o.x0, y0 = o.y0, x1 = o.x1, y1 = o.y1,
                    color = o.color,
                    label = o.label,
                    active = o.active,
                    hidden = o.hidden,
                    selected = o.selected,
                    mask = o.mask
                )
            }
        )
    }

    private fun refreshTimelineSpans() {
        val set = layerSet
        if (set == null) {
            timeline.setSpans(emptyList())
            return
        }
        val duration = durationRel()
        timeline.setSpans(set.rules.mapNotNull { rule ->
            val layer = set.layer(rule.layerId) ?: return@mapNotNull null
            EditTimelineView.Span(
                layerId = layer.id,
                t0Us = rule.t0Us,
                t1Us = minOf(rule.t1Us, duration.coerceAtLeast(rule.t0Us + 1L)),
                color = layer.colorArgb,
                hidden = !set.isLayerVisible(layer.id),
                selected = layer.id == selectedLayerId,
                keyTimesUs = (rule as? LayerRule.Track)?.keys?.takeIf { it.size > 1 }?.map { it.tUs }?.toLongArray(),
                ruleId = rule.id
            )
        })
    }

    private fun updateStatus() {
        val sb = StringBuilder()
        // What the current action says comes first: the status keeps five lines and cuts the end.
        val next = if (pendingInfo.isEmpty() && editMode && pendingBox == null && !followRunning) keyTarget() else null
        val line = when {
            pendingInfo.isNotEmpty() -> pendingInfo
            next != null -> String.format(
                Locale.US, "选中了层 %d 的轨迹（%d 帧）：往后走几帧点同一个物体再按「＋关键帧」，或按「跟踪」补全整个时间窗",
                next.layerId, next.keys.size
            )
            editMode && pendingBox == null && selectedLayerId != 0 && layerSet?.rules?.any { it.layerId == selectedLayerId } == true ->
                "选中了层 $selectedLayerId：拖时间线上它色条两端的青色把手改起止，点把手跳到那一端"
            else -> ""
        }
        if (line.isNotEmpty()) sb.append(line).append('\n')
        if (autoStatus.isNotEmpty()) sb.append(autoStatus).append('\n')
        if (mlpfCacheStatus.isNotEmpty()) sb.append(mlpfCacheStatus).append('\n')
        val stats = engine.layerStats
        if (stats.input > 0L) {
            if (engine.layersApplied) {
                val pct = stats.removed * 100.0 / stats.input
                sb.append("本段隐藏 ${fmt(stats.removed)} / ${fmt(stats.input)} 事件 (${"%.1f".format(pct)}%)")
            } else {
                sb.append("A 原始流 · 本段 ${fmt(stats.input)} 事件")
            }
        }
        val set = layerSet
        if (sb.isEmpty() && set != null && set.layers.isNotEmpty()) {
            sb.append("${set.layers.size} 层 · ${set.rules.size} 条规则")
        }
        if (sb.isNotEmpty()) tvEditStatus.text = sb.trimEnd()
    }

    private fun fmt(n: Long): String = String.format(Locale.US, "%,d", n)

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    // ── MLPF research path (unchanged) ────────────────────────────────────

    private fun updateMlpfModeUi() {
        btnMlpfMode.setText(when (engine.mlpfMode) {
            MlpfPlaybackMode.BYPASS -> R.string.mlpf_mode_bypass
            MlpfPlaybackMode.SHADOW -> R.string.mlpf_mode_shadow
            MlpfPlaybackMode.FILTER -> R.string.mlpf_mode_filter
        })
        btnMlpfMode.contentDescription = getString(when (engine.mlpfMode) {
            MlpfPlaybackMode.BYPASS -> R.string.mlpf_mode_bypass_description
            MlpfPlaybackMode.SHADOW -> R.string.mlpf_mode_shadow_description
            MlpfPlaybackMode.FILTER -> R.string.mlpf_mode_filter_description
        })
    }

    private fun showMlpfMetrics(metrics: MlpfDenoiserMetrics) {
        if (engine.mlpfMode == MlpfPlaybackMode.BYPASS) return
        if (metrics.inputEvents == 0L) {
            tvMlpfStats.setText(R.string.mlpf_stats_waiting)
            return
        }
        val regressionSuffix = if (metrics.timestampRegressions > 0) {
            getString(R.string.mlpf_timestamp_regressions, metrics.timestampRegressions)
        } else ""
        tvMlpfStats.text = getString(
            R.string.mlpf_stats_format,
            metrics.processingMevPerSecond,
            metrics.realtimeFactor,
            metrics.retentionRatio * 100.0,
            metrics.p95BatchNanos / 1_000_000.0,
            regressionSuffix
        )
    }

    override fun onDestroyView() {
        super.onDestroyView()
        indexCancelled = true
        autoCancelled = true
        mlpfCacheCancelled = true
        followCancelled = true
        pageGone = true
        handler.removeCallbacksAndMessages(null)
        // onViewCreated returns early without a path, before the engine exists.
        if (::engine.isInitialized) {
            engine.stop()
            engine.mlpfCache = null
        }
        mlpfCache?.close()
        mlpfCache = null
        // A cache handed over by a background thread whose post was just dropped.
        mlpfCacheHandover.getAndSet(null)?.close()
        videoView?.stopPlayback()
        io.shutdown()
    }
}
