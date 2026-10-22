package com.example.handyevent

import android.content.Context
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit

/** What the user asked the event stream to be doing. */
enum class AlgorithmMode { OFF, VIBRATION, DETECTION, DUAL_DETECTION }

data class AlgorithmModeState(
    val mode: AlgorithmMode = AlgorithmMode.OFF,
    /** Authoritative for DETECTION. For VIBRATION the coordinator's own status flow wins. */
    val phase: AlgorithmPhase = AlgorithmPhase.OFF,
    val message: String? = null
)

/**
 * The single owner of which algorithm is consuming the event stream.
 *
 * Process-scoped rather than fragment-scoped because everything it switches outlives the
 * fragment -- the vibration coordinator is a MainActivity singleton and the inference engines
 * live on EventStreamRepository -- so state held in a fragment would desync on every rotate or
 * trip into settings, and there would be nothing to serialise a slow start against a fast
 * second tap.
 *
 * Every transition runs on one thread. That is not defensive habit: enableMosLive assigns the
 * engine only after a several-hundred-millisecond constructor and its "already enabled" check
 * is a plain read, so two callers racing would both construct. Serialising here is what makes
 * it safe, not the repository.
 *
 * The order inside a transition is always stop-then-start. The event stream dispatches to its
 * listeners in a plain loop on the USB decode thread, so a second engine does not merely waste
 * work -- it steals decode-thread time from capture, which is the one thing that must never
 * degrade.
 */
object AlgorithmModeController {
    private const val TAG = "AlgorithmMode"

    private val executor = Executors.newSingleThreadScheduledExecutor { runnable ->
        Thread(runnable, "algorithm-mode").apply { isDaemon = true }
    }

    @Volatile private var desired = AlgorithmMode.OFF
    private val _state = MutableStateFlow(AlgorithmModeState())
    val state: StateFlow<AlgorithmModeState> = _state.asStateFlow()

    /**
     * The detector's most recent statistics.
     *
     * There is exactly one caller of MosLiveEngine.snapshot(), and it is the scheduled task
     * below. The call is a read-modify-write of the previous sample and it zeroes the peak
     * score, so two callers would split the deltas between them and both would read low.
     * Everything that displays these numbers reads this field instead.
     */
    @Volatile
    var lastMosStats: MosLiveEngine.LiveStats? = null
        private set

    private var statsTask: ScheduledFuture<*>? = null   // touched only on the executor thread
    @Volatile private var independent: DagrLiveRuntime? = null
    private var independentTask: ScheduledFuture<*>? = null
    private val independentSuspended = MutableStateFlow(false)
    /** Read-only suspension signal, also used by isolated acceptance runtimes. */
    internal val dagrSuspended: StateFlow<Boolean> get() = independentSuspended.asStateFlow()

    internal fun suspendIndependent(suspended: Boolean) { independentSuspended.value = suspended }

    internal fun independentSnapshot(): IndependentCameraView? = independent?.snapshot()
    internal fun setDagrRoi(roi: DagrLiveRoi?) { independent?.setRoi(roi) }

    fun select(mode: AlgorithmMode, context: Context) {
        val appContext = context.applicationContext     // capture before leaving the caller
        desired = mode
        // LOADING for every target including OFF. Publishing OFF up front looks harmless but
        // says the transition is finished before it has started, and turning things off is
        // the slow direction -- disableMosLive joins a worker and destroys a Vulkan device.
        // Anything that waits on this state, a test or the UI, would race the teardown.
        _state.value = AlgorithmModeState(mode, AlgorithmPhase.LOADING)
        executor.execute { applyDesired(appContext) }
    }

    /**
     * Re-derives the mode from what is actually running.
     *
     * Needed because other code turns things off behind this controller's back: the thermal
     * listener disables the coordinator, and disconnecting the reader resets the stream. A
     * selector that trusted its own last write would show a mode that is no longer running.
     */
    fun resync(context: Context) {
        // A pending selection (including dual mode waiting for cameras) still owns user intent.
        if (_state.value.phase == AlgorithmPhase.LOADING) return
        val repository = EventStreamRepository.get()
        val coordinator = MainActivity.ensureSharedAlgorithms(context.applicationContext)
        val dual = independent?.snapshot()
        val actual = when {
            dual != null && dual.phase != AlgorithmPhase.OFF -> AlgorithmMode.DUAL_DETECTION
            repository.mosLive != null -> AlgorithmMode.DETECTION
            coordinator.status.value.phase != AlgorithmPhase.OFF -> AlgorithmMode.VIBRATION
            else -> AlgorithmMode.OFF
        }
        desired = actual
        _state.value = AlgorithmModeState(
            actual,
            if (actual == AlgorithmMode.DUAL_DETECTION) dual!!.phase
            else if (actual == AlgorithmMode.OFF) AlgorithmPhase.OFF else AlgorithmPhase.RUNNING,
            if (actual == AlgorithmMode.DUAL_DETECTION) dual!!.message else null
        )
    }

    /**
     * The lite engine's synthetic generator, the app's only exercise path without a camera.
     * Interlocked through the same executor as everything else, and stopped when it finishes:
     * previously this started a second engine on the main thread and nothing ever stopped it,
     * leaving it subscribed to the event stream for the rest of the process.
     */
    fun runSelfTest(context: Context) {
        val appContext = context.applicationContext
        desired = AlgorithmMode.OFF
        _state.value = AlgorithmModeState(AlgorithmMode.OFF, AlgorithmPhase.LOADING)
        executor.execute {
            val repository = EventStreamRepository.get()
            if (!stopEverything(appContext, repository)) {
                _state.value = AlgorithmModeState(AlgorithmMode.OFF, AlgorithmPhase.ERROR, "等待双路检测结束，请稍后重试")
                return@execute
            }
            val error = repository.enableSslaLive(appContext)
            if (repository.sslaLive == null) {
                _state.value = AlgorithmModeState(
                    AlgorithmMode.OFF, AlgorithmPhase.ERROR, error ?: "自检启动失败"
                )
                return@execute
            }
            repository.sslaLive?.startSelfTest()
            _state.value = AlgorithmModeState(AlgorithmMode.OFF, AlgorithmPhase.OFF, "自检运行中")
            executor.schedule(object : Runnable {
                override fun run() {
                    val engine = repository.sslaLive
                    if (engine == null) return
                    if (engine.isSelfTestRunning) {
                        executor.schedule(this, 1, TimeUnit.SECONDS)
                        return
                    }
                    repository.disableSslaLive()
                    _state.value = AlgorithmModeState(AlgorithmMode.OFF, AlgorithmPhase.OFF, "自检结束")
                }
            }, 1, TimeUnit.SECONDS)
        }
    }

    private fun applyDesired(appContext: Context) {
        val target = desired
        val repository = EventStreamRepository.get()
        val coordinator = MainActivity.ensureSharedAlgorithms(appContext)

        if (target != AlgorithmMode.DUAL_DETECTION && !stopIndependent()) {
            if (desired == target) _state.value = AlgorithmModeState(target, AlgorithmPhase.ERROR,
                "等待双路检测结束，请稍后重试")
            return
        }
        repository.disableSslaLive()

        if (target != AlgorithmMode.VIBRATION) {
            coordinator.disable()
            // disable() hands off to the coordinator's own worker, so its phase lags the
            // call. Waiting here is what makes "the selector says off" mean "nothing is
            // consuming the stream" rather than "nothing has been asked to yet".
            val deadline = System.nanoTime() + 2_000_000_000L
            while (coordinator.status.value.phase != AlgorithmPhase.OFF &&
                System.nanoTime() < deadline
            ) {
                Thread.sleep(10)
            }
        }
        if (target != AlgorithmMode.DETECTION) {
            stopStatsTask()
            repository.disableMosLive()     // blocks: joins the worker and destroys the engine
            repository.disableSslaLive()
        }
        // A newer selection is already queued; let it decide rather than half-applying this one.
        if (desired != target) return

        when (target) {
            AlgorithmMode.OFF ->
                _state.value = AlgorithmModeState(AlgorithmMode.OFF, AlgorithmPhase.OFF)

            AlgorithmMode.VIBRATION -> {
                coordinator.enable()
                val deadline = System.nanoTime() + 2_000_000_000L
                while (coordinator.status.value.phase == AlgorithmPhase.OFF &&
                    System.nanoTime() < deadline
                ) {
                    Thread.sleep(10)
                }
                _state.value = AlgorithmModeState(AlgorithmMode.VIBRATION, AlgorithmPhase.RUNNING)
            }

            AlgorithmMode.DETECTION -> {
                val error = repository.enableMosLive(appContext)
                if (desired != target) {
                    // The user switched away while this was starting. Without this the engine
                    // and its listener would outlive the selection that asked for them, with
                    // nothing left holding a reference to close them.
                    repository.disableMosLive()
                    return
                }
                // enable* returns null both for success and for "already on", so read back.
                if (repository.mosLive == null) {
                    desired = AlgorithmMode.OFF
                    Log.w(TAG, "detection failed to start: $error")
                    _state.value = AlgorithmModeState(
                        AlgorithmMode.OFF, AlgorithmPhase.ERROR, error ?: "MOS_S 启动失败"
                    )
                } else {
                    startStatsTask(repository)
                    _state.value =
                        AlgorithmModeState(AlgorithmMode.DETECTION, AlgorithmPhase.RUNNING)
                }
            }

            AlgorithmMode.DUAL_DETECTION -> {
                val runtime = try { independent ?: DagrLiveRuntime(appContext, independentSuspended) }
                catch (t: Throwable) {
                    Log.w(TAG, "dual detection failed to start", t)
                    if (desired == target) _state.value = AlgorithmModeState(target, AlgorithmPhase.ERROR,
                        t.message ?: "双路检测启动失败")
                    return
                }
                independent = runtime
                if (desired != target) { stopIndependent(); return }
                independentTask?.cancel(false)
                independentTask = executor.scheduleWithFixedDelay({
                    if (desired == AlgorithmMode.DUAL_DETECTION && independent === runtime) {
                        val view = runtime.snapshot()
                        _state.value = AlgorithmModeState(AlgorithmMode.DUAL_DETECTION, view.phase, view.message)
                    }
                }, 0, 100, TimeUnit.MILLISECONDS)
            }
        }
    }

    private fun stopEverything(appContext: Context, repository: EventStreamRepository): Boolean {
        MainActivity.ensureSharedAlgorithms(appContext).disable()
        stopStatsTask()
        repository.disableMosLive()
        repository.disableSslaLive()
        return stopIndependent()
    }

    private fun stopIndependent(): Boolean {
        independentTask?.cancel(false)
        independentTask = null
        val runtime = independent ?: return true
        runtime.close()
        if (!runtime.awaitClosed(5, TimeUnit.SECONDS)) return false
        independent = null
        return true
    }

    private fun startStatsTask(repository: EventStreamRepository) {
        stopStatsTask()
        statsTask = executor.scheduleWithFixedDelay({
            lastMosStats = repository.mosLive?.snapshot()
        }, 500, 500, TimeUnit.MILLISECONDS)
    }

    private fun stopStatsTask() {
        statsTask?.cancel(false)
        statsTask = null
        lastMosStats = null
    }
}
