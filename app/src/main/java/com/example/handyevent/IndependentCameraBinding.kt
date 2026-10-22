package com.example.handyevent

internal data class RgbSourceState(
    val generation: Long = 0,
    val active: Boolean = false,
    val timestampSource: RgbTimestampSource = RgbTimestampSource.UNKNOWN,
)

internal data class IndependentCameraView(
    val phase: AlgorithmPhase,
    val message: String,
    val rgb: RgbDetectionObservation? = null,
    val event: AlgorithmFrame? = null,
)

/** Source admission and display policy. It does not create temporal pairs or associated IDs. */
internal class IndependentCameraBinding(
    private val session: IndependentCameraSession,
    private val eventSource: () -> EventSourceState,
    private val rgbSource: () -> RgbSourceState,
    private val nanoTime: () -> Long = System::nanoTime,
    private val displayResultAgeNs: Long = 1_000_000_000L,
    private val canProcess: () -> Boolean = { true },
) : AutoCloseable {
    private val lock = Any()
    private var generations: Pair<Long, Long>? = null
    private var closed = false

    init { require(displayResultAgeNs > 0) }

    fun offerRgb(frame: OwnedRgbFrame): Boolean = synchronized(lock) {
        refreshLocked()
        val source = rgbSource()
        !closed && generations != null && source.active && frame.streamGeneration == source.generation &&
            frame.timestampSource == source.timestampSource && session.offerRgb(frame)
    }

    fun offerEvents(xyp: IntArray, ts: IntArray, count: Int, source: EventSourceState): Boolean = synchronized(lock) {
        refreshLocked()
        !closed && generations != null && source.active && source == eventSource() &&
            session.offerEvents(xyp, ts, count, source.generation)
    }

    /** Re-read authoritative sources on every input AND display access, including while idle. */
    fun snapshot(): IndependentCameraView = synchronized(lock) { refreshLocked() }

    private fun refreshLocked(): IndependentCameraView {
        if (closed) return IndependentCameraView(AlgorithmPhase.OFF, "双路检测已关闭")
        if (!canProcess()) {
            if (generations != null) session.stopStreams()
            generations = null
            return IndependentCameraView(AlgorithmPhase.LOADING, "检测已暂停")
        }
        val event = eventSource()
        val rgb = rgbSource()
        val waiting = when {
            !event.active && !rgb.active -> "请连接事件相机并开启 RGB"
            !event.active -> "等待事件相机"
            event.geometry != SensorGeometry(1280, 720) -> "当前事件相机尺寸不支持此模型"
            !rgb.active -> "请开启 RGB 相机"
            event.generation <= 0 || rgb.generation <= 0 -> "等待相机来源信息"
            else -> null
        }
        if (waiting != null) {
            if (generations != null) session.stopStreams()
            generations = null
            return IndependentCameraView(
                if (event.active && event.geometry != SensorGeometry(1280, 720)) AlgorithmPhase.ERROR else AlgorithmPhase.LOADING,
                waiting)
        }
        val next = event.generation to rgb.generation
        if (generations != next) {
            session.resetStreams(next.first, next.second)
            generations = next
        }
        val result = session.state.value
        if (result.rgbPhase == AlgorithmPhase.ERROR || result.eventPhase == AlgorithmPhase.ERROR)
            return IndependentCameraView(AlgorithmPhase.ERROR, "双路检测失败，请关闭后重试")
        if (result.rgbPhase != AlgorithmPhase.RUNNING || result.eventPhase != AlgorithmPhase.RUNNING)
            return IndependentCameraView(AlgorithmPhase.LOADING, "正在加载双路检测")

        val now = nanoTime()
        fun fresh(completed: Long) = now >= completed && now - completed <= displayResultAgeNs
        val rgbResult = result.rgb?.takeIf { it.streamGeneration == next.second && fresh(result.rgbCompletedNs) }
        val eventResult = result.event?.takeIf { it.streamGeneration == next.first && fresh(result.eventCompletedNs) }
        val message = when {
            rgbResult == null && eventResult == null -> "等待两路检测结果"
            rgbResult == null -> "等待 RGB 检测结果"
            eventResult == null -> "等待事件检测结果"
            else -> "两路独立检测 · 尚未关联目标"
        }
        return IndependentCameraView(AlgorithmPhase.RUNNING, message, rgbResult, eventResult)
    }

    override fun close() = synchronized(lock) {
        if (!closed) { closed = true; generations = null; session.close() }
    }
}
