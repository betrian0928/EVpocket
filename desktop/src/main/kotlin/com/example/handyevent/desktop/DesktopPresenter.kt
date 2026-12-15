package com.example.handyevent.desktop

import com.example.handyevent.EventPresenter
import com.example.handyevent.LayerPalette
import kotlin.math.exp

/**
 * The PC's [EventPresenter]: what the phone's `EventRenderer` draws on its Canvas path, done on the CPU into an ARGB
 * array. [com.example.handyevent.PlaybackEngine] pushes the events on its playback thread exactly as on the phone
 * (assignment pass, A/B compaction, layer ids); [render] draws the frame for the newest event time on the UI thread.
 *
 * Per pixel only the last event is kept (time, polarity, colour slot), as on the phone, and the colours are the
 * phone's: the accumulation window (Metavision dark: ON white, OFF blue on a blue-grey background) or the time surface
 * (exponential decay towards white), and colour by layer through a [LayerPalette] (ON in the layer's colour, OFF
 * pulled towards the background). Unlike the phone, nothing is thinned: the phone's preview queue samples bursts above
 * its frame budget, this presenter keeps every event, so a still frame is the exact accumulation of its window.
 *
 * Threads: [pushEventsBatch], [advanceEventClock], [start] and [stop] come from the playback thread, [render] and the
 * settings from the UI thread. The pixel arrays are shared without a lock: a frame drawn during playback can mix two
 * slices (as the phone's can), and a still frame is drawn after the engine's frame job has finished.
 */
class DesktopPresenter(val width: Int, val height: Int) : EventPresenter {

    enum class Mode { ACCUMULATION, TIME_SURFACE }

    companion object {
        /** The phone's Metavision-dark accumulation colours (`EventRenderer.ACCUM_BG / ACCUM_ON / ACCUM_OFF`). */
        const val ACCUM_BG = 0xFF1E2534.toInt()
        const val ACCUM_ON = 0xFFFFFFFF.toInt()
        const val ACCUM_OFF = 0xFF407EC8.toInt()
        const val WHITE = 0xFFFFFFFF.toInt()
        /** The phone's time-surface horizon (`EventRenderer.MAX_AGE_MS`). */
        const val MAX_AGE_MS = 300
        /** Pixel never touched since [start]. */
        const val NO_EVENT = Int.MIN_VALUE
    }

    @Volatile override var timelineRate: Float = 1f
    @Volatile override var presentationHold: Boolean = false
    @Volatile override var colorByLayer: Boolean = false
        set(value) {
            field = value
            version++
        }

    @Volatile var mode: Mode = Mode.ACCUMULATION
        set(value) {
            field = value
            version++
        }

    /** Time-surface decay constant in ms (the phone's default is 30 ms). */
    @Volatile var tauMs: Float = 30f
        set(value) {
            field = value.coerceAtLeast(1f)
            expLut = buildLut(field)
            version++
        }

    private val pixelCount = width * height
    private val lastTs = IntArray(pixelCount) { NO_EVENT }
    private val lastPol = ByteArray(pixelCount)
    private val lastSlot = ByteArray(pixelCount)
    @Volatile private var expLut = buildLut(tauMs)

    /** Newest event time presented (decoder µs), or [NO_EVENT] before the first event. */
    @Volatile var nowUs: Int = NO_EVENT
        private set

    /** True between [start] and [stop]: the engine is presenting a segment. */
    @Volatile var started: Boolean = false
        private set

    /** Events pushed since the last [start]. */
    @Volatile var pushedEvents: Long = 0L
        private set

    /** Changes with every push, clock advance, reset or setting: the UI redraws a still frame only when it moved. */
    @Volatile var version: Long = 0L
        private set

    @Volatile private var palette: LayerPalette = LayerPalette.EMPTY
    @Volatile private var offColors: IntArray = IntArray(1)

    /** Layer id to colour slot for the ids [pushEventsBatch] receives; replaced with every layer set. */
    fun setLayerPalette(next: LayerPalette) {
        offColors = IntArray(next.slotCount) { if (it == 0) 0 else next.offColor(it, ACCUM_BG) }
        palette = next
        version++
    }

    val background: Int get() = if (mode == Mode.ACCUMULATION) ACCUM_BG else WHITE

    override fun start() {
        lastTs.fill(NO_EVENT)
        lastPol.fill(0)
        lastSlot.fill(0)
        nowUs = NO_EVENT
        pushedEvents = 0L
        presentationHold = false
        started = true
        version++
    }

    override fun stop() {
        started = false
        version++
    }

    override fun pushEventsBatch(
        xypBuf: IntArray,
        tsBuf: IntArray,
        count: Int,
        offset: Int,
        publishClock: Boolean,
        layerIds: IntArray?
    ) {
        val start = offset.coerceAtLeast(0)
        val end = minOf(start + count.coerceAtLeast(0), xypBuf.size, tsBuf.size)
        if (end <= start) return
        val pal = palette
        val w = width
        val h = height
        for (i in start until end) {
            val packed = xypBuf[i]
            val x = LayerPalette.xOf(packed)
            val y = LayerPalette.yOf(packed)
            if (x >= w || y >= h) continue
            val idx = y * w + x
            lastTs[idx] = tsBuf[i]
            lastPol[idx] = (packed and 1).toByte()
            lastSlot[idx] = if (layerIds != null) pal.slotOf(layerIds[i]).toByte() else 0
        }
        pushedEvents += end - start
        if (publishClock) {
            val t = tsBuf[end - 1]
            if (nowUs == NO_EVENT || t > nowUs) nowUs = t
        }
        version++
    }

    override fun advanceEventClock(timestampUs: Int) {
        if (nowUs == NO_EVENT || timestampUs > nowUs) {
            nowUs = timestampUs
            version++
        }
    }

    /**
     * Draws the frame at the newest event time into [out] (row-major ARGB, [width] × [height]). In the accumulation
     * mode a pixel whose last event is at most [windowUs] old has its event colour, one older than
     * `windowUs + fadeUs` the background, and in between it fades (the phone's soft tail of one display period).
     * Returns false when there is nothing to draw yet (the array is then the background).
     */
    fun render(out: IntArray, windowUs: Long, fadeUs: Long = 0L): Boolean {
        require(out.size >= pixelCount) { "frame buffer too small" }
        val bg = background
        val now = nowUs
        if (now == NO_EVENT) {
            out.fill(bg, 0, pixelCount)
            return false
        }
        val byLayer = colorByLayer
        val pal = palette
        val offs = offColors
        val slotLimit = minOf(pal.slotCount, offs.size)
        val colors = pal.colors
        if (mode == Mode.ACCUMULATION) {
            val win = windowUs.coerceAtLeast(0L)
            val fade = fadeUs.coerceAtLeast(0L)
            for (idx in 0 until pixelCount) {
                val t = lastTs[idx]
                if (t == NO_EVENT) {
                    out[idx] = bg
                    continue
                }
                val age = (now.toLong() - t).coerceAtLeast(0L)
                if (age > win && age >= win + fade) {
                    out[idx] = bg
                    continue
                }
                val on = lastPol[idx].toInt() == 1
                val slot = if (byLayer) lastSlot[idx].toInt() else 0
                val color = when {
                    slot in 1 until slotLimit -> if (on) colors[slot] else offs[slot]
                    on -> ACCUM_ON
                    else -> ACCUM_OFF
                }
                out[idx] = if (age <= win) {
                    color
                } else {
                    LayerPalette.blend(bg, color, (((win + fade - age) * 255L) / fade).toInt().coerceIn(0, 255))
                }
            }
        } else {
            val lut = expLut
            for (idx in 0 until pixelCount) {
                val t = lastTs[idx]
                if (t == NO_EVENT) {
                    out[idx] = WHITE
                    continue
                }
                val ageMs = ((now.toLong() - t) / 1000L).coerceIn(0L, MAX_AGE_MS.toLong()).toInt()
                val intensity = lut[ageMs]
                val slot = if (byLayer) lastSlot[idx].toInt() else 0
                out[idx] = when {
                    intensity == 0 -> WHITE
                    slot in 1 until slotLimit -> LayerPalette.towardsWhite(colors[slot], intensity)
                    else -> {
                        val fadeShade = 255 - intensity
                        if (lastPol[idx].toInt() == 1) {
                            0xFF000000.toInt() or (255 shl 16) or (fadeShade shl 8) or fadeShade
                        } else {
                            0xFF000000.toInt() or (fadeShade shl 16) or (fadeShade shl 8) or 255
                        }
                    }
                }
            }
        }
        return true
    }

    private fun buildLut(tau: Float): IntArray =
        IntArray(MAX_AGE_MS + 1) { (exp(-it / tau) * 255).toInt().coerceIn(0, 255) }
}
