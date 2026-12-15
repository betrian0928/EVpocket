package com.example.handyevent

/**
 * What playback needs from a renderer: [EventRenderer] implements it on the device, and a JVM
 * test can stand a fake in for it, so [PlaybackEngine]'s slice pipeline (assignment, the
 * window-delayed path of a motion-field set, compaction, flushes) is testable without a screen.
 */
interface EventPresenter {
    /** Sensor-time advance per wall-clock period; playback changes this for 0.5–8×. */
    var timelineRate: Float

    /** Playback sets this while paused so the presented frame stops ageing at the newest event. */
    var presentationHold: Boolean

    /** When true, events whose layer has a colour slot are drawn in that colour instead of by polarity. */
    val colorByLayer: Boolean

    fun start()
    fun stop()

    /** Presents `[offset, offset + count)` of the packed arrays; [layerIds] line up with them when given. */
    fun pushEventsBatch(
        xypBuf: IntArray,
        tsBuf: IntArray,
        count: Int,
        offset: Int = 0,
        publishClock: Boolean = true,
        layerIds: IntArray? = null
    )

    /** Moves the presentation clock forward to [timestampUs] when that is later than the newest event. */
    fun advanceEventClock(timestampUs: Int)
}
