package com.example.handyevent

import java.io.File

/**
 * Headless playback benchmark (`evlayers play`, 2026-12-11): the [PlaybackEngine] presents a stretch of a recording as
 * fast as it can (a still-frame job whose pre-roll is the whole stretch, so nothing is paced) into a presenter that
 * does per event what the PC window's does (last time, polarity and layer slot per pixel) and behind a tap that counts
 * events per layer like the PC app's. What it measures is the engine's own speed: seconds of recording presented per
 * wall second (real-time playback needs at least 1) and events per second. With [check] the tap also hashes every
 * event with its layer id, in stream order, so two runs (computed, cached or live MLPF verdicts) can be compared event
 * for event.
 */
object PlaybackBench {
    class Result(
        val wallS: Double,
        /** Recording time presented (µs): the stretch, without the warm-up before it. */
        val spanUs: Long,
        /** Events the tap saw (the presented stretch, before the visibility compaction). */
        val events: Long,
        /** Events per layer id (index = id; 0 is the base). */
        val perLayer: LongArray,
        /** Order-dependent hash of (event, layer id) over every event the tap saw; 0 without [check]. */
        val hash: Long,
        /** Wall time the playback thread waited for decoded spans ([PlaybackEngine.spanWaitNs]), and how many it took. */
        val spanWaitS: Double,
        val spans: Long,
        /** Events presented with ids judged ahead ([PlaybackEngine.judgedAheadEvents]). */
        val judgedAhead: Long
    ) {
        val realTimeFactor: Double get() = spanUs / 1e6 / wallS
    }

    /** What the PC window does with each presented event (DesktopPresenter.pushEventsBatch), without drawing. */
    private class PixelPresenter(private val width: Int, private val height: Int) : EventPresenter {
        override var timelineRate: Float = 1f
        override var presentationHold: Boolean = false
        override val colorByLayer: Boolean = false
        private val lastTs = IntArray(width * height)
        private val lastPol = ByteArray(width * height)
        private val lastSlot = ByteArray(width * height)
        var pushed = 0L

        override fun start() {}
        override fun stop() {}

        override fun pushEventsBatch(xypBuf: IntArray, tsBuf: IntArray, count: Int, offset: Int, publishClock: Boolean, layerIds: IntArray?) {
            val end = offset + count
            for (i in offset until end) {
                val packed = xypBuf[i]
                val x = packed ushr 11
                val y = (packed ushr 1) and 0x3FF
                if (x >= width || y >= height) continue
                val idx = y * width + x
                lastTs[idx] = tsBuf[i]
                lastPol[idx] = (packed and 1).toByte()
                lastSlot[idx] = if (layerIds != null) (layerIds[i] and 0x3F).toByte() else 0
            }
            pushed += count
        }

        override fun advanceEventClock(timestampUs: Int) {}
    }

    private class CountingTap(private val check: Boolean) : PlaybackEngine.SliceTap {
        var counts = LongArray(64)
        var total = 0L
        var hash = 0L

        override fun onSegmentStart(anchorUs: Long) {
            counts.fill(0L)
            total = 0L
            hash = 0L
        }

        override fun onSlice(xyp: IntArray, ts: IntArray, layerIds: IntArray, offset: Int, count: Int, layers: LayerSet) {
            var h = hash
            for (i in offset until offset + count) {
                val id = layerIds[i]
                if (id >= 0) {
                    if (id >= counts.size) counts = counts.copyOf(maxOf(id + 1, counts.size * 2))
                    counts[id]++
                }
                if (check) {
                    h = (h xor ((xyp[i].toLong() shl 32) or (ts[i].toLong() and 0xFFFF_FFFFL))) * HASH_PRIME
                    h = (h xor id.toLong()) * HASH_PRIME
                }
            }
            hash = h
            total += count
        }

        override fun onSegmentEnd(flush: Boolean, complete: Boolean) {}
    }

    private const val HASH_PRIME = 0x100000001B3L

    /**
     * Presents `[fromRelUs, fromRelUs + spanUs)` of [raw] (relative to its first event) with [layers] and returns the
     * timing. [cache]: the recording's MLPF logits, or null to compute the verdicts. [configure] may set engine
     * switches before the job starts.
     */
    fun run(
        raw: File,
        index: Evt3TimeIndex,
        geometry: SensorGeometry,
        layers: LayerSet,
        cache: MlpfLogitCache?,
        fromRelUs: Long,
        spanUs: Long,
        check: Boolean,
        configure: (PlaybackEngine) -> Unit = {}
    ): Result {
        require(spanUs > 0) { "the stretch must be longer than 0 us" }
        val presenter = PixelPresenter(geometry.width, geometry.height)
        val tap = CountingTap(check)
        val listener = object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) {}
            override fun onFinished() {}
        }
        val engine = PlaybackEngine(raw, presenter, listener, mlpfDenoiser = null, geometry = geometry)
        engine.index = index
        engine.layers = layers
        engine.mlpfCache = cache
        engine.sliceTap = tap
        engine.framePrerollUs = spanUs
        configure(engine)
        val target = (index.firstEventUs + fromRelUs + spanUs).coerceIn(index.firstEventUs, index.lastEventUs)
        val presented = minOf(spanUs, target - index.firstEventUs)
        val t0 = System.nanoTime()
        engine.seekTo(target)
        while (!engine.frameReady) Thread.sleep(1)
        val wallS = (System.nanoTime() - t0) / 1e9
        val waitS = engine.spanWaitNs / 1e9
        val spans = engine.spanWaitCount
        val judgedAhead = engine.judgedAheadEvents
        engine.stop()
        return Result(wallS, presented, tap.total, tap.counts.copyOf(), tap.hash, waitS, spans, judgedAhead)
    }
}
