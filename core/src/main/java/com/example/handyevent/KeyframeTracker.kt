package com.example.handyevent

import java.io.File

/**
 * Follows a tapped object through the recording and returns keyframes for its track (2026-11-28): one tap, a window,
 * and the cut follows the object instead of holding one shape.
 *
 * It sweeps the stream once with the engine's own [ActivityMap], keeping the events a [View] shows: every event, or,
 * from the editor, the view the object was tapped in, its layers computed event by event by playback's own
 * [LayerAssigner] (so hidden noise, hidden objects and a hidden background stay out exactly as on screen). Every
 * [stepUs] it selects again where the object should be ([ClusterSelector.selectNear]): the last shape moved on at the
 * last velocity (constant in time) and grown by the prediction's error; the clusters there that lie mostly inside it
 * are the object. A window without any event is a hole in the recording, not a lost object: it is skipped.
 *
 * When the selection percolates (it is the frame's connected background) or is too big for the object (it merged with
 * something), the step selects again over the pixels with two events in the window (isolated noise fires once), then
 * over half the window and a quarter (fewer noise events, the moving edges remain). Sizes are compared like with like:
 * a one-event selection with the last one-event size, a two-event one with the last two-event size, both scaled by the
 * window's length (a moving object's band of events is about as wide as the window). A step that fails — nothing
 * recent where the object should be ([Stop.LOST]), every rung percolates ([Stop.PERCOLATED]), or the object shrinks or
 * grows by more than `maxGrowth` in one step ([Stop.SIZE_JUMP]) — does not stop the follow at once: up to `maxMisses`
 * steps in a row are skipped (the object may be behind something, merged with it for a moment, or in a flash), the
 * prediction carries on, and a later step that finds the object within bounds picks it up again; the skipped windows
 * get no keyframe, so the track interpolates across them. One more failure stops it, at the last good step.
 *
 * Each keyframe sits in the middle of its window, the time a shape measured over that window belongs to
 * ([LayerRule.Track]). [follow] also walks back from the first keyframe to the track's start ([trackBack]: the same
 * steps, the windows decoded a few at a time and stepped through latest first, the velocity extrapolated back in
 * time), so a tap in the middle of the window it was committed over gets the whole window. Pure JVM: the phone and the desktop run the same code and get the same
 * keyframes.
 */
object KeyframeTracker {

    /**
     * One followed step: the keyframe time (µs after the first event), the selection, its size and centre, the window
     * it was selected over (shorter than asked when the full one percolated), and whether it took pixels with two
     * events in that window (the noise-dropping rung).
     */
    data class Step(
        val tUs: Long,
        val selection: LayerEdits.Selection,
        val pixels: Int,
        val centreX: Int,
        val centreY: Int,
        val windowUs: Int,
        val twoEvents: Boolean = false
    )

    enum class Stop(val label: String) {
        END("到了终点"),
        LOST("附近没有事件了"),
        PERCOLATED("选区连成了背景"),
        SIZE_JUMP("集团大小突变（并进了别的东西或散开了）"),
        CANCELLED("已取消")
    }

    /**
     * The steps found (the walk back's first, in the order found), why the follow ended after the last keyframe, how
     * many failed steps it skipped and then picked the object up after, and the walk back's share and end.
     */
    class Result(
        val steps: List<Step>,
        val stop: Stop,
        val coasted: Int = 0,
        /** Of [steps], those before the first keyframe (a follow that also went back to the track's start). */
        val backSteps: Int = 0,
        /** Why the walk back ended, when there was one. */
        val backStop: Stop? = null
    )

    /**
     * The events a follow looks at: those whose layer under [set] is visible in it, assigned event by event as
     * playback assigns them (MLPF verdicts from [cache] when there is one, a motion-field rule a window late); every
     * event when [set] is null. [label] says which view it is, for the editor's notice. Made by [shown], [raw] and
     * [forFollow].
     */
    class View private constructor(val set: LayerSet?, val cache: MlpfLogitCache?, val label: String) {
        companion object {
            /** Every event, as recorded. */
            val ALL = View(null, null, "全部事件")

            /** The B view of [set]: the events of its visible layers. */
            fun shown(set: LayerSet, cache: MlpfLogitCache? = null, label: String = "B 视图"): View = reduced(set, cache, label)

            /**
             * The A view without what never belongs to an object: every event except those [set] puts in a hidden
             * noise, hot-pixel or flicker layer.
             */
            fun raw(set: LayerSet, cache: MlpfLogitCache? = null, label: String = "A 视图（去掉隐藏的噪声类层）"): View {
                val layers = set.layers.map { if (!it.visible && it.kind in JUNK) it else it.copy(visible = true) }
                return reduced(LayerSet(set.baseEventTsUs, layers, set.rules, baseVisible = true), cache, label)
            }

            /**
             * The view the editor follows [track] in. When [tap] is the track's own record, the view it was tapped in:
             * the B view of the set as it was before the commit, or that set's A view without junk. Otherwise the view
             * on screen ([viewB]): the B view of [current] without the track itself (a cut hides what it follows),
             * unless that shows nothing but the track's own layer (an isolated cut); the A view without junk else.
             */
            fun forFollow(current: LayerSet, track: LayerRule.Track, viewB: Boolean, tap: TapView?, cache: MlpfLogitCache?): View {
                if (tap != null && tap.matches(track)) {
                    return if (tap.viewB) shown(tap.set, cache, "点选时的 B 视图") else raw(tap.set, cache, "点选时的 A 视图（去掉隐藏的噪声类层）")
                }
                if (!viewB) return raw(current, cache)
                val without = current.withoutRule(track.id)
                val shows = without.baseVisible || without.layers.any { it.visible && it.id != track.layerId }
                return if (shows) shown(without, cache, "当前 B 视图（不含这条轨迹）") else raw(current, cache)
            }

            private val JUNK = setOf(LayerKind.NOISE, LayerKind.HOT_PIXEL, LayerKind.FLICKER)

            /**
             * [set] without the rules that cannot change what is visible: with the base shown, every enabled rule
             * before the first one on a hidden layer (an event whose last match is such a rule is visible, and so it is
             * with no rule matching). Nothing hidden at all: [ALL], no assigner needed.
             */
            private fun reduced(set: LayerSet, cache: MlpfLogitCache?, label: String): View {
                val rules = set.rules.filter { it.enabled }
                val from = if (set.baseVisible) rules.indexOfFirst { !set.isLayerVisible(it.layerId) } else 0
                if (from < 0) return View(null, null, label)
                val kept = rules.subList(from, rules.size).toList()
                val needsCache = kept.any { it is LayerRule.Noise && !it.isBaf }
                return View(LayerSet(set.baseEventTsUs, set.layers, kept, set.baseVisible), if (needsCache) cache else null, label)
            }
        }
    }

    /**
     * Where a committed tap was made: the layer set just before the commit, whether the B view was on, the window the
     * tap's shape was measured over, and the keyframe the commit made. The editor keeps one per committed track, so
     * [View.forFollow] follows the object in the view it was tapped in.
     */
    class TapView(
        val ruleId: Int,
        val layerId: Int,
        val set: LayerSet,
        val viewB: Boolean,
        val windowUs: Int,
        val key: LayerRule.Key,
        /** Keyframes of the track that also identify it: those the record moved to when [key] was removed ("－关键帧"). */
        val also: List<LayerRule.Key> = emptyList()
    ) {
        /**
         * True when [track] is the track this tap was committed as: the same id and layer, and the commit's keyframe (or
         * one it moved to) still in it. An id alone is not enough: ids are reused (max + 1) after an undo, by the
         * automatic layering, a supplier merge or a sidecar load. [windowUs] belongs to [key] alone.
         */
        fun matches(track: LayerRule.Track): Boolean =
            ruleId == track.id && layerId == track.layerId && track.keys.any { it == key || it in also }

        /** The same record, also matching through [survivor] (the commit's keyframe was removed; an undo may bring it back). */
        fun alsoMatching(survivor: LayerRule.Key): TapView = TapView(ruleId, layerId, set, viewB, windowUs, key, also + survivor)
    }

    /** A step's rungs per window: one event a pixel, then two. */
    private val TWICE = booleanArrayOf(false, true)

    // A step's window: whole, with a gap over a quarter of it, or without any event.
    private const val WHOLE = 0
    private const val GAPPED = 1
    private const val EMPTY = 2

    /** The selection's centre: the centroid of its shape, or of its box when it has none. */
    fun centreOf(sel: ClusterSelector.Selection): Pair<Int, Int> {
        val mask = sel.mask ?: return Pair((sel.x0 + sel.x1) / 2, (sel.y0 + sel.y1) / 2)
        var sx = 0L
        var sy = 0L
        var n = 0L
        mask.forEachPixel { mx, my ->
            sx += mx
            sy += my
            n++
        }
        if (n == 0L) return Pair((sel.x0 + sel.x1) / 2, (sel.y0 + sel.y1) / 2)
        return Pair(sel.x0 + (sx / n).toInt(), sel.y0 + (sy / n).toInt())
    }

    /** A keyframe's centre: the centroid of its shape, or of its box when it has none. */
    fun centreOf(key: LayerRule.Key): Pair<Int, Int> {
        val mask = key.mask ?: return Pair((key.x0 + key.x1) / 2, (key.y0 + key.y1) / 2)
        var sx = 0L
        var sy = 0L
        var n = 0L
        mask.forEachPixel { mx, my ->
            sx += mx
            sy += my
            n++
        }
        if (n == 0L) return Pair((key.x0 + key.x1) / 2, (key.y0 + key.y1) / 2)
        return Pair(key.x0 + (sx / n).toInt(), key.y0 + (sy / n).toInt())
    }

    /**
     * Fills [rule]'s keyframes over its whole span, one step every [stepUs]: what the editor's "follow" button runs on
     * the selected track (add the steps with [LayerEdits.addKeys]). It follows the object on from the last keyframe to
     * the track's end ([track]) and, when the track starts at least a step before its first keyframe (a tap in the
     * middle of the window it was committed over), back from the first keyframe to the start ([trackBack]). Each
     * direction first finds its keyframe's object in [view] on that keyframe's own window and measures it (its sizes,
     * its motion inside the window); that step is not returned, the steps after it are. [keyWindowUs] is the window the
     * keyframes' shapes were measured over (a desktop tap may use 10 ms), which bounds what that first step may take.
     */
    fun follow(
        raw: File,
        index: Evt3TimeIndex,
        geometry: SensorGeometry,
        rule: LayerRule.Track,
        windowUs: Int = 40_000,
        stepUs: Long = 40_000L,
        view: View = View.ALL,
        keyWindowUs: Int = windowUs,
        firstKeyWindowUs: Int = keyWindowUs,
        onStep: ((tRelUs: Long, keyframes: Int, back: Boolean) -> Unit)? = null,
        isCancelled: () -> Boolean = { false }
    ): Result {
        val last = rule.keys.last()
        val (cx, cy) = centreOf(last)
        val ahead = track(
            raw, index, geometry, last.tUs + windowUs / 2, cx, cy, rule.t1Us, windowUs, stepUs,
            view = view, startKey = last, startKeyWindowUs = keyWindowUs, calibrate = true, onStep = onStep,
            isCancelled = isCancelled
        )
        val first = rule.keys.first()
        if (ahead.stop == Stop.CANCELLED || first.tUs - rule.t0Us < stepUs) return ahead
        // The walk back's progress counts on from the steps already found.
        val found = ahead.steps.size
        val back = trackBack(
            raw, index, geometry, first, rule.t0Us, windowUs, stepUs, view = view, keyWindowUs = firstKeyWindowUs,
            onStep = onStep?.let { report -> { t: Long, n: Int, back: Boolean -> report(t, found + n, back) } }, isCancelled = isCancelled
        )
        return Result(back.steps + ahead.steps, ahead.stop, ahead.coasted + back.coasted, back.steps.size, back.stop)
    }

    /**
     * Follows the object near ([startX], [startY]) — or, with [startKey], the shape of that keyframe where it is — from
     * [startRelUs] (the first step's window ends there) to [endRelUs], one step every [stepUs], in one sweep of the
     * stream. With [calibrate] the first step only measures the object and is not returned. [startPixels] (the tapped
     * cluster's size, 0 when unknown) lets a first step that is returned have a size check too. [onStep] hears of every
     * step time passed (µs after the first event), the keyframes so far and whether it walks back, on the calling thread. Times are µs after
     * the recording's first event.
     */
    fun track(
        raw: File,
        index: Evt3TimeIndex,
        geometry: SensorGeometry,
        startRelUs: Long,
        startX: Int,
        startY: Int,
        endRelUs: Long,
        windowUs: Int = 40_000,
        stepUs: Long = 40_000L,
        startPixels: Int = 0,
        maxGrowth: Double = 3.0,
        seedRadius: Int = 24,
        maxPixels: Int = 250_000,
        view: View = View.ALL,
        startKey: LayerRule.Key? = null,
        startKeyWindowUs: Int = windowUs,
        calibrate: Boolean = false,
        maxMisses: Int = 2,
        parallelism: Int = LayerAssigner.DEFAULT_PARALLELISM,
        onStep: ((tRelUs: Long, keyframes: Int, back: Boolean) -> Unit)? = null,
        isCancelled: () -> Boolean = { false }
    ): Result {
        require(stepUs > 0 && windowUs > 0) { "step and window must be positive" }
        val base = index.firstEventUs
        val end = minOf(base + endRelUs, index.lastEventUs)
        val first = base + startRelUs
        if (first > end) return Result(emptyList(), Stop.END)
        val w = geometry.width
        val h = geometry.height
        val f = Follower(
            geometry, windowUs, stepUs, base, maxGrowth, seedRadius, maxPixels, maxMisses,
            startKey, startKeyWindowUs, startX, startY, startPixels, calibrate
        )

        // The events that count, in stream order, waiting for their step: pixel index and timestamp.
        var qPix = IntArray(1 shl 16)
        var qTs = IntArray(1 shl 16)
        var qHead = 0
        var qTail = 0
        fun enqueue(p: Int, t: Int) {
            if (qTail == qPix.size) {
                val live = qTail - qHead
                if (qHead >= qPix.size / 2) {
                    System.arraycopy(qPix, qHead, qPix, 0, live)
                    System.arraycopy(qTs, qHead, qTs, 0, live)
                } else {
                    val pix = IntArray(qPix.size * 2)
                    val ts = IntArray(qTs.size * 2)
                    System.arraycopy(qPix, qHead, pix, 0, live)
                    System.arraycopy(qTs, qHead, ts, 0, live)
                    qPix = pix
                    qTs = ts
                }
                qHead = 0
                qTail = live
            }
            qPix[qTail] = p
            qTs[qTail] = t
            qTail++
        }
        // Marks every queued event up to [t] (inclusive, as the engine's map holds the frame's own events).
        fun drainUpTo(t: Long) {
            while (qHead < qTail && qTs[qHead] <= t) {
                f.mark(qPix[qHead], qTs[qHead])
                qHead++
            }
        }

        // The view: which layer each event lands in, and which layers count.
        val viewSet = view.set
        val useCache = view.cache != null
        // Its threads judge a window band by band with the ids one thread would give: the phone (fewer cores) and the
        // desktop follow the same events.
        val assigner = viewSet?.let { LayerAssigner(it, w, h, parallelism = parallelism, mlpfFromCache = useCache) }
        val visible: BooleanArray? = viewSet?.let { visibilityOf(it) }
        // The last delivered event's time: delivery is in stream order, so every event up to it is in the queue. Events
        // after the last step time are never marked: they only tell that everything before them has arrived.
        var delivered = Long.MIN_VALUE
        val sink = LayerAssigner.Sink { xyp, ts, ids, offset, count ->
            val vis = visible!!
            for (i in offset until offset + count) {
                val packed = xyp[i]
                val x = packed ushr 11
                val y = (packed ushr 1) and 0x3FF
                if (x >= w || y >= h || ts[i] > end) continue
                val id = ids[i]
                if (if (id in vis.indices) vis[id] else viewSet!!.isLayerVisible(id)) enqueue(y * w + x, ts[i])
            }
            if (count > 0) delivered = ts[offset + count - 1].toLong()
        }

        // Step times the decoder has passed, oldest first, each with whether its window is a hole in the recording (the
        // phone's capture drops whole blocks at high rates, about 84 ms on s4, rarely on the step grid): EMPTY, no
        // event at all in it, or GAPPED, a gap between two events covering more than a quarter of it. Any event counts,
        // kept, hidden or off the sensor, so the phone and the desktop agree. A step skips both; the calibration only
        // an empty window (it measures the keyframe on the window the user tapped, gapped or not).
        val holes = java.util.ArrayDeque<Int>()
        val gapLimit = windowUs / 4
        val gaps = java.util.ArrayDeque<LongArray>()            // (from, to) of recent gaps longer than gapLimit
        fun isHole(t: Long): Boolean {
            val a = t - windowUs
            // A gap that ended before this window cannot matter to a later one either: step times only grow.
            while (gaps.isNotEmpty() && gaps.peekFirst()[1] <= a) gaps.removeFirst()
            for (g in gaps) if (minOf(g[1], t) - maxOf(g[0], a) > gapLimit) return true
            return false
        }
        // The window ending at [t], the last event before it at [lastBefore]: whole, gapped or empty.
        fun holeAt(t: Long, lastBefore: Long): Int = when {
            lastBefore < t - windowUs -> EMPTY
            isHole(t) -> GAPPED
            else -> WHOLE
        }
        var nextTarget = first
        var nextStep = first
        var lastRaw = Long.MIN_VALUE
        var stop: Stop? = null

        fun runSteps(all: Boolean): Stop? {
            while (holes.isNotEmpty() && (all || delivered > nextStep)) {
                val hole = holes.removeFirst()
                drainUpTo(nextStep)
                f.advance(nextStep, hole)?.let { return it }
                onStep?.invoke(nextStep - base, f.steps.size, false)
                nextStep += stepUs
            }
            return null
        }

        // Events before the first step's window never count; the assigner still needs its warm-up before that.
        val countFrom = first - windowUs
        val decodeFrom = countFrom - (assigner?.warmUpUs ?: 0L)
        var logitBuf = ShortArray(0)
        // Once an event at or after countFrom was seen, every later event is offered, whatever its timestamp: a stray
        // earlier one (a timestamp glitch) must not be warmed up after the assigner has pending events.
        var counting = false
        Evt3ParallelDecoder(raw, index).open(decodeFrom).use { spans ->
            while (stop == null && spans.next()) {
                if (isCancelled()) {
                    stop = Stop.CANCELLED
                    break
                }
                val xyp = spans.xyp
                val ts = spans.ts
                val n = spans.count
                // Step times passed, and holes; where the span's counted events begin.
                var from = if (counting) 0 else n
                for (i in 0 until n) {
                    val t = ts[i].toLong()
                    if (lastRaw != Long.MIN_VALUE && t - lastRaw > gapLimit) gaps.addLast(longArrayOf(lastRaw, t))
                    while (nextTarget < t && nextTarget <= end) {
                        holes.addLast(holeAt(nextTarget, lastRaw))
                        nextTarget += stepUs
                    }
                    lastRaw = t
                    if (from == n && t >= countFrom) {
                        from = i
                        counting = true
                    }
                }
                if (assigner == null) {
                    for (i in from until n) {
                        val packed = xyp[i]
                        val x = packed ushr 11
                        val y = (packed ushr 1) and 0x3FF
                        if (x < w && y < h && ts[i] <= end) enqueue(y * w + x, ts[i])
                    }
                    if (n > 0) delivered = ts[n - 1].toLong()
                } else {
                    // The span's verdicts, at the indices of its events (a span starts at its entry's first event).
                    val logits: ShortArray? = view.cache?.let { cache ->
                        if (logitBuf.size < n) logitBuf = ShortArray(maxOf(n, logitBuf.size * 2))
                        cache.read(cache.ordinalOf(spans.entry), n, logitBuf, 0)
                        logitBuf
                    }
                    if (from > 0) assigner.warmUp(xyp, ts, 0, from, logits)
                    if (from < n) assigner.offer(xyp, ts, from, n - from, sink, logits)
                }
                stop = runSteps(all = false)
                // Every step time is behind us: the rest of the file is not needed (decoding it would only fill the
                // queue: on s4 about 230 MB a second of recording).
                if (stop == null && nextTarget > end && holes.isEmpty()) break
            }
        }
        if (stop == null && (nextTarget <= end || holes.isNotEmpty())) {
            // The file ended: everything still buffered is judged, and the steps left still see the stream's tail
            // (whose windows end past the last event: as much of them as is empty counts as a gap).
            assigner?.flush(sink)
            if (lastRaw != Long.MIN_VALUE) gaps.addLast(longArrayOf(lastRaw, Long.MAX_VALUE))
            while (nextTarget <= end) {
                holes.addLast(holeAt(nextTarget, lastRaw))
                nextTarget += stepUs
            }
            stop = runSteps(all = true)
        }
        // The end reached while skipping: the failure is the honest reason, not "the end".
        return Result(f.steps, stop ?: f.lastMiss ?: Stop.END, f.coasted)
    }

    /**
     * Follows [key]'s object back in time, from the key's own window to the first window whose keyframe (its middle)
     * is still at or after [startRelUs] (the track's start), one step every [stepUs]: the same steps as [track], walked
     * backwards, the prediction extrapolating the velocity back in time. A sweep only runs forwards, so the windows are
     * decoded [BACK_CHUNK] at a time, latest first ([decodeBack]: one bounded forward pass and one warm-up per chunk,
     * marking each window's own maps), then stepped through from the latest to the earliest. The first step measures the key's object and is not returned.
     */
    fun trackBack(
        raw: File,
        index: Evt3TimeIndex,
        geometry: SensorGeometry,
        key: LayerRule.Key,
        startRelUs: Long,
        windowUs: Int = 40_000,
        stepUs: Long = 40_000L,
        view: View = View.ALL,
        keyWindowUs: Int = windowUs,
        maxGrowth: Double = 3.0,
        seedRadius: Int = 24,
        maxPixels: Int = 250_000,
        maxMisses: Int = 2,
        parallelism: Int = LayerAssigner.DEFAULT_PARALLELISM,
        onStep: ((tRelUs: Long, keyframes: Int, back: Boolean) -> Unit)? = null,
        isCancelled: () -> Boolean = { false }
    ): Result {
        require(stepUs > 0 && windowUs > 0) { "step and window must be positive" }
        val base = index.firstEventUs
        val (cx, cy) = centreOf(key)
        val f = Follower(
            geometry, windowUs, stepUs, base, maxGrowth, seedRadius, maxPixels, maxMisses,
            key, keyWindowUs, cx, cy, 0, calibrate = true
        )
        // The last window: its keyframe, half a window before its end, is still inside the track.
        val lastEnd = base + maxOf(startRelUs, 0L) + windowUs / 2
        var t = base + key.tUs + windowUs / 2
        var stop: Stop? = null
        // The chunks' maps, made once for the whole walk.
        val maps = Array(BACK_CHUNK) { ActivityMap(geometry.width, geometry.height) }
        val supports = Array(BACK_CHUNK) { ActivityMap(geometry.width, geometry.height) }
        walk@ while (t >= lastEnd) {
            val count = minOf(BACK_CHUNK.toLong(), (t - lastEnd) / stepUs + 1).toInt()
            val targets = LongArray(count) { t - it * stepUs }
            val chunk = if (isCancelled()) null else decodeBack(raw, index, geometry, view, parallelism, targets, windowUs, maps, supports, isCancelled)
            if (chunk == null) {
                stop = Stop.CANCELLED
                break
            }
            for (j in 0 until count) {
                if (isCancelled()) {
                    stop = Stop.CANCELLED
                    break@walk
                }
                val hole = chunk.fill(f, j)
                f.advance(targets[j], hole)?.let { stop = it }
                if (stop != null) break@walk
                onStep?.invoke(targets[j] - base, f.steps.size, true)
            }
            t -= count * stepUs
        }
        // A step shorter than about 3/8 of a window could put a keyframe at or after the key (the window ends half a
        // window after its keyframe, a shorter rung less); those belong to the forward direction, not to this one.
        return Result(f.steps.filter { it.tUs < key.tUs }, stop ?: f.lastMiss ?: Stop.END, f.coasted)
    }

    /** Windows of a walk back decoded together: one forward pass and one warm-up for this many steps. */
    private const val BACK_CHUNK = 4

    /**
     * A walk back's chunk once decoded: per window ([targets], latest first) the activity map and support map the sweep
     * would have at that step, and the window's hole code (WHOLE, GAPPED or EMPTY). The maps are the walk's own, reused
     * chunk after chunk, so memory stays at [BACK_CHUNK] pairs of sensor-sized maps however dense the stream is.
     */
    private class BackChunk(
        private val maps: Array<ActivityMap>,
        private val supports: Array<ActivityMap>,
        private val holes: IntArray
    ) {
        /** [f]'s maps set to window [k]'s; its hole code. */
        fun fill(f: Follower, k: Int): Int {
            f.load(maps[k], supports[k])
            return holes[k]
        }
    }

    /**
     * Decodes the windows ending at [targets] (absolute µs, latest first, [windowUs] each) in one forward pass: from early
     * enough for the assigner's warm-up before the earliest one, on until every verdict of the latest one's events is in
     * (a motion field judges whole windows), marking each event [view] shows into the [maps] and [supports] of every
     * window it falls in, in stream order: so each window's pair is what the sweep would have at its step. The decode is
     * bounded a motion window and a few spans past the latest window (nothing later is read). Null when cancelled.
     */
    private fun decodeBack(
        raw: File,
        index: Evt3TimeIndex,
        geometry: SensorGeometry,
        view: View,
        parallelism: Int,
        targets: LongArray,
        windowUs: Int,
        maps: Array<ActivityMap>,
        supports: Array<ActivityMap>,
        isCancelled: () -> Boolean
    ): BackChunk? {
        val w = geometry.width
        val h = geometry.height
        val k = targets.size
        val latest = targets[0]
        val countFrom = targets[k - 1] - windowUs
        val gapLimit = windowUs / 4
        for (j in 0 until k) {
            maps[j].clear()
            supports[j].clear()
        }
        // Each event goes to every window it falls in (steps shorter than a window make them overlap).
        fun mark(p: Int, t: Int) {
            val e = t.toLong()
            for (j in 0 until k) {
                if (e < targets[j] - windowUs || e > targets[j]) continue
                supports[j].lastTs[p] = maps[j].lastTs[p]
                maps[j].lastTs[p] = t
            }
        }
        val viewSet = view.set
        val assigner = viewSet?.let { LayerAssigner(it, w, h, parallelism = parallelism, mlpfFromCache = view.cache != null) }
        val visible: BooleanArray? = viewSet?.let { visibilityOf(it) }
        var delivered = Long.MIN_VALUE
        val sink = LayerAssigner.Sink { xyp, ts, ids, offset, count ->
            val vis = visible!!
            for (i in offset until offset + count) {
                val packed = xyp[i]
                val x = packed ushr 11
                val y = (packed ushr 1) and 0x3FF
                if (x >= w || y >= h || ts[i] > latest || ts[i] < countFrom) continue
                val id = ids[i]
                if (if (id in vis.indices) vis[id] else viewSet!!.isLayerVisible(id)) mark(y * w + x, ts[i])
            }
            if (count > 0) delivered = ts[offset + count - 1].toLong()
        }
        // Per window: an event in it at all, and a stretch between two events (or before the first one decoded, or after
        // the file's last) covering more than a quarter of it. Nothing before the recording's first event is a gap.
        val any = BooleanArray(k)
        val gapped = BooleanArray(k)
        var lastRaw = maxOf(countFrom, index.firstEventUs)
        var counting = false
        var done = false
        var logitBuf = ShortArray(0)
        // The latest window's verdicts need its motion window complete and one event past it: a motion window and a few
        // spans past the latest window are enough, and nothing later is decoded (nor waited for when the read is closed).
        val untilUs = latest + (assigner?.windowUs ?: 0L) + 4L * maxOf(index.stepUs, 1L)
        val lookahead = ((untilUs - countFrom + (assigner?.warmUpUs ?: 0L)) / maxOf(index.stepUs, 1L) + 1L)
            .toInt().coerceIn(1, LayerAssigner.DEFAULT_PARALLELISM)
        Evt3ParallelDecoder(raw, index, lookahead).open(countFrom - (assigner?.warmUpUs ?: 0L), untilUs).use { spans ->
            while (!done && spans.next()) {
                if (isCancelled()) return null
                val xyp = spans.xyp
                val ts = spans.ts
                val cnt = spans.count
                var from = if (counting) 0 else cnt
                for (i in 0 until cnt) {
                    val e = ts[i].toLong()
                    for (j in 0 until k) {
                        val tj = targets[j]
                        val aj = tj - windowUs
                        if (minOf(e, tj) - maxOf(lastRaw, aj) > gapLimit) gapped[j] = true
                        if (e >= aj && e <= tj) any[j] = true
                    }
                    lastRaw = e
                    if (from == cnt && e >= countFrom) {
                        from = i
                        counting = true
                    }
                }
                if (assigner == null) {
                    for (i in from until cnt) {
                        val packed = xyp[i]
                        val x = packed ushr 11
                        val y = (packed ushr 1) and 0x3FF
                        if (x < w && y < h && ts[i] <= latest) mark(y * w + x, ts[i])
                    }
                    if (cnt > 0) delivered = ts[cnt - 1].toLong()
                } else {
                    val logits: ShortArray? = view.cache?.let { cache ->
                        if (logitBuf.size < cnt) logitBuf = ShortArray(maxOf(cnt, logitBuf.size * 2))
                        cache.read(cache.ordinalOf(spans.entry), cnt, logitBuf, 0)
                        logitBuf
                    }
                    if (from > 0) assigner.warmUp(xyp, ts, 0, from, logits)
                    if (from < cnt) assigner.offer(xyp, ts, from, cnt - from, sink, logits)
                }
                if (delivered > latest) done = true
            }
        }
        if (!done) {
            // The read ended before every verdict was handed over (the file's end, or the bound right after the latest
            // window's motion window completed): what is buffered is judged and handed over now; as much of a window as
            // is empty after the last event is a gap (only at the file's end can that be inside a window).
            assigner?.flush(sink)
            for (j in 0 until k) if (targets[j] - maxOf(lastRaw, targets[j] - windowUs) > gapLimit) gapped[j] = true
        }
        val holes = IntArray(k) { j ->
            when {
                !any[j] -> EMPTY
                gapped[j] -> GAPPED
                else -> WHOLE
            }
        }
        return BackChunk(maps, supports, holes)
    }

    /** Whether each layer id of [set] (up to the largest one its layers or rules name) is visible. */
    private fun visibilityOf(set: LayerSet): BooleanArray {
        val top = maxOf(set.layers.maxOfOrNull { it.id } ?: 0, set.rules.maxOfOrNull { it.layerId } ?: 0)
        return BooleanArray(top + 1) { set.isLayerVisible(it) }
    }

    /**
     * The follow's state from step to step, and the step itself, shared by the forward sweep ([track]) and the
     * backward walk ([trackBack]): the two activity maps its driver fills, the sizes of both kinds, the shape and where
     * it is, the last two centres, and the failed steps skipped so far.
     */
    private class Follower(
        geometry: SensorGeometry,
        private val windowUs: Int,
        private val stepUs: Long,
        private val base: Long,
        private val maxGrowth: Double,
        private val seedRadius: Int,
        private val maxPixels: Int,
        private val maxMisses: Int,
        private val startKey: LayerRule.Key?,
        private val startKeyWindowUs: Int,
        startX: Int,
        startY: Int,
        startPixels: Int,
        calibrate: Boolean
    ) {
        private val w = geometry.width
        private val h = geometry.height
        private val frame = w * h
        private val map = ActivityMap(w, h)
        // Each pixel's event before its last one: "active within W" here means two events within W. Isolated noise
        // fires once a window; a moving edge fires again and again, so this map keeps the object and drops the speckle.
        private val support = ActivityMap(w, h)
        val steps = ArrayList<Step>()

        /** A size to compare with: pixels selected over a window of that length. */
        private class Ref(val pixels: Int, val windowUs: Int)
        private var ref1: Ref? = if (startPixels > 0) Ref(startPixels, windowUs) else null      // one event a pixel
        private var ref2: Ref? = null                                                           // two events a pixel
        // The shape looked for and where its box is: the last selection's, or the start key's, or a point.
        private var shape: PixelMask = startKey?.let { k -> k.mask ?: PixelMask.build(k.x1 - k.x0, k.y1 - k.y0) { _, _ -> true } }
            ?: PixelMask.build(1, 1) { _, _ -> true }
        private var shapeX0 = startKey?.x0 ?: startX
        private var shapeY0 = startKey?.y0 ?: startY
        // The last two followed centres and their (absolute) times: the prediction moves on at their velocity.
        private var lastCx = startX
        private var lastCy = startY
        private var lastT = Long.MIN_VALUE
        private var prevCx = 0
        private var prevCy = 0
        private var prevT = Long.MIN_VALUE
        private var calibrating = calibrate
        // Failed steps in a row (skipped while there are at most maxMisses), why the last one failed, and the skipped
        // steps the object was picked up again after.
        private var misses = 0
        var lastMiss: Stop? = null
            private set
        var coasted = 0
            private set

        /** One counted event, in stream order: pixel [p] fired at [ts]. */
        fun mark(p: Int, ts: Int) {
            support.lastTs[p] = map.lastTs[p]
            map.lastTs[p] = ts
        }

        /** Takes over a window's maps as the walk back decoded them (copied: the walk reuses its own). */
        fun load(windowMap: ActivityMap, windowSupport: ActivityMap) {
            System.arraycopy(windowMap.lastTs, 0, map.lastTs, 0, map.lastTs.size)
            System.arraycopy(windowSupport.lastTs, 0, support.lastTs, 0, support.lastTs.size)
        }

        /**
         * The step at absolute time [t] unless its window is a hole ([hole]: WHOLE, GAPPED or EMPTY; the calibration
         * measures a gapped window too), with failures skipped while there are at most maxMisses in a row (the
         * calibration has nothing to carry on from: it fails at once). Null to go on, else why the follow ends.
         */
        fun advance(t: Long, hole: Int): Stop? {
            if (hole == WHOLE || (hole == GAPPED && calibrating)) {
                val measuring = calibrating
                val failed = step(t)
                if (failed == null) {
                    coasted += misses
                    misses = 0
                    lastMiss = null
                } else if (!measuring && misses < maxMisses) {
                    misses++
                    lastMiss = failed
                } else {
                    return failed
                }
            }
            return null
        }

        // Where the object should be at [t]: the last centre, moved on at the last velocity (constant velocity in time,
        // so a skipped window is bridged too, and a walk back in time extrapolates backwards).
        private fun predict(t: Long): Pair<Int, Int> {
            if (lastT == Long.MIN_VALUE || prevT == Long.MIN_VALUE || lastT == prevT) return Pair(lastCx, lastCy)
            val dt = t - lastT
            val span = lastT - prevT
            val x = lastCx + Math.floorDiv((lastCx - prevCx).toLong() * dt, span)
            val y = lastCy + Math.floorDiv((lastCy - prevCy).toLong() * dt, span)
            return Pair(x.toInt().coerceIn(0, w - 1), y.toInt().coerceIn(0, h - 1))
        }

        private fun isBackground(sel: ClusterSelector.Selection): Boolean =
            sel.truncated || sel.percolated || (sel.x0 == 0 && sel.y0 == 0 && sel.x1 == w && sel.y1 == h)

        // The reference of the other kind: the same window and shape, the other map (non-background only).
        private fun measureOther(twice: Boolean, sx: Int, sy: Int, reach: Int, t: Long, win: Int, cap: Int) {
            val other = ClusterSelector.selectNear(if (twice) map else support, shape, sx, sy, reach, t.toInt(), win, maxPixels = cap)
                ?: return
            if (isBackground(other)) return
            if (twice) ref1 = Ref(other.pixelCount, win) else ref2 = Ref(other.pixelCount, win)
        }

        // One step at absolute time [t]; null when it found the object, else why not.
        private fun step(t: Long): Stop? {
            val (px, py) = predict(t)
            val dx = px - lastCx
            val dy = py - lastCy
            val moving = lastT != Long.MIN_VALUE && prevT != Long.MIN_VALUE
            // How far the object may be from where it is predicted: a few pixels plus half the predicted move; with no
            // velocity yet (a follow from a point), the tap's seed radius.
            val reach = when {
                calibrating -> 4
                moving -> (4 + maxOf(Math.abs(dx), Math.abs(dy)) / 2).coerceAtMost(48)
                else -> seedRadius
            }
            val sx = shapeX0 + dx
            val sy = shapeY0 + dy
            // The budget follows the object: an arm close to the camera is a quarter of the frame on its own, so a fixed
            // cap would call it percolation; growth past maxGrowth is caught by the size check instead.
            val known = maxOf(ref1?.pixels ?: 0, ref2?.pixels ?: 0)
            val cap = if (known > 0) minOf(frame, maxOf(maxPixels, (known * (maxGrowth + 1)).toInt())) else minOf(frame, maxPixels)
            var problem = Stop.LOST
            var win = windowUs
            while (win >= windowUs / 4 && win > 0) {
                var shrunk = false
                for (twice in TWICE) {
                    val m = if (twice) support else map
                    val sel = ClusterSelector.selectNear(m, shape, sx, sy, reach, t.toInt(), win, maxPixels = cap)
                    if (sel == null) {
                        // Every later rung holds a subset of these events: nothing at all here means nothing there.
                        if (win == windowUs && !twice) return Stop.LOST
                        continue
                    }
                    if (isBackground(sel)) {
                        problem = Stop.PERCOLATED
                        continue
                    }
                    // The calibration has no size yet: it is bounded by the keyframe's own shape, scaled from the window
                    // that shape was measured over (a 10 ms tap followed over 40 ms may merge with a neighbour).
                    if (calibrating && startKey != null) {
                        val keyArea = startKey.mask?.count ?: ((startKey.x1 - startKey.x0) * (startKey.y1 - startKey.y0))
                        val area = sel.mask?.count ?: (sel.width * sel.height)
                        if (area > keyArea.toDouble() * maxOf(win, startKeyWindowUs) / startKeyWindowUs * maxGrowth) {
                            problem = Stop.SIZE_JUMP
                            continue
                        }
                    }
                    // Like with like; with no size of this kind yet, the other kind's: a two-event selection is part of
                    // the one-event one of the same object (smaller, by up to maxGrowth² before it counts as lost, never
                    // bigger by much), a one-event one holds it (bigger by up to maxGrowth, never much smaller).
                    val own = if (twice) ref2 else ref1
                    val other = if (twice) ref1 else ref2
                    val ref = own ?: other
                    if (ref != null) {
                        val expected = ref.pixels.toDouble() * win / ref.windowUs
                        val shrink = if (own == null && twice) maxGrowth * maxGrowth else maxGrowth
                        if (sel.pixelCount * shrink < expected) {
                            // Too small: the object stopped firing or fell apart. The other kind of this window has its own
                            // size to compare with; a shorter window would only hold less.
                            problem = Stop.SIZE_JUMP
                            shrunk = true
                            continue
                        }
                        if (sel.pixelCount > expected * maxGrowth) {
                            problem = Stop.SIZE_JUMP
                            continue
                        }
                    }
                    val (cx, cy) = centreOf(sel)
                    if (calibrating) {
                        // The keyframe's own window: its sizes of both kinds, and its velocity from the pixels that
                        // fired in the later half of the window against the earlier half.
                        if (twice) ref2 = Ref(sel.pixelCount, win) else ref1 = Ref(sel.pixelCount, win)
                        measureOther(twice, sx, sy, reach, t, win, cap)
                        inWindowShift(sel, m, t.toInt(), win, stepUs)?.let { (vx, vy) ->
                            prevCx = cx - vx
                            prevCy = cy - vy
                            prevT = t - stepUs
                        }
                        calibrating = false
                    } else {
                        prevCx = lastCx
                        prevCy = lastCy
                        prevT = lastT
                        if (twice) {
                            // The one-event selection of this window was refused (too big, or the background): its old
                            // size stays the better reference.
                            ref2 = Ref(sel.pixelCount, win)
                        } else {
                            ref1 = Ref(sel.pixelCount, win)
                            measureOther(false, sx, sy, reach, t, win, cap)      // keeps the two-event size current
                        }
                        steps += Step(LayerEdits.keyTimeFor(t - base, win.toLong()), LayerEdits.Selection.of(sel), sel.pixelCount, cx, cy, win, twice)
                    }
                    lastCx = cx
                    lastCy = cy
                    lastT = t
                    sel.mask?.let {
                        shape = it
                        shapeX0 = sel.x0
                        shapeY0 = sel.y0
                    }
                    return null
                }
                if (shrunk) return Stop.SIZE_JUMP
                win /= 2
            }
            return problem
        }
    }

    /**
     * How far [sel]'s object moves in [stepUs], from its own pixels: the centroid of those whose last event is in the
     * later half of the window against the earlier half's, half a window apart in time. Null when a half is empty.
     */
    private fun inWindowShift(sel: ClusterSelector.Selection, m: ActivityMap, nowUs: Int, windowUs: Int, stepUs: Long): Pair<Int, Int>? {
        val mask = sel.mask ?: return null
        val w = m.width
        val half = windowUs / 2
        if (half <= 0) return null
        var nE = 0L
        var xE = 0L
        var yE = 0L
        var nL = 0L
        var xL = 0L
        var yL = 0L
        mask.forEachPixel { mx, my ->
            val x = sel.x0 + mx
            val y = sel.y0 + my
            val idx = y * w + x
            if (m.isActive(idx, nowUs, windowUs)) {
                if (nowUs - m.lastTs[idx] < half) {
                    nL++
                    xL += x
                    yL += y
                } else {
                    nE++
                    xE += x
                    yE += y
                }
            }
        }
        if (nE == 0L || nL == 0L) return null
        val dx = (xL.toDouble() / nL - xE.toDouble() / nE) * stepUs / half
        val dy = (yL.toDouble() / nL - yE.toDouble() / nE) * stepUs / half
        return Pair(Math.round(dx).toInt(), Math.round(dy).toInt())
    }
}
