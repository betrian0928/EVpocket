package com.example.handyevent

/**
 * The assignment pass: one layer id per event, in stream order, for one [LayerSet] snapshot.
 *
 * Stateless rules ([LayerRule.BoxTime], [LayerRule.PixelSet], [LayerRule.Track]) are answered from
 * the event alone. Stateful ones need other events, and this class carries that state along the
 * stream, so every consumer of such a set (playback, the A/B accumulator, the automatic layering's
 * motion pass, the PC harness) goes through one assigner per stream position:
 *
 *  - [LayerRule.Noise] needs the events before e: the MLPF's 7×7 timestamp/polarity surface
 *    ([MlpfEventDenoiser]), parameter-free, so every noise rule shares it and [rebuild] keeps it
 *    across snapshot changes. A seek starts cold, and the engine feeds [warmUpUs] of events
 *    through [warmUp] before the first event it judges; nothing older can affect a verdict.
 *  - [LayerRule.MotionField] needs the whole window around e, the events after it included. In
 *    that window-stateful mode ([isWindowStateful]) events are not assigned on the spot: [offer]
 *    buffers them and, whenever a window of the rules' grid is complete, judges it (the image of
 *    warped events is counted over all of the window's events, then every event looks its own
 *    support up) and hands it to the caller's [Sink] in stream order; [flush] judges what is left
 *    at the end of a segment. The judge of a completed window runs on the common pool while the
 *    caller goes on decoding; the window reaches the sink, in stream order and on the caller's
 *    thread, at the caller's next [offer] or [flush]. Everything therefore comes back one window
 *    late (plus the slice in which it is handed over), and a seek's
 *    warm-up covers the window of the first presented event ([warmUpUs] ≥ the window). The noise
 *    surface still absorbs each event when that event is judged, i.e. in stream order.
 *
 * Either way the result equals a run from the start of the file, which is what the PC reproduces
 * (`tools/evt3_layers.py`). Not thread-safe: one instance per thread and stream position. A
 * large window is judged on [parallelism] threads internally (row bands of the counts images,
 * polarity planes of the integral images, and the verdicts band by band: the noise surface is
 * kept in row bands with halo rows, each band judged in stream order against its own rows), with
 * the same ids as one thread would give.
 *
 * Because the MLPF logit is a function of the stream alone, it can also be computed once per file
 * ([MlpfLogitCache]): with [mlpfFromCache] the caller hands every event's logit over with the
 * events (`logits`, indexed like them) and the MLPF rules compare those, with the same ids; the
 * surface is then kept only for a BAF rule.
 */
class LayerAssigner private constructor(
    val layers: LayerSet,
    val width: Int,
    val height: Int,
    inheritedSurfaces: Array<MlpfEventDenoiser>?,
    inheritedWindows: Windows?,
    /** Threads a window is judged on; 1 keeps everything in the calling thread. */
    val parallelism: Int,
    /**
     * True when every [assign], [offer] and [warmUp] call brings the events' MLPF logits
     * ([MlpfLogitCache]); kept by [rebuild].
     */
    val mlpfFromCache: Boolean
) {
    constructor(
        layers: LayerSet,
        width: Int = SensorDefaults.CAM_W,
        height: Int = SensorDefaults.CAM_H,
        parallelism: Int = DEFAULT_PARALLELISM,
        mlpfFromCache: Boolean = false
    ) : this(layers, width, height, null, null, parallelism.coerceAtLeast(1), mlpfFromCache)

    /**
     * Receives assigned events in the window-stateful mode: `ids[i]` is the layer of event `i` of
     * `[offset, offset + count)`. The arrays belong to the assigner and are valid during the call
     * only; a sink may compact that range in place.
     */
    fun interface Sink {
        fun onAssigned(xyp: IntArray, ts: IntArray, ids: IntArray, offset: Int, count: Int)
    }

    private val rules: Array<LayerRule> = layers.rules.filter { it.enabled }.toTypedArray()
    private val kind = IntArray(rules.size) {
        when (rules[it]) {
            is LayerRule.Noise -> KIND_NOISE
            is LayerRule.MotionField -> KIND_MOTION
            else -> KIND_PLAIN
        }
    }
    private val motion: Array<LayerRule.MotionField> = rules.filterIsInstance<LayerRule.MotionField>().toTypedArray()
    private val motionIndex = IntArray(rules.size) { k -> motion.indexOfFirst { it === rules[k] } }

    private val hasMlpf: Boolean = rules.any { it is LayerRule.Noise && !it.isBaf }
    private val hasBaf: Boolean = rules.any { it is LayerRule.Noise && it.isBaf }

    /**
     * True when an enabled rule needs the noise surface; the engine then warms up before judging.
     * With [mlpfFromCache] only a BAF rule does: the MLPF verdicts arrive with the events.
     */
    val isStateful: Boolean = hasBaf || (hasMlpf && !mlpfFromCache)

    /** True when an enabled rule needs whole windows: assign through [offer] and [flush], not [assign]. */
    val isWindowStateful: Boolean = motion.isNotEmpty()

    /** The window grid of the motion-field rules (µs), 0 without them; all enabled ones must share it. */
    val windowUs: Long = motion.firstOrNull()?.windowUs ?: 0L
    private val gridPhase: Long = motion.firstOrNull()?.let { Math.floorMod(it.t0Us, it.windowUs) } ?: 0L

    init {
        for (r in motion) {
            require(r.windowUs == windowUs && Math.floorMod(r.t0Us, r.windowUs) == gridPhase) {
                "motion-field rules must share one window grid (window $windowUs us, phase $gridPhase us)"
            }
        }
    }

    /** Events to feed through [warmUp] before the first judged one so a cold start is exact. */
    val warmUpUs: Long = maxOf(
        if (isStateful) MlpfEventDenoiser.MEMORY_US else 0L,
        if (isWindowStateful) windowUs else 0L
    )

    /**
     * The noise surface, created on first need and kept through [rebuild], in [bands] row bands:
     * band b owns rows `[bandLo[b], bandLo[b+1])` and its [MlpfEventDenoiser] also holds [HALO]
     * rows on either side, absorbed redundantly by every band whose surface has the row, so an
     * owned event reads the same 7x7 neighbourhood it would read off one whole-sensor surface. A
     * window's verdicts are then judged band by band on separate threads, each band in stream
     * order against its own rows, and nothing is merged. One band when [parallelism] is 1.
     */
    private val bands: Int =
        if (parallelism > 1) minOf(2 * parallelism, height / (2 * HALO + 1)).coerceAtLeast(1) else 1
    private val bandLo = IntArray(bands + 1) { b -> (b.toLong() * height / bands).toInt() }
    /** First sensor row held by band b's surface (its halo included). */
    private val rowBase = IntArray(bands) { b -> maxOf(0, bandLo[b] - HALO) }
    private val bandOfRow = IntArray(height).also { for (b in 0 until bands) java.util.Arrays.fill(it, bandLo[b], bandLo[b + 1], b) }
    private val surfaces: Array<MlpfEventDenoiser>? =
        inheritedSurfaces ?: if (isStateful) Array(bands) { b -> MlpfEventDenoiser(width, minOf(height, bandLo[b + 1] + HALO) - rowBase[b]) } else null

    init {
        require(inheritedSurfaces == null || inheritedSurfaces.size == bands) { "a rebuilt assigner keeps its band count" }
    }

    /**
     * True when this assigner keeps a noise surface current: its set needs one, or it inherited one through [rebuild]
     * (kept for a later snapshot that may need it again). Without one and without [isWindowStateful], [assign] has no
     * effect but its ids, so a caller that has them already may skip it (the engine's judged-ahead spans).
     */
    val holdsSurface: Boolean get() = surfaces != null

    /** Slices with fewer events are judged on the calling thread: the fork is not worth it. */
    private val parallelMinEvents: Int =
        if (hasMlpf && !mlpfFromCache) PARALLEL_MIN_EVENTS_MLPF else PARALLEL_MIN_EVENTS

    // The events of a slice or window partitioned by band for the band-parallel verdict pass ([partition]).
    private var bandIdx = IntArray(0)
    private val bandStart = IntArray(bands + 1)
    private var chunkCounts = IntArray(0)

    /** The buffers of the window-stateful mode; kept through [rebuild] while it stays that mode. */
    private val windows: Windows? =
        inheritedWindows ?: if (isWindowStateful) Windows(mlpfFromCache) else null

    private val active = arrayOfNulls<LayerRule>(rules.size)
    private val activeKind = IntArray(rules.size)
    private val activeMotion = IntArray(rules.size)
    private var scratch = IntArray(0)

    // Per-window images of warped events: one per motion rule, plus the zero-velocity images the
    // GAIN test compares against (one polarity-blind, one polarity-aware). Allocated on first use.
    private val iwe = arrayOfNulls<IntArray>(motion.size)
    private val motionWindow = IntArray(motion.size)
    /** The motion rules that have the window being judged. */
    private val liveMotion = IntArray(motion.size)
    /** Integral images of [iwe] for the CONTRAST test, (width+1)×(height+1) per polarity plane. */
    private val integral = arrayOfNulls<IntArray>(motion.size)
    private var staticBlind: IntArray? = null
    private var staticAware: IntArray? = null

    /** Same surface and window buffer, new snapshot (the buffer only while the new set is window-stateful). */
    fun rebuild(next: LayerSet): LayerAssigner {
        if (next === layers) return this
        val keepWindow = next.rules.any { it.enabled && it is LayerRule.MotionField }
        awaitJudge()
        return LayerAssigner(next, width, height, surfaces, if (keepWindow) windows else null, parallelism, mlpfFromCache)
    }

    /** Forgets the surface and the open window: a seek, or a restart from the top of the file. */
    fun reset() {
        awaitJudge()
        surfaces?.forEach { it.reset() }
        windows?.let {
            it.open.clear()
            it.judging.clear()
        }
    }

    /**
     * Absorbs events without presenting them: the pre-roll before a seek target. They feed the
     * noise surface and, in the window-stateful mode, the window they fall in (so the first
     * presented window is judged over all of its events), but are never handed to a sink.
     * [logits]: the events' MLPF logits, at the same indices; required with [mlpfFromCache].
     */
    fun warmUp(xyp: IntArray, ts: IntArray, offset: Int, count: Int, logits: ShortArray? = null) {
        if (count <= 0) return
        requireLogits(logits)
        val st = windows
        if (st != null) {
            // Judging a window with no sink would lose its presentable events: the caller flushes first.
            check(st.pending == 0) { "flush() the pending window before warming up without a sink" }
            st.open.push(xyp, ts, offset, count, emit = false, logits)
            drain(null, all = false)
            return
        }
        absorb(xyp, ts, offset, count)
    }

    private fun requireLogits(logits: ShortArray?) {
        require(!mlpfFromCache || logits != null) { "an assigner fed from an MLPF cache needs the events' logits" }
    }

    /** Buffered events still to be handed to a sink (window-stateful mode); 0 otherwise. */
    val pending: Int get() = windows?.pending ?: 0

    private fun absorb(xyp: IntArray, ts: IntArray, offset: Int, count: Int) {
        if (surfaces == null) return
        val end = offset + count
        for (i in offset until end) {
            val packed = xyp[i]
            val x = packed ushr 11
            val y = (packed ushr 1) and 0x3FF
            if (x < width && y < height) absorbAll(x, y, packed and 1, ts[i])
        }
    }

    /** Absorbs one in-sensor event into every band surface that holds its row: its owner's and, in a halo row, the neighbour's. */
    private fun absorbAll(x: Int, y: Int, p: Int, t: Int) {
        val ss = surfaces ?: return
        val b = bandOfRow[y]
        ss[b].absorb(x, y - rowBase[b], p, t)
        if (b > 0 && y < bandLo[b] + HALO) ss[b - 1].absorb(x, y - rowBase[b - 1], p, t)
        if (b + 1 < bands && y >= bandLo[b + 1] - HALO) ss[b + 1].absorb(x, y - rowBase[b + 1], p, t)
    }

    /**
     * Writes the layer id of every event in `[offset, offset + count)` to the same positions of
     * [out] and absorbs the events into the surface. Last enabled matching rule wins, as in
     * [LayerSet.layerOf]; a noise rule matches when the MLPF logit is below its threshold. A large
     * slice is judged on [parallelism] threads ([judgeRange]), with the ids one thread would give.
     * Refused for a window-stateful set, whose verdicts need the whole window: use [offer].
     * [logits]: the events' MLPF logits, at the same indices; required with [mlpfFromCache].
     */
    fun assign(xyp: IntArray, ts: IntArray, offset: Int, count: Int, out: IntArray, logits: ShortArray? = null) {
        check(windows == null) { "a set with a motion-field rule is assigned through offer() and flush(): the verdict needs the whole window" }
        if (count <= 0) return
        requireLogits(logits)
        val end = offset + count
        if (rules.isEmpty()) {
            java.util.Arrays.fill(out, offset, end, 0)
            absorb(xyp, ts, offset, count)
            return
        }
        val base = layers.baseEventTsUs
        // Exact time span of the slice, then only the rules whose window touches it; a slice is a
        // millisecond or so, so this is a short list.
        var tMin = ts[offset]
        var tMax = ts[offset]
        for (i in offset + 1 until end) {
            val t = ts[i]
            if (t < tMin) tMin = t
            if (t > tMax) tMax = t
        }
        val n = shortlist(tMin.toLong() - base, tMax.toLong() - base)
        if (n == 0) {
            java.util.Arrays.fill(out, offset, end, 0)
            absorb(xyp, ts, offset, count)
            return
        }
        judgeRange(xyp, ts, out, offset, count, base, n, logits)
    }

    /**
     * The window-stateful entry point: buffers `[offset, offset + count)` (copied), hands the window
     * judged since the last call to [sink] (in stream order, on this thread) and starts judging the
     * window this slice completed, if any, on the common pool; that one reaches the sink at the
     * next call or at [flush]. For a set without a motion-field rule it assigns on the spot and
     * hands the slice straight back. [logits]: as for [assign] (copied with the events).
     */
    fun offer(xyp: IntArray, ts: IntArray, offset: Int, count: Int, sink: Sink, logits: ShortArray? = null) {
        if (count <= 0) return
        requireLogits(logits)
        val st = windows
        if (st == null) {
            val end = offset + count
            if (scratch.size < end) scratch = IntArray(maxOf(end, scratch.size * 2))
            assign(xyp, ts, offset, count, scratch, logits)
            sink.onAssigned(xyp, ts, scratch, offset, count)
            return
        }
        st.open.push(xyp, ts, offset, count, emit = true, logits)
        drain(sink, all = false)
    }

    /** Hands over the window being judged and judges what is still buffered: the last, partial window of a segment. */
    fun flush(sink: Sink) {
        if (windows == null) return
        drain(sink, all = true)
    }

    /** Rules whose span touches `[tFirstRel, tLastRel]`, into [active]; returns how many. */
    private fun shortlist(tFirstRel: Long, tLastRel: Long): Int {
        var n = 0
        for (k in rules.indices) {
            val rule = rules[k]
            if (rule.t1Us > tFirstRel && rule.t0Us <= tLastRel) {
                active[n] = rule
                activeKind[n] = kind[k]
                activeMotion[n] = motionIndex[k]
                n++
            }
        }
        return n
    }

    /**
     * One event against the [n] shortlisted rules, its noise verdict read off [s], the band
     * surface holding the event's row (whose first row is sensor row [yShift]); absorbs nothing.
     * With [mlpfFromCache] the MLPF logit is [cached] instead.
     */
    private fun judge(packed: Int, t: Int, base: Long, n: Int, s: MlpfEventDenoiser?, yShift: Int, cached: Int): Int {
        val x = packed ushr 11
        // y occupies bits 1..10 (720 rows); bit 11 already belongs to x, so mask 10 bits.
        val y = (packed ushr 1) and 0x3FF
        val p = packed and 1
        val tRel = t.toLong() - base
        val inside = x < width && y < height
        var logit = 0
        var judged = false
        var id = 0
        for (k in 0 until n) {
            val rule = active[k]!!
            val hit = when (activeKind[k]) {
                KIND_NOISE -> {
                    val nr = rule as LayerRule.Noise
                    if (inside && tRel >= nr.t0Us && tRel < nr.t1Us) {
                        if (nr.isBaf) {
                            s!!.neighbourSupport(x, y - yShift, t, nr.radius, nr.dtTicks) < nr.minSupport
                        } else {
                            if (!judged) {
                                logit = if (mlpfFromCache) cached else s!!.logitNumerator128(x, y - yShift, p, t)
                                judged = true
                            }
                            logit < nr.thresholdLogit128
                        }
                    } else {
                        false
                    }
                }
                KIND_MOTION -> motionHit(activeMotion[k], x, y, p, tRel)
                else -> rule.matches(x, y, p, tRel)
            }
            if (hit) id = rule.layerId
        }
        return id
    }

    /** [judge] on the calling thread, then the surface takes the event, rejected ones included (MLPF semantics). */
    private fun judgeAndAbsorb(packed: Int, t: Int, base: Long, n: Int, cached: Int): Int {
        val x = packed ushr 11
        val y = (packed ushr 1) and 0x3FF
        val b = bandOfRow[if (y < height) y else height - 1]
        val id = judge(packed, t, base, n, surfaces?.get(b), rowBase[b], cached)
        if (x < width && y < height) absorbAll(x, y, packed and 1, t)
        return id
    }

    // ── window-stateful mode ──────────────────────────────────────────────

    /**
     * Judges every complete window at the front of the open buffer (all of them when [all]) and
     * emits it. A window is judged on the common pool ([Windows.task]) while the caller goes on
     * filling the next one, and emitted, on the caller's thread and in stream order, by [settle]
     * at the next window, [offer] or [flush]. Without a sink (warm-up) it is judged here and
     * nothing is emitted.
     */
    private fun drain(sink: Sink?, all: Boolean) {
        val st = windows!!
        val base = layers.baseEventTsUs
        while (st.open.size > 0) {
            val ob = st.open
            val firstRel = ob.ts[0].toLong() - base
            val wStart = gridPhase + Math.floorDiv(firstRel - gridPhase, windowUs) * windowUs
            val wEnd = wStart + windowUs
            if (!all && ob.maxTs.toLong() - base < wEnd) break      // the window is still open
            settle(sink)                                            // frees the judging slot
            val m = ob.takeWindow(base, wEnd)
            // The open buffer becomes the judging slot; what arrived after the window moves to the other one.
            val nb = st.judging
            ob.moveTailTo(nb, m)
            st.judging = ob
            st.open = nb
            ob.judged = m
            if (sink == null) {
                judgeWindow(ob, m, wStart, wEnd)
            } else {
                st.task = java.util.concurrent.ForkJoinPool.commonPool().submit { judgeWindow(ob, m, wStart, wEnd) }
            }
        }
        if (all) settle(sink)
    }

    /** Waits for the window being judged, if any, and hands it to [sink]; without a sink it must hold nothing presentable. */
    private fun settle(sink: Sink?) {
        val st = windows ?: return
        awaitJudge()
        val jb = st.judging
        val m = jb.judged
        if (m == 0) return
        if (sink != null) {
            var i = 0
            while (i < m) {
                if (!jb.emit[i]) {
                    i++
                    continue
                }
                var j = i + 1
                while (j < m && jb.emit[j]) j++
                sink.onAssigned(jb.xyp, jb.ts, jb.ids, i, j - i)
                i = j
            }
        } else {
            check(jb.pending == 0) { "a judged window with presentable events needs a sink" }
        }
        jb.clear()
    }

    /**
     * Blocks until the window being judged on the pool, if any, is done; its error is rethrown here. The wait ignores
     * interrupts (2026-11-28): the engine stops its playback thread with one, and a wait cut short left the judge
     * running on the pool while the next job reset and refilled the same images and surfaces, and the stopped job's
     * last window was never presented. The interrupt flag is set again afterwards, so the caller still sees the stop.
     */
    private fun awaitJudge() {
        val st = windows ?: return
        val t = st.task ?: return
        var interrupted = false
        try {
            while (true) {
                try {
                    t.get()
                    break
                } catch (_: InterruptedException) {
                    interrupted = true
                }
            }
        } catch (e: java.util.concurrent.ExecutionException) {
            throw e.cause ?: e
        } finally {
            st.task = null
            if (interrupted) Thread.currentThread().interrupt()
        }
    }

    /**
     * Assigns `[0, m)` of [wb], the events of the grid window `[wStartRel, wEndRel)`.
     *
     * Three passes, each spread over [parallelism] threads when the window is large, with the same
     * result as one thread: the counts images are accumulated by row band (every band scans all
     * events and increments only its own rows, so nothing is written twice and nothing is merged),
     * the integral images by polarity plane, and the verdicts by chunk of events, or, with a noise
     * rule, by band of the surface: each band judges the events of its own rows in stream order
     * and absorbs them (its halo rows' events too) into its own surface.
     */
    private fun judgeWindow(wb: WindowBuffer, m: Int, wStartRel: Long, wEndRel: Long) {
        if (m <= 0) return
        val base = layers.baseEventTsUs
        val n = shortlist(wStartRel, wEndRel - 1)
        val xyp = wb.xyp
        val ts = wb.ts
        val ids = wb.ids
        if (n == 0) {
            // No rule touches this window: layer 0 throughout, the surface still takes every event.
            absorb(xyp, ts, 0, m)
            java.util.Arrays.fill(ids, 0, m, 0)
            return
        }
        // Which window of each motion rule this is (-1: none, or no motion stored for it), and the images it needs.
        val plane = width * height
        var live = 0
        var needBlind = false
        var needAware = false
        var contrastPlanes = 0
        for (mi in motion.indices) {
            val r = motion[mi]
            val w = r.windowOf(wStartRel)
            motionWindow[mi] = if (w >= 0 && r.present[w]) w else -1
            if (motionWindow[mi] < 0) continue
            liveMotion[live++] = mi
            val planes = if (r.polarityAware) 2 else 1
            if (iwe[mi]?.size != planes * plane) iwe[mi] = IntArray(planes * plane)
            when (r.test) {
                LayerRule.MotionField.Test.CONTRAST -> {
                    val size = planes * (width + 1) * (height + 1)
                    if (integral[mi]?.size != size) integral[mi] = IntArray(size)
                    contrastPlanes += planes
                }
                LayerRule.MotionField.Test.GAIN -> if (r.polarityAware) needAware = true else needBlind = true
                LayerRule.MotionField.Test.SUPPORT -> Unit
            }
        }
        if (needBlind && staticBlind == null) staticBlind = IntArray(plane)
        if (needAware && staticAware == null) staticAware = IntArray(2 * plane)
        val parallel = parallelism > 1 && m >= PARALLEL_MIN_EVENTS
        val imageBands = if (parallel) parallelism else 1
        val images = live + (if (needBlind) 1 else 0) + (if (needAware) 1 else 0)
        runTasks(images * imageBands) { task ->
            val img = task / imageBands
            val band = task % imageBands
            val y0 = (band.toLong() * height / imageBands).toInt()
            val y1 = ((band + 1L) * height / imageBands).toInt()
            when {
                img < live -> countWarped(liveMotion[img], xyp, ts, m, base, y0, y1)
                img == live && needBlind -> countStill(staticBlind!!, false, xyp, m, y0, y1)
                else -> countStill(staticAware!!, true, xyp, m, y0, y1)
            }
        }
        runTasks(contrastPlanes) { task ->
            var left = task
            for (k in 0 until live) {
                val mi = liveMotion[k]
                val r = motion[mi]
                if (r.test != LayerRule.MotionField.Test.CONTRAST) continue
                val planes = if (r.polarityAware) 2 else 1
                if (left < planes) {
                    integrate(mi, left)
                    break
                }
                left -= planes
            }
        }
        judgeRange(xyp, ts, ids, 0, m, base, n, wb.lg)
    }

    /**
     * The verdict pass: ids of events `[offset, offset + count)` of ([xyp], [ts]) into the same
     * positions of [out], against the [n] shortlisted rules, every event absorbed into the surface
     * in stream order. A large slice is split over [parallelism] threads with the same result: by
     * chunk when there is no surface (every verdict depends on the images alone), otherwise by band
     * of the surface, each band judging the events of its own rows in stream order and absorbing
     * them, its halo rows' events too, into its own surface. [lgs]: the events' cached MLPF logits
     * at the same indices ([mlpfFromCache]), else null.
     */
    private fun judgeRange(xyp: IntArray, ts: IntArray, out: IntArray, offset: Int, count: Int, base: Long, n: Int, lgs: ShortArray?) {
        val end = offset + count
        if (parallelism <= 1 || count < parallelMinEvents) {
            for (i in offset until end) out[i] = judgeAndAbsorb(xyp[i], ts[i], base, n, if (lgs != null) lgs[i].toInt() else 0)
            return
        }
        val ss = surfaces
        if (ss == null) {
            // No surface (no noise rule, or MLPF verdicts from the cache): every verdict is the event's own.
            val chunks = 4 * parallelism
            runTasks(chunks) { c ->
                val i0 = offset + (c.toLong() * count / chunks).toInt()
                val i1 = offset + ((c + 1L) * count / chunks).toInt()
                for (i in i0 until i1) out[i] = judge(xyp[i], ts[i], base, n, null, 0, if (lgs != null) lgs[i].toInt() else 0)
            }
            return
        }
        partition(xyp, offset, count)
        runTasks(bands) { b ->
            val s = ss[b]
            val shift = rowBase[b]
            val lo = bandLo[b]
            val hi = bandLo[b + 1]
            val last = b == bands - 1
            for (k in bandStart[b] until bandStart[b + 1]) {
                val i = bandIdx[k]
                val packed = xyp[i]
                val x = packed ushr 11
                val y = (packed ushr 1) and 0x3FF
                val t = ts[i]
                if ((y >= lo && y < hi) || (last && y >= height)) {
                    out[i] = judge(packed, t, base, n, s, shift, if (lgs != null) lgs[i].toInt() else 0)
                }
                if (x < width && y < height) s.absorb(x, y - shift, packed and 1, t)
            }
        }
    }

    /**
     * Stable partition of events `[offset, offset + count)` of [xyp] by owner band into [bandIdx]
     * (ranges in [bandStart]); an in-sensor event in a halo row is listed under the neighbour band
     * as well, to be absorbed there. A counting sort in parallel: counts per chunk, then every
     * chunk writes at its own offsets, so each band's list is in stream order.
     */
    private fun partition(xyp: IntArray, offset: Int, count: Int) {
        val chunks = 4 * parallelism
        val cols = bands
        if (chunkCounts.size < chunks * cols) chunkCounts = IntArray(chunks * cols)
        val cc = chunkCounts
        java.util.Arrays.fill(cc, 0, chunks * cols, 0)
        runTasks(chunks) { c ->
            val row = c * cols
            val i0 = offset + (c.toLong() * count / chunks).toInt()
            val i1 = offset + ((c + 1L) * count / chunks).toInt()
            for (i in i0 until i1) {
                val packed = xyp[i]
                val x = packed ushr 11
                val y = (packed ushr 1) and 0x3FF
                val b = bandOfRow[if (y < height) y else height - 1]
                cc[row + b]++
                if (x < width && y < height) {
                    if (b > 0 && y < bandLo[b] + HALO) cc[row + b - 1]++
                    if (b + 1 < bands && y >= bandLo[b + 1] - HALO) cc[row + b + 1]++
                }
            }
        }
        var total = 0
        for (b in 0 until bands) {
            bandStart[b] = total
            for (c in 0 until chunks) {
                val k = c * cols + b
                val cnt = cc[k]
                cc[k] = total
                total += cnt
            }
        }
        bandStart[bands] = total
        if (bandIdx.size < total) bandIdx = IntArray(maxOf(total, bandIdx.size * 2))
        val idx = bandIdx
        runTasks(chunks) { c ->
            val row = c * cols
            val i0 = offset + (c.toLong() * count / chunks).toInt()
            val i1 = offset + ((c + 1L) * count / chunks).toInt()
            for (i in i0 until i1) {
                val packed = xyp[i]
                val x = packed ushr 11
                val y = (packed ushr 1) and 0x3FF
                val b = bandOfRow[if (y < height) y else height - 1]
                idx[cc[row + b]++] = i
                if (x < width && y < height) {
                    if (b > 0 && y < bandLo[b] + HALO) idx[cc[row + b - 1]++] = i
                    if (b + 1 < bands && y >= bandLo[b + 1] - HALO) idx[cc[row + b + 1]++] = i
                }
            }
        }
    }

    /** Runs [count] independent tasks, on the common pool when this assigner is parallel. */
    private fun runTasks(count: Int, task: (Int) -> Unit) {
        if (count <= 0) return
        if (count == 1 || parallelism <= 1) {
            for (i in 0 until count) task(i)
            return
        }
        java.util.stream.IntStream.range(0, count).parallel().forEach { task(it) }
    }

    /** Counts the window's events warped by motion rule [mi] into rows `[y0, y1)` of its image, clearing them first. */
    private fun countWarped(mi: Int, xyp: IntArray, ts: IntArray, m: Int, base: Long, y0: Int, y1: Int) {
        val r = motion[mi]
        val w = motionWindow[mi]
        val img = iwe[mi]!!
        val plane = width * height
        val aware = r.polarityAware
        java.util.Arrays.fill(img, y0 * width, y1 * width, 0)
        if (aware) java.util.Arrays.fill(img, plane + y0 * width, plane + y1 * width, 0)
        val tmid = r.midOf(w)
        // The warp is computed again when the event is judged: caching the index per event was
        // measured at +2 % throughput for 4 bytes per event per rule, so the counts image's random
        // access is the cost, not the arithmetic (which is also why a band can afford to scan all events).
        for (i in 0 until m) {
            val packed = xyp[i]
            val y = (packed ushr 1) and 0x3FF
            val x = packed ushr 11
            val dt = ts[i].toLong() - base - tmid
            val k = r.velIndex(x, y, w)
            val yw = r.warpY(y, dt, k)
            if (yw < y0 || yw >= y1) continue
            val xw = r.warpX(x, dt, k)
            if (xw < 0 || xw >= width) continue
            var idx = (yw * width + xw).toInt()
            if (aware && (packed and 1) != 0) idx += plane
            img[idx]++
        }
    }

    /** Counts the window's events where they are (the GAIN test's zero-velocity image) into rows `[y0, y1)`. */
    private fun countStill(img: IntArray, aware: Boolean, xyp: IntArray, m: Int, y0: Int, y1: Int) {
        val plane = width * height
        java.util.Arrays.fill(img, y0 * width, y1 * width, 0)
        if (aware) java.util.Arrays.fill(img, plane + y0 * width, plane + y1 * width, 0)
        for (i in 0 until m) {
            val packed = xyp[i]
            val y = (packed ushr 1) and 0x3FF
            if (y < y0 || y >= y1) continue
            val x = packed ushr 11
            if (x >= width) continue
            img[y * width + x + (if (aware && (packed and 1) != 0) plane else 0)]++
        }
    }

    /** Summed-area table of plane [pl] of rule [mi]'s image, so a box sum is four reads; row 0 and column 0 stay zero. */
    private fun integrate(mi: Int, pl: Int) {
        val img = iwe[mi]!!
        val ii = integral[mi]!!
        val stride = width + 1
        val src = pl * width * height
        val dst = pl * stride * (height + 1)
        java.util.Arrays.fill(ii, dst, dst + stride, 0)
        for (yy in 0 until height) {
            var rowSum = 0
            val rowOut = dst + (yy + 1) * stride
            val rowAbove = dst + yy * stride
            ii[rowOut] = 0
            for (xx in 0 until width) {
                rowSum += img[src + yy * width + xx]
                ii[rowOut + xx + 1] = ii[rowAbove + xx + 1] + rowSum
            }
        }
    }

    /** The motion-field verdict for one event of the window being judged (IWEs already counted). */
    private fun motionHit(mi: Int, x: Int, y: Int, p: Int, tRel: Long): Boolean {
        val w = motionWindow[mi]
        if (w < 0) return false
        val r = motion[mi]
        if (tRel < r.t0Us || tRel >= r.t1Us) return false
        val plane = width * height
        val dt = tRel - r.midOf(w)
        val k = r.velIndex(x, y, w)
        val xw = r.warpX(x, dt, k)
        val yw = r.warpY(y, dt, k)
        var support = 0
        if (xw >= 0 && xw < width && yw >= 0 && yw < height) {
            var idx = (yw * width + xw).toInt()
            if (r.polarityAware && p != 0) idx += plane
            support = iwe[mi]!![idx]
        }
        if (support < r.thresholdAt(w)) return false
        if (r.test == LayerRule.MotionField.Test.CONTRAST) {
            // support * area * 100 >= contrast_x100 * box sum, the box clipped at the sensor edge (PC: motion_field_contrast)
            val pl = if (r.polarityAware && p != 0) 1 else 0
            val stride = width + 1
            val ii = integral[mi]!!
            val dst = pl * stride * (height + 1)
            val rad = r.contrastRadius
            val y0 = maxOf(0L, yw - rad).toInt()
            val y1 = minOf(height.toLong(), yw + rad + 1).toInt()
            val x0 = maxOf(0L, xw - rad).toInt()
            val x1 = minOf(width.toLong(), xw + rad + 1).toInt()
            val boxSum = ii[dst + y1 * stride + x1] - ii[dst + y0 * stride + x1] - ii[dst + y1 * stride + x0] + ii[dst + y0 * stride + x0]
            val area = (y1 - y0) * (x1 - x0)
            if (support.toLong() * area.toLong() * 100L < r.contrastX100.toLong() * boxSum.toLong()) return false
        }
        if (r.test == LayerRule.MotionField.Test.GAIN) {
            var still = 0
            if (x < width && y < height) {
                still = if (r.polarityAware) staticAware!![y * width + x + (if (p != 0) plane else 0)]
                else staticBlind!![y * width + x]
            }
            if (support.toLong() * 100L < r.gainX100.toLong() * still.toLong()) return false
        }
        return true
    }

    /**
     * Keeps the events whose assigned layer is visible, compacting `xyp`, `ts` and `ids` in place
     * from [offset]; returns the kept count and adds to [stats].
     */
    fun compact(
        xyp: IntArray,
        ts: IntArray,
        ids: IntArray,
        offset: Int,
        count: Int,
        stats: LayerFilterStats? = null
    ): Int {
        if (count <= 0) return 0
        if (stats != null) stats.input += count
        if (layers.isIdentity) {
            if (stats != null) stats.kept += count
            return count
        }
        val end = offset + count
        var write = offset
        for (i in offset until end) {
            val id = ids[i]
            if (layers.isLayerVisible(id)) {
                if (write != i) {
                    xyp[write] = xyp[i]
                    ts[write] = ts[i]
                    ids[write] = id
                }
                write++
            }
        }
        val kept = write - offset
        if (stats != null) stats.kept += kept
        return kept
    }

    /** [assign] then [compact] with an internal id buffer: the one-call form for a consumer without a tap. */
    fun filterInPlace(
        xyp: IntArray,
        ts: IntArray,
        offset: Int,
        count: Int,
        stats: LayerFilterStats? = null,
        logits: ShortArray? = null
    ): Int {
        check(windows == null) { "a set with a motion-field rule is assigned through offer() and flush(): the verdict needs the whole window" }
        if (count <= 0) return 0
        if (surfaces == null && layers.isIdentity) {
            if (stats != null) {
                stats.input += count
                stats.kept += count
            }
            return count
        }
        val end = offset + count
        if (scratch.size < end) scratch = IntArray(maxOf(end, scratch.size * 2))
        assign(xyp, ts, offset, count, scratch, logits)
        return compact(xyp, ts, scratch, offset, count, stats)
    }

    /**
     * The window-stateful mode's buffers: [open] receives offered events; [judging] holds the window
     * being judged on the pool ([task]) or judged and not yet emitted ([WindowBuffer.judged]).
     */
    private class Windows(withLogits: Boolean) {
        var open = WindowBuffer(withLogits)
        var judging = WindowBuffer(withLogits)
        var task: java.util.concurrent.Future<*>? = null
        val pending: Int get() = open.pending + judging.pending
    }

    /**
     * Events of one slot of the window-stateful mode, in arrival order: a copy of the offered
     * events (with their cached MLPF logits when the assigner reads a cache), an id per event once
     * judged, and whether each is to be handed to the sink (warm-up events are not).
     */
    private class WindowBuffer(withLogits: Boolean) {
        var xyp = IntArray(1 shl 16)
        var ts = IntArray(1 shl 16)
        var ids = IntArray(1 shl 16)
        var emit = BooleanArray(1 shl 16)
        var lg: ShortArray? = if (withLogits) ShortArray(1 shl 16) else null
        var size = 0
        /** Buffered events marked for a sink. */
        var pending = 0
        /** Newest timestamp ever pushed: the decoder keeps timestamps monotonic, so it closes windows. */
        var maxTs = Int.MIN_VALUE
        /** In the judging slot: how many events at the front are the judged window (0: none). */
        var judged = 0

        fun clear() {
            size = 0
            pending = 0
            maxTs = Int.MIN_VALUE
            judged = 0
        }

        private fun ensure(total: Int) {
            if (total > xyp.size) {
                val cap = maxOf(total, xyp.size * 2)
                xyp = xyp.copyOf(cap)
                ts = ts.copyOf(cap)
                ids = ids.copyOf(cap)
                emit = emit.copyOf(cap)
                lg = lg?.copyOf(cap)
            }
        }

        /** Appends events `[from, size)` with their flags to [other] and truncates this buffer to [from]. */
        fun moveTailTo(other: WindowBuffer, from: Int) {
            val n = size - from
            if (n <= 0) return
            other.ensure(other.size + n)
            System.arraycopy(xyp, from, other.xyp, other.size, n)
            System.arraycopy(ts, from, other.ts, other.size, n)
            System.arraycopy(emit, from, other.emit, other.size, n)
            lg?.let { System.arraycopy(it, from, other.lg!!, other.size, n) }
            for (i in from until size) {
                if (emit[i]) {
                    other.pending++
                    pending--
                }
                if (ts[i] > other.maxTs) other.maxTs = ts[i]
            }
            other.size += n
            size = from
        }

        fun push(sx: IntArray, st: IntArray, offset: Int, count: Int, emit: Boolean, slg: ShortArray?) {
            ensure(size + count)
            System.arraycopy(sx, offset, xyp, size, count)
            System.arraycopy(st, offset, ts, size, count)
            lg?.let { System.arraycopy(slg!!, offset, it, size, count) }
            java.util.Arrays.fill(this.emit, size, size + count, emit)
            if (emit) pending += count
            for (i in offset until offset + count) if (st[i] > maxTs) maxTs = st[i]
            size += count
        }

        /** Moves the events with `t − base < wEndRel` to the front, arrival order kept; returns how many. */
        fun takeWindow(base: Long, wEndRel: Long): Int {
            var m = 0
            while (m < size && ts[m].toLong() - base < wEndRel) m++
            var straggler = false
            for (i in m until size) {
                if (ts[i].toLong() - base < wEndRel) {
                    straggler = true
                    break
                }
            }
            if (!straggler) return m
            // Rare (the decoder keeps timestamps monotonic): a stable partition by window.
            val nx = IntArray(size)
            val nt = IntArray(size)
            val ne = BooleanArray(size)
            val old = lg
            val nl = if (old != null) ShortArray(size) else null
            var w = 0
            for (pass in 0..1) {
                for (i in 0 until size) {
                    val early = ts[i].toLong() - base < wEndRel
                    if (early == (pass == 0)) {
                        nx[w] = xyp[i]
                        nt[w] = ts[i]
                        ne[w] = emit[i]
                        if (nl != null) nl[w] = old!![i]
                        w++
                    }
                }
                if (pass == 0) m = w
            }
            System.arraycopy(nx, 0, xyp, 0, size)
            System.arraycopy(nt, 0, ts, 0, size)
            System.arraycopy(ne, 0, emit, 0, size)
            if (nl != null) System.arraycopy(nl, 0, old!!, 0, size)
            return m
        }

    }

    companion object {
        private const val KIND_PLAIN = 0
        private const val KIND_NOISE = 1
        private const val KIND_MOTION = 2
        /** Rows a band's surface holds beyond its own on each side: the MLPF's 7x7 patch radius (a BAF radius is at most 3 too). */
        const val HALO = 3

        /**
         * Slices or windows with fewer events are judged in the calling thread. Measured on a 24-thread
         * PC with 8 threads: a forked BAF slice costs about 135 us plus 7 ns an event against 53 ns an
         * event sequentially, so the fork pays from about 3,000 events; the engine's 20,000-event
         * slices fork at this bound, a few thousand events do not.
         */
        const val PARALLEL_MIN_EVENTS = 1 shl 13

        /** The same bound with an MLPF noise rule, whose verdict costs about a microsecond an event. */
        const val PARALLEL_MIN_EVENTS_MLPF = 1 shl 11

        /** Threads a window is judged on by default: the cores, at most 8 (more bands only add scans of the events). */
        val DEFAULT_PARALLELISM: Int = Runtime.getRuntime().availableProcessors().coerceIn(1, 8)
    }
}
