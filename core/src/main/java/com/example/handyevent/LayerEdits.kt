package com.example.handyevent

/**
 * The layer editor's commands as pure functions over an immutable [LayerSet], so the phone's playback screen and the
 * desktop make the same rules from the same selection, and draw the same outlines over a frame.
 *
 * A selection is a half-open sensor box (a tapped cluster's box with its pixel shape from [ClusterSelector], or a
 * dragged marquee without one) over a half-open time window in µs relative to the first event. Committing it adds one
 * new layer (`层 <id>`, the palette colour of its id) with one rule: a tapped cluster keeps its shape as a one-keyframe
 * [LayerRule.Track] that holds for the window, a marquee becomes a [LayerRule.BoxTime]. [Commit.CUT] hides the new
 * layer (the B view drops those events), [Commit.LABEL] keeps it visible, [Commit.ISOLATE] shows it alone.
 *
 * [commit], [outlinesAt] and the window commands are the phone's `PlaybackFragment.commitPending`,
 * `refreshOverlayBoxes` and edit-row buttons (2026-11-05 to 2026-11-15) moved here unchanged; since 2026-11-16 the
 * phone's playback screen and the desktop's edit mode both call them.
 */
object LayerEdits {

    enum class Commit { CUT, ISOLATE, LABEL }

    /** A fresh selection's window starts one frame pre-roll before "now" and lasts this long (the phone's default). */
    const val DEFAULT_WINDOW_US = 500_000L

    /** The shortest window a selection gets. */
    const val MIN_WINDOW_US = 10_000L

    /** The window lengths the phone's edit row offers: 0.1, 0.5 and 2 s. */
    val WINDOW_LENGTHS_US: List<Long> = listOf(100_000L, 500_000L, 2_000_000L)

    /** At most this many cells of one pixel-set rule are outlined, so a dense flicker layer cannot stall the overlay. */
    const val MAX_CELL_OUTLINES = 3600

    /** A selected region: a half-open sensor box and, for a tapped cluster, the shape inside it. */
    data class Selection(val x0: Int, val y0: Int, val x1: Int, val y1: Int, val mask: PixelMask? = null) {
        init {
            require(x1 > x0 && y1 > y0) { "selection box must have positive size" }
        }

        val width: Int get() = x1 - x0
        val height: Int get() = y1 - y0

        /** The shape when it covers exactly the box, which is when the phone makes a track of it. */
        val shape: PixelMask? get() = mask?.takeIf { it.width == width && it.height == height }

        companion object {
            fun of(cluster: ClusterSelector.Selection): Selection =
                Selection(cluster.x0, cluster.y0, cluster.x1, cluster.y1, cluster.mask)
        }
    }

    /** What [commit] made: the new set, the new layer's id and its rule. */
    class Result(val set: LayerSet, val layerId: Int, val rule: LayerRule)

    /** Where a fresh selection's window starts: one frame pre-roll before [positionRelUs], not before the recording. */
    fun defaultWindowStart(positionRelUs: Long): Long =
        (positionRelUs - PlaybackEngine.FRAME_PREROLL_US).coerceAtLeast(0L)

    /** [t0Us, t1Us) clamped as the phone clamps a window: its start inside the recording, at least [MIN_WINDOW_US] long. */
    fun clampWindow(t0Us: Long, t1Us: Long, durationUs: Long): Pair<Long, Long> {
        val start = t0Us.coerceIn(0L, durationUs.coerceAtLeast(0L))
        return start to t1Us.coerceAtLeast(start + MIN_WINDOW_US)
    }

    // The edit row's window buttons (the phone's 起点 / 终点 / 0.1·0.5·2 s / 到结尾). Each gives the window before
    // [clampWindow]; -1 in pendingT0 / pendingT1 means no window yet.

    /** Starts the window at the frame on screen; a later end is kept, else it ends [MIN_WINDOW_US] after. */
    fun windowStartingAt(positionRelUs: Long, pendingT1: Long): Pair<Long, Long> =
        positionRelUs to maxOf(pendingT1, positionRelUs + MIN_WINDOW_US)

    /** Ends the window at the frame on screen; the start is kept at least [MIN_WINDOW_US] before it, else one pre-roll before. */
    fun windowEndingAt(positionRelUs: Long, pendingT0: Long): Pair<Long, Long> {
        val t0 = if (pendingT0 >= 0) minOf(pendingT0, positionRelUs - MIN_WINDOW_US) else positionRelUs - PlaybackEngine.FRAME_PREROLL_US
        return t0.coerceAtLeast(0L) to positionRelUs
    }

    /** The window keeps its start (or takes [defaultWindowStart]) and gets [lengthUs]. */
    fun windowOfLength(pendingT0: Long, positionRelUs: Long, lengthUs: Long): Pair<Long, Long> {
        val t0 = if (pendingT0 >= 0) pendingT0 else defaultWindowStart(positionRelUs)
        return t0 to t0 + lengthUs
    }

    /** The window keeps its start (or takes [defaultWindowStart]) and runs past the recording's last event. */
    fun windowToEnd(pendingT0: Long, positionRelUs: Long, durationUs: Long): Pair<Long, Long> =
        (if (pendingT0 >= 0) pendingT0 else defaultWindowStart(positionRelUs)) to durationUs + 1L

    /**
     * Adds [selection] over `[t0Us, t1Us)` to [set] as a new layer with one rule, hidden, isolated or labelled. A tapped
     * cluster's one keyframe sits at [keyUs], the time its shape was measured ([keyTimeFor] of the tap; held inside the
     * window), with the shape held before it and after it to the window's ends: the same tube wherever the keyframe
     * is, but a follow ([KeyframeTracker.follow]) starts from the right moment.
     */
    fun commit(set: LayerSet, selection: Selection, t0Us: Long, t1Us: Long, kind: Commit, keyUs: Long = t0Us): Result {
        require(t1Us > t0Us) { "time window must have positive length" }
        val layerId = set.nextLayerId()
        val layer = EventLayer(
            id = layerId,
            name = "层 $layerId",
            colorArgb = LayerSet.paletteColor(layerId),
            visible = kind != Commit.CUT
        )
        val mask = selection.shape
        // A tapped cluster keeps its pixel shape: a one-keyframe tube that holds for the window.
        val rule: LayerRule = if (mask != null) {
            val key = keyUs.coerceIn(t0Us, t1Us - 1)
            LayerRule.Track(
                id = set.nextRuleId(),
                layerId = layerId,
                keys = listOf(LayerRule.Key(key, selection.x0, selection.y0, selection.x1, selection.y1, mask)),
                holdUs = t1Us - key,
                leadUs = key - t0Us
            )
        } else {
            LayerRule.BoxTime(
                id = set.nextRuleId(),
                layerId = layerId,
                x0 = selection.x0, y0 = selection.y0, x1 = selection.x1, y1 = selection.y1,
                t0Us = t0Us, t1Us = t1Us
            )
        }
        var next = set.withLayer(layer).withRule(rule)
        if (kind == Commit.ISOLATE) next = next.solo(layerId)
        return Result(next, layerId, rule)
    }

    // ── Keyframes: a cut that follows the object (2026-11-28) ───────────────────────────────────
    //
    // A tapped cluster commits as a one-keyframe track, its shape held over the window. To follow a moving object, tap
    // it again at other moments with the track selected: each tap becomes a keyframe, and between keyframes the tube's
    // box is interpolated and the nearer keyframe's shape resampled onto it ([LayerRule.Track]).

    /** A tap's keyframe time: the middle of the window its shape was measured over (the track's advice), not before 0. */
    fun keyTimeFor(positionRelUs: Long, selectWindowUs: Long): Long = (positionRelUs - selectWindowUs / 2).coerceAtLeast(0L)

    /** The track a new keyframe goes to: the selected rule when it is a track, else the selected layer's only track. */
    fun keyTarget(set: LayerSet, selectedLayerId: Int, selectedRuleId: Int = 0): LayerRule.Track? {
        if (selectedRuleId != 0) (set.rules.firstOrNull { it.id == selectedRuleId } as? LayerRule.Track)?.let { return it }
        if (selectedLayerId == 0) return null
        return set.rulesForLayer(selectedLayerId).filterIsInstance<LayerRule.Track>().singleOrNull()
    }

    /**
     * [track] with [selection] as a keyframe at [tUs] (one already at that time is replaced), at the track's own
     * priority in [set]. The track keeps its span where it can: a keyframe inside it leaves both ends, one before the
     * start becomes the new start, and one after the end gets [holdUs] after it (half the selection window reaches the
     * end of the frame the shape was measured on). A selection without a shape (a marquee) gives a box keyframe. With
     * [replaceWithinUs] the nearest keyframe that close is replaced too: the editor passes half the tap's window, so a
     * tap on the frame a keyframe is drawn on (",", ".") replaces that keyframe instead of adding one next to it.
     */
    fun addKey(set: LayerSet, track: LayerRule.Track, selection: Selection, tUs: Long, holdUs: Long, replaceWithinUs: Long = 0L): Result {
        val key = LayerRule.Key(tUs, selection.x0, selection.y0, selection.x1, selection.y1, selection.shape)
        // A tap on the frame of a keyframe measures half its window earlier: within [replaceWithinUs] the nearest
        // keyframe (ties to the later, the one whose shape is drawn) is that one, and the tap replaces it.
        val near = if (replaceWithinUs <= 0L) null else
            track.keys.minWithOrNull(compareBy<LayerRule.Key>({ Math.abs(it.tUs - tUs) }, { -it.tUs }))
                ?.takeIf { Math.abs(it.tUs - tUs) <= replaceWithinUs }
        val keys = (track.keys.filter { it.tUs != tUs && it !== near } + key).sortedBy { it.tUs }
        val lead = (keys.first().tUs - track.t0Us).coerceAtLeast(0L)
        val last = keys.last().tUs
        val hold = if (track.t1Us > last) track.t1Us - last else holdUs.coerceAtLeast(1L)
        val next = track.copy(keys = keys, leadUs = lead, holdUs = hold)
        return Result(set.withRuleReplaced(next), track.layerId, next)
    }

    /**
     * What a tap that found nothing says. When the selected track's layer is hidden and the B view is on, the object
     * that track cut is not drawn at all, so its events cannot be tapped there: say to tap it in the A view (adding a
     * keyframe to a cut is the usual reason to tap it again).
     */
    fun emptyTapText(set: LayerSet?, selectedLayerId: Int, selectedRuleId: Int, layersApplied: Boolean, windowUs: Long): String {
        val ms = windowUs / 1000
        if (set != null && layersApplied) {
            val target = keyTarget(set, selectedLayerId, selectedRuleId)
            if (target != null && !set.isLayerVisible(target.layerId)) {
                return "此处 $ms ms 内没有可见事件：所选轨迹的层是隐藏的，它剪掉的东西在 B 视图里不画，切到 A 视图再点"
            }
        }
        return "此处 $ms ms 内没有事件"
    }

    /**
     * [track] without the keyframe whose shape is drawn at [tUs] (the frame on screen): the nearest one, ties going to
     * the later, as [LayerRule.Track.keyAt] picks the shape between two keyframes; only when it is at most [withinUs]
     * away. At the track's own priority; the span stays (the lead before the first keyframe and the hold after the last
     * grow to keep t0 and t1), and between its neighbours the tube is interpolated as if it had never been there. The
     * way to drop one bad step of a follow without undoing the rest. Null when the track has a single keyframe or none
     * is that near.
     */
    fun removeKey(set: LayerSet, track: LayerRule.Track, tUs: Long, withinUs: Long): Result? {
        if (track.keys.size < 2) return null
        val nearest = track.keys.minWithOrNull(compareBy<LayerRule.Key>({ Math.abs(it.tUs - tUs) }, { -it.tUs })) ?: return null
        if (Math.abs(nearest.tUs - tUs) > withinUs) return null
        val keys = track.keys.filter { it !== nearest }
        val next = track.copy(keys = keys, leadUs = keys.first().tUs - track.t0Us, holdUs = track.t1Us - keys.last().tUs)
        return Result(set.withRuleReplaced(next), track.layerId, next)
    }

    /** [track] with every step of a [KeyframeTracker] run as a keyframe ([addKey] in turn): one edit for the whole follow. */
    fun addKeys(set: LayerSet, track: LayerRule.Track, steps: List<KeyframeTracker.Step>, holdUs: Long): Result {
        var result = Result(set, track.layerId, track)
        for (step in steps) result = addKey(result.set, result.rule as LayerRule.Track, step.selection, step.tUs, holdUs)
        return result
    }

    // ── An existing rule's time span (the desktop timeline's grips, 2026-11-19) ─────────────────
    //
    // Each command takes the pointer's time and returns the rule as close to it as the rule allows, so a caller can
    // pass the raw time of a drag and draw what comes back. Times are µs relative to the first event, [durationUs] the
    // recording's last event; an end at or past it means "to the end" (`durationUs + 1`, so the last event is in, or
    // `Long.MAX_VALUE` for a noise rule, as it is by default). A span keeps at least [MIN_WINDOW_US].
    //
    // What a rule allows follows from what it holds. A box, a pixel set or a noise rule is the same everywhere in its
    // window: either edge moves, and the window moves as a whole. A track's keyframes were placed on an object at their
    // times: its edges change only the hold before the first keyframe and after the last, and it does not move, unless
    // it has one keyframe (a tapped cluster held over a window), which is as constant as a box. A motion field holds
    // one measured velocity per window: its edges drop whole windows (they snap to the window grid, which keeps the
    // grid every motion field must share), it never grows past the windows it has and it does not move.

    /** True when [rule]'s window can move as a whole: a box, pixel set, noise rule or one-keyframe track inside the recording that does not already cover all of it. */
    fun canMove(rule: LayerRule, durationUs: Long): Boolean {
        val kind = when (rule) {
            is LayerRule.BoxTime, is LayerRule.PixelSet, is LayerRule.Noise -> true
            is LayerRule.Track -> rule.keys.size == 1
            is LayerRule.MotionField -> false
        }
        return kind && rule.t0Us >= 0L && rule.t1Us <= durationUs + 1 && !(rule.t0Us <= 0L && rule.t1Us > durationUs)
    }

    /** [rule] starting at [t0Us], or as near as it can (see the section above); its end stays. */
    fun withStart(rule: LayerRule, t0Us: Long, durationUs: Long): LayerRule {
        val end = rule.t1Us
        return when (rule) {
            is LayerRule.MotionField -> {
                // At or before the recording's start nothing is dropped: a field that begins before 0 is drawn from 0,
                // and its first window still holds events. Past that the time is inside the recording (no overflow).
                if (t0Us <= 0L || rule.windows == 0) return rule
                val k = Math.floorDiv(t0Us - rule.t0Us + rule.windowUs / 2, rule.windowUs).coerceIn(0L, rule.windows - 1L).toInt()
                if (k == 0) rule else windowsOf(rule, k, rule.windows)
            }
            is LayerRule.Track -> if (rule.keys.size == 1) {
                val t0 = startWithin(t0Us, end, durationUs) ?: return rule
                constantTrack(rule, t0, end)
            } else {
                // Only the lead before the first keyframe changes.
                val first = rule.keys.first().tUs
                val t0 = t0Us.coerceAtMost(first).coerceAtLeast(minOf(0L, first))
                if (first - t0 == rule.leadUs) rule else rule.copy(leadUs = first - t0)
            }
            else -> {
                val t0 = startWithin(t0Us, end, durationUs) ?: return rule
                withSpan(rule, t0, end)
            }
        }
    }

    /** [rule] ending at [t1Us], or as near as it can (see the section above); its start stays. */
    fun withEnd(rule: LayerRule, t1Us: Long, durationUs: Long): LayerRule {
        val start = rule.t0Us
        val toEnd = t1Us >= durationUs
        return when (rule) {
            is LayerRule.MotionField -> {
                // To the end keeps every window: a supplier's last window usually runs past the last event.
                if (toEnd || rule.windows == 0) return rule
                val k = Math.floorDiv(t1Us - rule.t0Us + rule.windowUs / 2, rule.windowUs).coerceIn(1L, rule.windows.toLong()).toInt()
                if (k == rule.windows) rule else windowsOf(rule, 0, k)
            }
            is LayerRule.Track -> if (rule.keys.size == 1) {
                val t1 = endWithin(if (toEnd) durationUs + 1 else t1Us, start, durationUs + 1) ?: return rule
                constantTrack(rule, start, t1)
            } else {
                // Only the hold after the last keyframe changes; the end stays after it.
                val last = rule.keys.last().tUs
                val t1 = (if (toEnd) durationUs + 1 else t1Us).coerceAtMost(maxOf(durationUs + 1, last + 1)).coerceAtLeast(last + 1)
                if (t1 - last == rule.holdUs) rule else rule.copy(holdUs = t1 - last)
            }
            is LayerRule.Noise -> {
                if (toEnd) return if (rule.t1Us == Long.MAX_VALUE) rule else rule.copy(t1Us = Long.MAX_VALUE)
                val t1 = endWithin(t1Us, start, durationUs) ?: return rule
                rule.copy(t1Us = t1)
            }
            else -> {
                val t1 = endWithin(if (toEnd) durationUs + 1 else t1Us, start, durationUs + 1) ?: return rule
                withSpan(rule, start, t1)
            }
        }
    }

    /** A rule's span for a notice or a rule list: seconds, "开头" / "结尾" where it runs past the recording. */
    fun spanText(rule: LayerRule, durationUs: Long): String {
        val a = if (rule.t0Us <= 0L) "开头" else String.format(java.util.Locale.US, "%.3f s", rule.t0Us / 1e6)
        val b = if (rule.t1Us > durationUs) "结尾" else String.format(java.util.Locale.US, "%.3f s", rule.t1Us / 1e6)
        return "$a – $b"
    }

    /** Why [rule]'s span stops where it does ([withStart], [withEnd] and [movedBy] above). */
    fun retimeLimitText(rule: LayerRule): String = when (rule) {
        is LayerRule.Track -> if (rule.keys.size > 1) {
            String.format(
                java.util.Locale.US, "轨迹的起止不能越过它的关键帧（%d 帧，%.3f–%.3f s），也不能整体平移",
                rule.keys.size, rule.keys.first().tUs / 1e6, rule.keys.last().tUs / 1e6
            )
        } else {
            "起止要在录像之内，至少 10 ms"
        }
        is LayerRule.MotionField -> "运动场按整窗（${rule.windowUs / 1000} ms）裁剪，不能超出已有的 ${rule.windows} 窗，也不能平移"
        else -> "起止要在录像之内，至少 10 ms"
    }

    /** [rule] moved by [deltaUs], held inside `[0, durationUs + 1]`; unchanged when it cannot move ([canMove]). */
    fun movedBy(rule: LayerRule, deltaUs: Long, durationUs: Long): LayerRule {
        if (!canMove(rule, durationUs)) return rule
        val d = deltaUs.coerceIn(-rule.t0Us, durationUs + 1 - rule.t1Us)
        return if (d == 0L) rule else rule.shiftedBy(d)
    }

    /** A start in `[0, durationUs]` that leaves [MIN_WINDOW_US] before [end], or null when there is no room. */
    private fun startWithin(t0Us: Long, end: Long, durationUs: Long): Long? {
        val hi = minOf(end - MIN_WINDOW_US, durationUs)
        return if (hi < 0L) null else t0Us.coerceIn(0L, hi)
    }

    /** An end in `[start⁺ + MIN_WINDOW_US, hi]` (start⁺ = the start inside the recording), or null when there is no room. */
    private fun endWithin(t1Us: Long, start: Long, hi: Long): Long? {
        val lo = maxOf(start, 0L) + MIN_WINDOW_US
        return if (lo > hi) null else t1Us.coerceIn(lo, hi)
    }

    private fun withSpan(rule: LayerRule, t0: Long, t1: Long): LayerRule = when (rule) {
        is LayerRule.BoxTime -> if (t0 == rule.t0Us && t1 == rule.t1Us) rule else rule.copy(t0Us = t0, t1Us = t1)
        is LayerRule.PixelSet -> if (t0 == rule.t0Us && t1 == rule.t1Us) rule else rule.copy(t0Us = t0, t1Us = t1)
        is LayerRule.Noise -> if (t0 == rule.t0Us && t1 == rule.t1Us) rule else rule.copy(t0Us = t0, t1Us = t1)
        else -> rule
    }

    /**
     * A one-keyframe track over `[t0, t1)`: its one box and shape hold throughout. The keyframe keeps its time (when
     * the shape was measured, where a follow starts) while that is inside the new span, else it moves to the nearer end.
     */
    private fun constantTrack(rule: LayerRule.Track, t0: Long, t1: Long): LayerRule.Track {
        if (t0 == rule.t0Us && t1 == rule.t1Us) return rule
        val key = rule.keys.first().tUs.coerceIn(t0, t1 - 1)
        return rule.copy(keys = listOf(rule.keys.first().copy(tUs = key)), leadUs = key - t0, holdUs = t1 - key)
    }

    /** Windows `[from, to)` of a motion field: the same grid (whole windows dropped), the same velocities. */
    private fun windowsOf(rule: LayerRule.MotionField, from: Int, to: Int): LayerRule.MotionField {
        val c = rule.cells
        return rule.copy(
            t0Us = rule.t0Us + from * rule.windowUs,
            vxFp = rule.vxFp.copyOfRange(from * c, to * c),
            vyFp = rule.vyFp.copyOfRange(from * c, to * c),
            present = rule.present.copyOfRange(from, to),
            thresholds = rule.thresholds?.copyOfRange(from, to)
        )
    }

    // ── Supplier results: what a set brings, merging it in, checking it ─────────────────────────

    /** The rule's `type` in the sidecar. */
    fun typeName(rule: LayerRule): String = when (rule) {
        is LayerRule.BoxTime -> "box_time"
        is LayerRule.PixelSet -> "pixel_set"
        is LayerRule.Track -> "track"
        is LayerRule.Noise -> "noise"
        is LayerRule.MotionField -> "motion_field"
    }

    /**
     * [set] without the layers whose rules are all of [types] (and without those rules): what a supplier that
     * re-makes such layers (a motion-field supplier: `motion_field`) replaces, so a second run does not pile up.
     * Layers without rules, and layers with any rule of another type, stay.
     */
    fun withoutLayersOfTypes(set: LayerSet, types: Set<String>): LayerSet {
        if (types.isEmpty()) return set
        var next = set
        for (layer in set.layers) {
            val rules = set.rulesForLayer(layer.id)
            if (rules.isNotEmpty() && rules.all { typeName(it) in types }) next = next.withoutLayer(layer.id)
        }
        return next
    }

    /** The layers and rules of [result] that [input] does not have (by id), as a set over [result]'s base. */
    fun addedBy(result: LayerSet, input: LayerSet): LayerSet {
        val layerIds = input.layers.map { it.id }.toHashSet()
        val ruleIds = input.rules.map { it.id }.toHashSet()
        return LayerSet(
            result.baseEventTsUs,
            result.layers.filter { it.id !in layerIds },
            result.rules.filter { it.id !in ruleIds }
        )
    }

    /**
     * [incoming]'s layers and rules added to [base] with fresh ids after [base]'s (names, colours, kinds and
     * visibility kept; [incoming] is re-expressed against [base]'s first event). A rule into a BACKGROUND layer
     * goes below every existing rule, so the objects, noise and hot pixels already there keep carving it (as the
     * phone inserts its IMU background); every other rule goes on top, in [incoming]'s order. Rules whose layer is
     * not in [incoming] are dropped.
     */
    fun merge(base: LayerSet, incoming: LayerSet): LayerSet {
        val inc = incoming.rebased(base.baseEventTsUs)
        var nextLayer = base.nextLayerId()
        var nextRule = base.nextRuleId()
        val idMap = HashMap<Int, Int>()
        val newLayers = inc.layers.map { layer -> layer.copy(id = nextLayer++).also { idMap[layer.id] = it.id } }
        val background = ArrayList<LayerRule>()
        val onTop = ArrayList<LayerRule>()
        for (rule in inc.rules) {
            val layerId = idMap[rule.layerId] ?: continue
            val moved = withId(rule.withLayer(layerId), nextRule++)
            if (inc.layer(rule.layerId)?.kind == LayerKind.BACKGROUND) background += moved else onTop += moved
        }
        return LayerSet(base.baseEventTsUs, base.layers + newLayers, background + base.rules + onTop, base.baseVisible)
    }

    private fun withId(rule: LayerRule, id: Int): LayerRule = when (rule) {
        is LayerRule.BoxTime -> rule.copy(id = id)
        is LayerRule.PixelSet -> rule.copy(id = id)
        is LayerRule.Track -> rule.copy(id = id)
        is LayerRule.Noise -> rule.copy(id = id)
        is LayerRule.MotionField -> rule.copy(id = id)
    }

    /**
     * Why [set] cannot be played, or null: all enabled motion-field rules must share one window grid (the same
     * window length and phase), which [LayerAssigner] requires; a supplier's result is checked before it is used.
     */
    fun motionGridProblem(set: LayerSet): String? {
        val motion = set.rules.filterIsInstance<LayerRule.MotionField>().filter { it.enabled }
        val first = motion.firstOrNull() ?: return null
        val phase = Math.floorMod(first.t0Us, first.windowUs)
        val other = motion.firstOrNull { it.windowUs != first.windowUs || Math.floorMod(it.t0Us, it.windowUs) != phase } ?: return null
        return "运动场规则的时间窗网格不一致：规则 ${first.id} 每窗 ${first.windowUs} µs、相位 $phase µs，" +
            "规则 ${other.id} 每窗 ${other.windowUs} µs、相位 ${Math.floorMod(other.t0Us, other.windowUs)} µs"
    }

    /** One rule's outline at a moment, for the overlay over the frame (the phone's `EditOverlayView.Box`). */
    data class Outline(
        val ruleId: Int,
        val layerId: Int,
        val x0: Int,
        val y0: Int,
        val x1: Int,
        val y1: Int,
        val color: Int,
        val label: String,
        /** The rule applies at that moment; an inactive outline is drawn dim. */
        val active: Boolean,
        /** The rule's layer is hidden: its events are dropped from the B view. */
        val hidden: Boolean,
        val selected: Boolean,
        /** The shape inside the box (a track's keyframe), when it has one. */
        val mask: PixelMask? = null
    )

    /**
     * The outlines of [set]'s rules at [tRelUs]: a box rule's box (always, dim while inactive); a track's
     * cross-section at that moment with its shape (outside its span only a selected track shows its first keyframe,
     * dim); a pixel set's cells (padded by 2 px when they are single pixels, at most [MAX_CELL_OUTLINES]) while active
     * or selected. Noise and motion-field rules judge each event and have no outline. [width] × [height] is the sensor.
     */
    fun outlinesAt(set: LayerSet, tRelUs: Long, selectedLayerId: Int, width: Int, height: Int): List<Outline> {
        val out = ArrayList<Outline>()
        val scratch = IntArray(4)
        for (rule in set.rules) {
            val layer = set.layer(rule.layerId) ?: continue
            val hidden = !set.isLayerVisible(layer.id)
            val selected = layer.id == selectedLayerId
            when (rule) {
                is LayerRule.BoxTime -> out += Outline(
                    rule.id, layer.id, rule.x0, rule.y0, rule.x1, rule.y1, layer.colorArgb, layer.name,
                    active = rule.enabled && rule.activeAt(tRelUs), hidden = hidden, selected = selected
                )
                is LayerRule.Track -> {
                    if (rule.enabled && rule.boxAt(tRelUs, scratch)) {
                        out += Outline(
                            rule.id, layer.id, scratch[0], scratch[1], scratch[2], scratch[3], layer.colorArgb, layer.name,
                            active = true, hidden = hidden, selected = selected, mask = rule.maskAt(tRelUs)
                        )
                    } else if (selected) {
                        val k = rule.keys.first()
                        out += Outline(
                            rule.id, layer.id, k.x0, k.y0, k.x1, k.y1, layer.colorArgb, layer.name,
                            active = false, hidden = hidden, selected = true, mask = k.mask
                        )
                    }
                }
                is LayerRule.PixelSet -> {
                    val active = rule.enabled && rule.activeAt(tRelUs)
                    if (!active && !selected) continue
                    val size = rule.cellSize
                    val pad = if (size == 1) 2 else 0
                    var shown = 0
                    for (c in rule.cells) {
                        if (shown++ >= MAX_CELL_OUTLINES) break
                        val cx = c % rule.cols
                        val cy = c / rule.cols
                        out += Outline(
                            rule.id, layer.id,
                            (cx * size - pad).coerceAtLeast(0), (cy * size - pad).coerceAtLeast(0),
                            ((cx + 1) * size + pad).coerceAtMost(width), ((cy + 1) * size + pad).coerceAtMost(height),
                            layer.colorArgb, label = "", active = active, hidden = hidden, selected = selected
                        )
                    }
                }
                is LayerRule.Noise -> Unit
                is LayerRule.MotionField -> Unit
            }
        }
        return out
    }
}
