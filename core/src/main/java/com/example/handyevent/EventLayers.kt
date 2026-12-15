package com.example.handyevent

/**
 * Layers over an immutable event stream.
 *
 * The RAW file is never edited. Instead, ordered [LayerRule]s assign every event to a layer
 * (layer 0 is the unassigned base), and each layer is visible or hidden. "Delete this cluster"
 * is therefore "a manual box×time rule into a hidden layer"; "isolate it" is "solo that layer";
 * "label it" is the same rule into a layer that stays visible. Automatic layering (hot pixels,
 * flicker, motion-consistent clusters, the denoiser's verdict) plugs in as further rule kinds and
 * reuses the same visibility, replay and sidecar machinery.
 *
 * Rules come in two kinds. Stateless ones answer from the event alone ([LayerRule.matches]) and
 * are what [LayerSet.layerOf] and [LayerSet.filterInPlace] evaluate. Stateful ones answer from
 * other events — [LayerRule.Noise] from the events before e, [LayerRule.MotionField] from the
 * whole window around e — so only a [LayerAssigner], which carries that state along the stream,
 * evaluates them; the stateless entry points refuse them ([LayerSet.filterInPlace]) or, for a
 * spatial question, ignore them ([LayerSet.layerOf]).
 *
 * Times inside rules are µs relative to the recording's first event ([LayerSet.baseEventTsUs]),
 * so a sidecar stays meaningful across the decoder's absolute-timestamp conventions.
 *
 * [LayerSet] is immutable; editing produces a new instance, which lets the playback thread read
 * one consistent snapshot while the UI thread builds the next one, and makes undo a stack of
 * old snapshots.
 */
enum class LayerKind { MANUAL, NOISE, HOT_PIXEL, FLICKER, MOTION, BACKGROUND }

data class EventLayer(
    val id: Int,
    val name: String,
    val colorArgb: Int,
    val visible: Boolean = true,
    val kind: LayerKind = LayerKind.MANUAL
)

/**
 * One bit per pixel over a `width × height` box, row-major (bit `my * width + mx`): the shape a
 * [LayerRule.Key] gives its box, so a track holds an object's pixels and not the rectangle around
 * them. Immutable and compared by content. The sidecar stores it run-length encoded: alternating
 * counts of clear and set pixels in row-major order, the first count (possibly 0) being clear
 * pixels, summing to `width × height`.
 */
class PixelMask private constructor(val width: Int, val height: Int, private val bits: LongArray) {
    init {
        require(width >= 1 && height >= 1) { "mask must have positive size" }
        require(bits.size == wordsFor(width, height)) { "mask storage does not match its size" }
    }

    /** Number of set pixels. */
    val count: Int by lazy {
        var n = 0
        for (w in bits) n += java.lang.Long.bitCount(w)
        n
    }

    operator fun get(mx: Int, my: Int): Boolean {
        val i = my * width + mx
        return (bits[i ushr 6] ushr (i and 63)) and 1L != 0L
    }

    /** Alternating clear / set run lengths over the row-major bits, starting with a clear run (possibly 0). */
    fun toRuns(): IntArray {
        val out = ArrayList<Int>()
        var current = false
        var run = 0
        val total = width * height
        for (i in 0 until total) {
            val set = (bits[i ushr 6] ushr (i and 63)) and 1L != 0L
            if (set != current) {
                out += run
                run = 0
                current = set
            }
            run++
        }
        out += run
        return out.toIntArray()
    }

    /** Number of runs [toRuns] would produce: a measure of the shape's complexity. */
    fun runCount(): Int = runCountOf(bits, width * height)

    /** Calls [action] for every set pixel, row-major. */
    inline fun forEachPixel(action: (mx: Int, my: Int) -> Unit) {
        val w = width
        for (wi in words.indices) {
            var word = words[wi]
            while (word != 0L) {
                val i = (wi shl 6) + java.lang.Long.numberOfTrailingZeros(word)
                word = word and (word - 1)
                action(i % w, i / w)
            }
        }
    }

    /** The bitmap words; read-only by convention ([forEachPixel] needs them inline). */
    @PublishedApi internal val words: LongArray get() = bits

    override fun equals(other: Any?): Boolean =
        other is PixelMask && other.width == width && other.height == height && other.bits.contentEquals(bits)

    private val hash: Int by lazy { (width * 31 + height) * 31 + bits.contentHashCode() }
    override fun hashCode(): Int = hash
    override fun toString(): String = "PixelMask(${width}×$height, $count px)"

    companion object {
        fun wordsFor(width: Int, height: Int): Int = (width * height + 63) ushr 6

        /** Runs in the first [total] bits of a row-major bitmap, counted a word at a time. */
        fun runCountOf(bits: LongArray, total: Int): Int {
            var transitions = 0
            var carry = 0L
            val words = (total + 63) ushr 6
            for (wi in 0 until words) {
                val w = bits[wi]
                var diff = w xor ((w shl 1) or carry)
                val valid = total - (wi shl 6)
                if (valid < 64) diff = diff and ((1L shl valid) - 1)
                transitions += java.lang.Long.bitCount(diff)
                carry = w ushr 63
            }
            return transitions + 1
        }

        /** Copies the first [wordsFor] words of [bits], a row-major bitmap the caller built. */
        fun of(width: Int, height: Int, bits: LongArray): PixelMask =
            PixelMask(width, height, bits.copyOf(wordsFor(width, height)))

        fun build(width: Int, height: Int, set: (mx: Int, my: Int) -> Boolean): PixelMask {
            val bits = LongArray(wordsFor(width, height))
            for (my in 0 until height) for (mx in 0 until width) {
                if (set(mx, my)) {
                    val i = my * width + mx
                    bits[i ushr 6] = bits[i ushr 6] or (1L shl (i and 63))
                }
            }
            return PixelMask(width, height, bits)
        }

        /** Inverse of [toRuns]; rejects runs that do not cover the box exactly. */
        fun fromRuns(width: Int, height: Int, runs: IntArray): PixelMask {
            val total = width * height
            val bits = LongArray(wordsFor(width, height))
            var i = 0
            var set = false
            for (run in runs) {
                require(run >= 0 && i + run <= total) { "runs do not fit the mask" }
                if (set) for (k in i until i + run) bits[k ushr 6] = bits[k ushr 6] or (1L shl (k and 63))
                i += run
                set = !set
            }
            require(i == total) { "runs cover $i pixels, the mask has $total" }
            return PixelMask(width, height, bits)
        }
    }
}

sealed class LayerRule {
    abstract val id: Int
    abstract val layerId: Int
    abstract val enabled: Boolean
    /** Half-open time window, µs relative to the base event timestamp. */
    abstract val t0Us: Long
    abstract val t1Us: Long

    abstract fun matches(x: Int, y: Int, polarity: Int, tRelUs: Long): Boolean
    /** True when the verdict needs earlier events: evaluated by a [LayerAssigner], never by [matches]. */
    open val stateful: Boolean get() = false
    abstract fun withEnabled(enabled: Boolean): LayerRule
    abstract fun withLayer(layerId: Int): LayerRule
    /** Same rule expressed relative to a base that is [deltaUs] earlier. */
    abstract fun shiftedBy(deltaUs: Long): LayerRule

    fun activeAt(tRelUs: Long): Boolean = tRelUs >= t0Us && tRelUs < t1Us

    /** Axis-aligned sensor box (half-open) over a time window, optionally one polarity. */
    data class BoxTime(
        override val id: Int,
        override val layerId: Int,
        val x0: Int,
        val y0: Int,
        val x1: Int,
        val y1: Int,
        override val t0Us: Long,
        override val t1Us: Long,
        val polarity: Int? = null,
        override val enabled: Boolean = true
    ) : LayerRule() {
        init {
            require(x1 > x0 && y1 > y0) { "box must have positive size" }
            require(t1Us > t0Us) { "time window must have positive length" }
        }

        override fun matches(x: Int, y: Int, polarity: Int, tRelUs: Long): Boolean =
            tRelUs >= t0Us && tRelUs < t1Us &&
                x >= x0 && x < x1 && y >= y0 && y < y1 &&
                (this.polarity == null || this.polarity == polarity)

        override fun withEnabled(enabled: Boolean): LayerRule = copy(enabled = enabled)
        override fun withLayer(layerId: Int): LayerRule = copy(layerId = layerId)
        override fun shiftedBy(deltaUs: Long): LayerRule = copy(t0Us = t0Us + deltaUs, t1Us = t1Us + deltaUs)
    }

    /**
     * A set of cells of a [cellSize]-pixel grid over a time window: hot pixels (cell 1) or
     * flickering regions (cell 16, say). [cells] are grid indices `cy * cols + cx`.
     */
    class PixelSet(
        override val id: Int,
        override val layerId: Int,
        val cellSize: Int,
        val cols: Int,
        val rows: Int,
        val cells: IntArray,
        override val t0Us: Long,
        override val t1Us: Long,
        val polarity: Int? = null,
        override val enabled: Boolean = true
    ) : LayerRule() {
        init {
            require(cellSize >= 1 && cols >= 1 && rows >= 1) { "grid must be positive" }
            require(t1Us > t0Us) { "time window must have positive length" }
        }

        private val bits = java.util.BitSet(cols * rows).also { set ->
            for (c in cells) if (c in 0 until cols * rows) set.set(c)
        }

        val cellCount: Int get() = bits.cardinality()

        fun contains(x: Int, y: Int): Boolean {
            val cx = x / cellSize
            val cy = y / cellSize
            if (cx >= cols || cy >= rows) return false
            return bits.get(cy * cols + cx)
        }

        override fun matches(x: Int, y: Int, polarity: Int, tRelUs: Long): Boolean =
            tRelUs >= t0Us && tRelUs < t1Us &&
                (this.polarity == null || this.polarity == polarity) &&
                contains(x, y)

        fun copy(
            id: Int = this.id,
            layerId: Int = this.layerId,
            cellSize: Int = this.cellSize,
            cols: Int = this.cols,
            rows: Int = this.rows,
            cells: IntArray = this.cells,
            t0Us: Long = this.t0Us,
            t1Us: Long = this.t1Us,
            polarity: Int? = this.polarity,
            enabled: Boolean = this.enabled
        ) = PixelSet(id, layerId, cellSize, cols, rows, cells, t0Us, t1Us, polarity, enabled)

        override fun withEnabled(enabled: Boolean): LayerRule = copy(enabled = enabled)
        override fun withLayer(layerId: Int): LayerRule = copy(layerId = layerId)
        override fun shiftedBy(deltaUs: Long): LayerRule = copy(t0Us = t0Us + deltaUs, t1Us = t1Us + deltaUs)

        override fun equals(other: Any?): Boolean =
            other is PixelSet && other.id == id && other.layerId == layerId && other.cellSize == cellSize &&
                other.cols == cols && other.rows == rows && other.cells.contentEquals(cells) &&
                other.t0Us == t0Us && other.t1Us == t1Us && other.polarity == polarity && other.enabled == enabled

        override fun hashCode(): Int {
            var h = id
            h = h * 31 + layerId
            h = h * 31 + cellSize
            h = h * 31 + cells.contentHashCode()
            h = h * 31 + t0Us.hashCode()
            h = h * 31 + t1Us.hashCode()
            return h
        }

        override fun toString(): String =
            "PixelSet(id=$id, layer=$layerId, cell=$cellSize, cells=${cells.size}, t=[$t0Us, $t1Us), enabled=$enabled)"
    }

    /**
     * One keyframe of a [Track]: the box at [tUs], optionally with the object's shape inside it
     * ([mask], exactly the box's size). A keyframe without a mask is the whole box.
     */
    data class Key(
        val tUs: Long,
        val x0: Int,
        val y0: Int,
        val x1: Int,
        val y1: Int,
        val mask: PixelMask? = null
    ) {
        init {
            require(x1 > x0 && y1 > y0) { "keyframe box must have positive size" }
            require(mask == null || (mask.width == x1 - x0 && mask.height == y1 - y0)) { "mask must be the box's size" }
        }
    }

    /**
     * A box moving through time: a tube in space-time. Between keyframes the four edges are
     * interpolated linearly in integer arithmetic (floor division), so a PC re-implementation
     * reproduces membership exactly; before the first keyframe its box holds for [leadUs], after
     * the last the box holds for [holdUs]. A keyframe may carry a [PixelMask]: the tube's
     * cross-section is then that shape resampled onto the interpolated box (nearest neighbour,
     * `mx = (x - x0) * maskWidth / boxWidth`), so a translating object keeps its pixels exactly
     * and a growing one is stretched. Between two keyframes the shape of the nearer one is used,
     * ties going to the later; the keyframes' times are therefore best placed at the middle of
     * the window each shape was measured over.
     */
    data class Track(
        override val id: Int,
        override val layerId: Int,
        val keys: List<Key>,
        val holdUs: Long,
        override val enabled: Boolean = true,
        val leadUs: Long = 0L
    ) : LayerRule() {
        init {
            require(keys.isNotEmpty()) { "track needs at least one keyframe" }
            require(holdUs > 0L) { "hold must be positive" }
            require(leadUs >= 0L) { "lead must not be negative" }
            for (i in 1 until keys.size) require(keys[i].tUs > keys[i - 1].tUs) { "keyframes must be strictly increasing in time" }
        }

        // Fields, not getters: matches() reads both for every event the assigner shortlists the track for (2026-12-11).
        override val t0Us: Long = keys.first().tUs - leadUs
        override val t1Us: Long = keys.last().tUs + holdUs

        /** True when any keyframe carries a shape. */
        val hasMasks: Boolean get() = keys.any { it.mask != null }

        private val times = LongArray(keys.size) { keys[it].tUs }

        // The union of the keyframes' boxes. An interpolated edge lies between its two keyframes' edges (floor division
        // of (b - a) * num by den with 0 <= num < den stays within [min(a, b), max(a, b)]), and the lead and hold use a
        // keyframe's box, so an event outside this union matches nowhere along the track: matches() turns most events
        // away with four comparisons instead of a binary search and the interpolation.
        private val unionX0 = keys.minOf { it.x0 }
        private val unionY0 = keys.minOf { it.y0 }
        private val unionX1 = keys.maxOf { it.x1 }
        private val unionY1 = keys.maxOf { it.y1 }

        /** Index of the last keyframe at or before [tRelUs] (0 before the first); caller guarantees the span. */
        private fun segmentAt(tRelUs: Long): Int {
            var lo = 0
            var hi = times.size - 1
            while (lo < hi) {
                val mid = (lo + hi + 1) ushr 1
                if (times[mid] <= tRelUs) lo = mid else hi = mid - 1
            }
            return lo
        }

        private fun lerp(a: Int, b: Int, num: Long, den: Long): Long =
            a + Math.floorDiv((b - a).toLong() * num, den)

        /** Box edges at [tRelUs] into [out] as (x0, y0, x1, y1); false outside the span. */
        fun boxAt(tRelUs: Long, out: IntArray): Boolean {
            if (tRelUs < t0Us || tRelUs >= t1Us) return false
            val i = segmentAt(tRelUs)
            val a = keys[i]
            if (i == keys.size - 1 || tRelUs < a.tUs) {
                out[0] = a.x0; out[1] = a.y0; out[2] = a.x1; out[3] = a.y1
                return true
            }
            val b = keys[i + 1]
            val num = tRelUs - a.tUs
            val den = b.tUs - a.tUs
            out[0] = lerp(a.x0, b.x0, num, den).toInt()
            out[1] = lerp(a.y0, b.y0, num, den).toInt()
            out[2] = lerp(a.x1, b.x1, num, den).toInt()
            out[3] = lerp(a.y1, b.y1, num, den).toInt()
            return true
        }

        /** The keyframe whose shape applies at [tRelUs]: the nearer of the segment's two, ties to the later. */
        fun keyAt(tRelUs: Long): Key? {
            if (tRelUs < t0Us || tRelUs >= t1Us) return null
            val i = segmentAt(tRelUs)
            val a = keys[i]
            if (i == keys.size - 1 || tRelUs < a.tUs) return a
            val b = keys[i + 1]
            return if (tRelUs - a.tUs >= b.tUs - tRelUs) b else a
        }

        /** The shape drawn onto [boxAt]'s box at [tRelUs], or null when that keyframe is a plain box. */
        fun maskAt(tRelUs: Long): PixelMask? = keyAt(tRelUs)?.mask

        override fun matches(x: Int, y: Int, polarity: Int, tRelUs: Long): Boolean {
            if (tRelUs < t0Us || tRelUs >= t1Us) return false
            if (x < unionX0 || x >= unionX1 || y < unionY0 || y >= unionY1) return false
            val i = segmentAt(tRelUs)
            val a = keys[i]
            if (i == keys.size - 1 || tRelUs < a.tUs) {
                if (x < a.x0 || x >= a.x1 || y < a.y0 || y >= a.y1) return false
                val m = a.mask ?: return true
                return m[x - a.x0, y - a.y0]
            }
            val b = keys[i + 1]
            val num = tRelUs - a.tUs
            val den = b.tUs - a.tUs
            val x0 = lerp(a.x0, b.x0, num, den)
            val x1 = lerp(a.x1, b.x1, num, den)
            if (x < x0 || x >= x1) return false
            val y0 = lerp(a.y0, b.y0, num, den)
            val y1 = lerp(a.y1, b.y1, num, den)
            if (y < y0 || y >= y1) return false
            val m = (if (num >= den - num) b else a).mask ?: return true
            // Non-negative operands, so plain division is the floor division the PC uses.
            return m[((x - x0) * m.width / (x1 - x0)).toInt(), ((y - y0) * m.height / (y1 - y0)).toInt()]
        }

        override fun withEnabled(enabled: Boolean): LayerRule = copy(enabled = enabled)
        override fun withLayer(layerId: Int): LayerRule = copy(layerId = layerId)
        override fun shiftedBy(deltaUs: Long): LayerRule =
            copy(keys = keys.map { it.copy(tUs = it.tUs + deltaUs) })
    }

    /**
     * Events the MLPF denoiser rejects. The verdict depends on the events before each one (the
     * 7×7 timestamp/polarity surface of [MlpfEventDenoiser]), so unlike the rules above it cannot
     * be answered from the event alone: [matches] always says no, and a [LayerAssigner], which
     * carries the surface along the stream, is what evaluates it. The surface is parameter-free;
     * only [thresholdLogit128] (the model's logit in 1/128, 0 = sigmoid 0.5, higher removes
     * more) and the time window belong to the rule, so several noise rules share one surface.
     * [t1Us] = `Long.MAX_VALUE` means "to the end".
     */
    data class Noise(
        override val id: Int,
        override val layerId: Int,
        val thresholdLogit128: Int = 0,
        override val t0Us: Long = 0L,
        override val t1Us: Long = Long.MAX_VALUE,
        override val enabled: Boolean = true,
        /** [MODEL] (the MLPF verdict) or [BAF] (neighbourhood support read from the same surface). */
        val model: String = MODEL,
        /** BAF: neighbourhood radius in pixels (1 = 3×3, 2 = 5×5, 3 = 7×7), the centre excluded. */
        val radius: Int = 1,
        /** BAF: a neighbour supports the event when it fired at most this many surface ticks (2^10 µs) earlier; ≤ 64, the surface's memory. */
        val dtTicks: Int = 8,
        /** BAF: an event is noise when fewer neighbours than this support it. */
        val minSupport: Int = 1
    ) : LayerRule() {
        init {
            require(t1Us > t0Us) { "time window must have positive length" }
            require(model == MODEL || model == BAF) { "unknown noise model" }
            require(radius in 1..3 && dtTicks in 0..64 && minSupport >= 1) { "BAF parameters out of range" }
        }

        /** True for the background-activity filter, false for the MLPF verdict. */
        val isBaf: Boolean get() = model == BAF

        override val stateful: Boolean get() = true
        override fun matches(x: Int, y: Int, polarity: Int, tRelUs: Long): Boolean = false
        override fun withEnabled(enabled: Boolean): LayerRule = copy(enabled = enabled)
        override fun withLayer(layerId: Int): LayerRule = copy(layerId = layerId)
        override fun shiftedBy(deltaUs: Long): LayerRule = copy(
            t0Us = t0Us + deltaUs,
            t1Us = if (t1Us == Long.MAX_VALUE) t1Us else t1Us + deltaUs
        )

        companion object {
            /** The MLPF verdict ([MlpfEventDenoiser]); a sidecar naming an unknown model is skipped on load. */
            const val MODEL = "mlpf_7x7_q4"
            /**
             * The background-activity filter (Delbrück 2008) on the same 7×7 surface: an event is noise
             * when fewer than [minSupport] of its neighbours within [radius] fired in the last [dtTicks]
             * ticks of 1,024 µs. About an order of magnitude cheaper than the MLPF per event.
             */
            const val BAF = "baf"
        }
    }

    /**
     * Events explained by one image-plane motion per window: the camera's (a background layer)
     * or an object's. Per window of [windowUs] from [t0Us] the rule stores a velocity ([vxFp],
     * [vyFp]: px/µs as fixed point with [fpBits] fractional bits) or no motion at all ([present]
     * false), warps every event of the window to the window midpoint in integer arithmetic,
     * `x' = x − ((vx · (t − tmid)) shr fpBits)` (arithmetic shift = floor division, the PC's
     * `>>`), counts the warped events per pixel (the image of warped events, IWE) and matches an
     * event when the count at its own warped pixel reaches [threshold] — or the window's own
     * entry of [thresholds], which a supplier sets from the window's density ([Test.SUPPORT]);
     * [Test.GAIN] also demands that count to be at least [gainX100]/100 times the count under
     * zero velocity, i.e. that the motion sharpens the event; [Test.CONTRAST] instead demands it to be
     * at least [contrastX100]/100 times the mean count of the (2·[contrastRadius]+1)² box around the
     * warped pixel (clipped at the sensor edge), so thin scene structure passes and a moving object's
     * filled blur does not. Events warped off the sensor have support 0. The verdict needs the whole window, events after e included, so like [Noise] it
     * is answered only by a [LayerAssigner], which buffers a window and emits it once complete.
     * Design: EVENT_STREAM_EDITING_RESEARCH.md §9.4; PC reference: tools/evt3_layers.py
     * (`motion_field_support`, `motion_field_matches`).
     *
     * With a velocity grid ([gridCols] × [gridRows] cells of [cellPx] raw pixels, model
     * `translation_grid`, 2026-11-14) every window holds one velocity per cell instead of one for the
     * whole sensor: [vxFp] / [vyFp] are window-major (`w · cells + cy · gridCols + cx`), an event takes
     * the velocity of the cell of its raw pixel (`cx = min(x / cellPx, gridCols − 1)`, rows likewise)
     * and is warped with the same integer formula into the same counts image. That is the camera field
     * of MOTION_FIELD_V2_DESIGN.md §3.5 (`ego_field`): rotation plus depth parallax, piecewise constant
     * per cell, with the supplier (tools/ego_field_supplier.py) fitting each cell's velocity.
     */
    class MotionField(
        override val id: Int,
        override val layerId: Int,
        val windowUs: Long,
        override val t0Us: Long,
        val vxFp: LongArray,
        val vyFp: LongArray,
        val present: BooleanArray,
        val test: Test = Test.SUPPORT,
        val threshold: Int = 2,
        val gainX100: Int = 100,
        val fpBits: Int = DEFAULT_FP_BITS,
        val polarityAware: Boolean = false,
        val source: String? = null,
        val badge: String? = null,
        override val enabled: Boolean = true,
        /** Per-window thresholds (−1 = use [threshold]); null when the rule has one threshold for all windows. */
        val thresholds: IntArray? = null,
        /** [Test.CONTRAST]: half-size of the neighbourhood box, in pixels. */
        val contrastRadius: Int = 4,
        /** [Test.CONTRAST]: the support must reach this/100 times the box's mean count. */
        val contrastX100: Int = 150,
        /** Velocity grid columns (0 = one velocity per window, model `translation2`). */
        val gridCols: Int = 0,
        /** Velocity grid rows (0 with [gridCols]). */
        val gridRows: Int = 0,
        /** Side of a grid cell in raw pixels (0 with [gridCols]). */
        val cellPx: Int = 0
    ) : LayerRule() {
        enum class Test(val json: String) {
            SUPPORT("iwe_support"), GAIN("iwe_gain"), CONTRAST("iwe_contrast");

            companion object {
                fun fromJson(name: String): Test? = values().firstOrNull { it.json == name }
            }
        }

        /** Velocities per window: 1, or the grid's cell count. */
        val cells: Int get() = if (gridCols > 0) gridCols * gridRows else 1

        /** True for a velocity grid (model `translation_grid`). */
        val isGrid: Boolean get() = gridCols > 0

        init {
            require(windowUs > 0L) { "window must be positive" }
            require((gridCols == 0 && gridRows == 0 && cellPx == 0) || (gridCols > 0 && gridRows > 0 && cellPx > 0)) { "grid needs columns, rows and a cell size" }
            require(vxFp.size == vyFp.size && vxFp.size == present.size * cells) { "one velocity per window (and cell)" }
            require(fpBits in 0..40) { "fixed-point bits out of range" }
            require(thresholds == null || thresholds.size == present.size) { "one threshold per window" }
            require(contrastRadius in 1..32 && contrastX100 >= 0) { "contrast parameters out of range" }
        }

        /** The threshold window [w] is judged against. */
        fun thresholdAt(w: Int): Int {
            val t = thresholds ?: return threshold
            val v = t[w]
            return if (v < 0) threshold else v
        }

        /** Number of windows the rule covers. */
        val windows: Int get() = present.size
        override val t1Us: Long get() = t0Us + windows.toLong() * windowUs
        override val stateful: Boolean get() = true
        override fun matches(x: Int, y: Int, polarity: Int, tRelUs: Long): Boolean = false

        /** The rule's window holding [tRelUs], or −1 outside its span. */
        fun windowOf(tRelUs: Long): Int {
            if (tRelUs < t0Us) return -1
            val w = (tRelUs - t0Us) / windowUs
            return if (w >= windows) -1 else w.toInt()
        }

        /** Midpoint of window [w], µs relative to the base. */
        fun midOf(w: Int): Long = t0Us + w * windowUs + windowUs / 2

        /** Index into [vxFp] / [vyFp] of the velocity that moves raw pixel ([x], [y]) in window [w]. */
        fun velIndex(x: Int, y: Int, w: Int): Int {
            if (gridCols == 0) return w
            val cx = minOf(x / cellPx, gridCols - 1)
            val cy = minOf(y / cellPx, gridRows - 1)
            return w * cells + cy * gridCols + cx
        }

        /** Warped x of an event at [x] with [dtUs] = t − tmid, velocity [k] = [velIndex]; may fall off the sensor. */
        fun warpX(x: Int, dtUs: Long, k: Int): Long = x.toLong() - ((vxFp[k] * dtUs) shr fpBits)
        fun warpY(y: Int, dtUs: Long, k: Int): Long = y.toLong() - ((vyFp[k] * dtUs) shr fpBits)

        fun copy(
            id: Int = this.id,
            layerId: Int = this.layerId,
            windowUs: Long = this.windowUs,
            t0Us: Long = this.t0Us,
            vxFp: LongArray = this.vxFp,
            vyFp: LongArray = this.vyFp,
            present: BooleanArray = this.present,
            test: Test = this.test,
            threshold: Int = this.threshold,
            gainX100: Int = this.gainX100,
            fpBits: Int = this.fpBits,
            polarityAware: Boolean = this.polarityAware,
            source: String? = this.source,
            badge: String? = this.badge,
            enabled: Boolean = this.enabled,
            thresholds: IntArray? = this.thresholds,
            contrastRadius: Int = this.contrastRadius,
            contrastX100: Int = this.contrastX100,
            gridCols: Int = this.gridCols,
            gridRows: Int = this.gridRows,
            cellPx: Int = this.cellPx
        ) = MotionField(id, layerId, windowUs, t0Us, vxFp, vyFp, present, test, threshold, gainX100, fpBits, polarityAware, source, badge, enabled, thresholds, contrastRadius, contrastX100, gridCols, gridRows, cellPx)

        override fun withEnabled(enabled: Boolean): LayerRule = copy(enabled = enabled)
        override fun withLayer(layerId: Int): LayerRule = copy(layerId = layerId)
        override fun shiftedBy(deltaUs: Long): LayerRule = copy(t0Us = t0Us + deltaUs)

        override fun equals(other: Any?): Boolean =
            other is MotionField && other.id == id && other.layerId == layerId && other.windowUs == windowUs &&
                other.t0Us == t0Us && other.vxFp.contentEquals(vxFp) && other.vyFp.contentEquals(vyFp) &&
                other.present.contentEquals(present) && other.test == test && other.threshold == threshold &&
                other.gainX100 == gainX100 && other.fpBits == fpBits && other.polarityAware == polarityAware &&
                other.source == source && other.badge == badge && other.enabled == enabled &&
                other.contrastRadius == contrastRadius && other.contrastX100 == contrastX100 &&
                other.gridCols == gridCols && other.gridRows == gridRows && other.cellPx == cellPx &&
                ((other.thresholds == null && thresholds == null) || (other.thresholds != null && thresholds != null && other.thresholds.contentEquals(thresholds)))

        override fun hashCode(): Int {
            var h = id
            h = h * 31 + layerId
            h = h * 31 + windowUs.hashCode()
            h = h * 31 + t0Us.hashCode()
            h = h * 31 + vxFp.contentHashCode()
            h = h * 31 + vyFp.contentHashCode()
            h = h * 31 + test.hashCode()
            h = h * 31 + threshold
            h = h * 31 + gridCols
            return h
        }

        override fun toString(): String =
            "MotionField(id=$id, layer=$layerId, windows=$windows×$windowUs, t0=$t0Us, test=${test.json}, threshold=$threshold, " +
                (if (isGrid) "grid=${gridCols}×$gridRows@$cellPx, " else "") + "enabled=$enabled)"

        companion object {
            /** One velocity per window; a sidecar naming an unknown model is skipped on load. */
            const val MODEL = "translation2"
            /** One velocity per grid cell per window (the camera field, 2026-11-14). */
            const val MODEL_GRID = "translation_grid"
            const val DEFAULT_FP_BITS = 24

            /**
             * Builds the per-window arrays from nullable velocity lists, null meaning no motion in that
             * window: `[vx, vy]` without a grid, `[vx0, vy0, vx1, vy1, …]` (cells row-major) with one.
             */
            fun of(
                id: Int,
                layerId: Int,
                windowUs: Long,
                t0Us: Long,
                params: List<LongArray?>,
                test: Test = Test.SUPPORT,
                threshold: Int = 2,
                gainX100: Int = 100,
                fpBits: Int = DEFAULT_FP_BITS,
                polarityAware: Boolean = false,
                source: String? = null,
                badge: String? = null,
                enabled: Boolean = true,
                thresholds: IntArray? = null,
                contrastRadius: Int = 4,
                contrastX100: Int = 150,
                gridCols: Int = 0,
                gridRows: Int = 0,
                cellPx: Int = 0
            ): MotionField {
                val n = params.size
                val cells = if (gridCols > 0) gridCols * gridRows else 1
                val vx = LongArray(n * cells)
                val vy = LongArray(n * cells)
                val present = BooleanArray(n)
                for (i in 0 until n) {
                    val p = params[i] ?: continue
                    require(p.size == 2 * cells) { if (cells == 1) "a window's motion is [vx, vy]" else "a window's motion is one [vx, vy] per cell" }
                    for (c in 0 until cells) {
                        vx[i * cells + c] = p[2 * c]
                        vy[i * cells + c] = p[2 * c + 1]
                    }
                    present[i] = true
                }
                return MotionField(id, layerId, windowUs, t0Us, vx, vy, present, test, threshold, gainX100, fpBits, polarityAware, source, badge, enabled, thresholds, contrastRadius, contrastX100, gridCols, gridRows, cellPx)
            }

            /** Fixed-point velocity from px/s. */
            fun fixedPoint(pxPerSecond: Double, fpBits: Int = DEFAULT_FP_BITS): Long =
                Math.round(pxPerSecond * 1e-6 * (1L shl fpBits).toDouble())
        }
    }
}

/** Running counters for one replay segment; reset by the engine on every seek. */
class LayerFilterStats {
    @Volatile var input: Long = 0L
    @Volatile var kept: Long = 0L
    val removed: Long get() = input - kept
    fun reset() { input = 0L; kept = 0L }
}

class LayerSet(
    val baseEventTsUs: Long,
    val layers: List<EventLayer> = emptyList(),
    val rules: List<LayerRule> = emptyList(),
    val baseVisible: Boolean = true
) {
    private val enabledRules: Array<LayerRule> = rules.filter { it.enabled }.toTypedArray()
    private val visibleById: HashMap<Int, Boolean> = HashMap<Int, Boolean>().also { map ->
        for (layer in layers) map[layer.id] = layer.visible
    }
    /**
     * [visibleById] as a table for ids 1..the largest layer id (2026-12-11): the compaction asks once per event, and the
     * boxed map lookup was a measurable share of playback. Other ids still go through the map.
     */
    private val visibleTable: BooleanArray = run {
        val maxId = layers.maxOfOrNull { it.id } ?: 0
        if (maxId < 1 || maxId > MAX_TABLE_ID) BooleanArray(0) else BooleanArray(maxId + 1) { id -> visibleById[id] ?: true }
    }
    private val minRuleT: Long = enabledRules.minOfOrNull { it.t0Us } ?: Long.MAX_VALUE
    private val maxRuleT: Long = enabledRules.maxOfOrNull { it.t1Us } ?: Long.MIN_VALUE

    /** True when replaying through this set changes nothing, so the filter can be skipped. */
    val isIdentity: Boolean = baseVisible && enabledRules.all { isLayerVisible(it.layerId) }

    /** True when an enabled rule needs a [LayerAssigner]; [filterInPlace] refuses such a set. */
    val isStateful: Boolean = enabledRules.any { it.stateful }

    fun layer(id: Int): EventLayer? = layers.firstOrNull { it.id == id }

    fun isLayerVisible(id: Int): Boolean = when {
        id == 0 -> baseVisible
        id > 0 && id < visibleTable.size -> visibleTable[id]
        else -> visibleById[id] ?: true
    }

    /**
     * Last enabled matching rule wins, so a later, smaller selection refines an earlier one.
     * Stateless view: a [LayerRule.Noise] never matches here (a spatial question has no answer
     * for a per-event verdict); the stream's assignment comes from [LayerAssigner].
     */
    fun layerOf(x: Int, y: Int, polarity: Int, tRelUs: Long): Int {
        var id = 0
        for (rule in enabledRules) {
            if (rule.matches(x, y, polarity, tRelUs)) id = rule.layerId
        }
        return id
    }

    /**
     * Streaming predicate: compacts `[offset, offset + count)` in place and returns how many
     * events survive. Arrays keep the decoder packing `(x shl 11) or (y shl 1) or polarity`.
     */
    fun filterInPlace(
        xyp: IntArray,
        ts: IntArray,
        offset: Int,
        count: Int,
        stats: LayerFilterStats? = null
    ): Int {
        if (count <= 0) return 0
        require(!isStateful) { "a set with a stateful rule is evaluated by LayerAssigner, not filterInPlace" }
        if (stats != null) stats.input += count
        if (isIdentity) {
            if (stats != null) stats.kept += count
            return count
        }
        val base = baseEventTsUs
        val end = offset + count
        // Exact time span of the slice (events may be slightly out of order).
        var tMin = ts[offset]
        var tMax = ts[offset]
        for (i in offset + 1 until end) {
            val t = ts[i]
            if (t < tMin) tMin = t
            if (t > tMax) tMax = t
        }
        val tFirst = tMin.toLong() - base
        val tLast = tMax.toLong() - base
        if (baseVisible && (tLast < minRuleT || tFirst >= maxRuleT)) {
            if (stats != null) stats.kept += count
            return count
        }
        // Only rules whose window touches this slice are consulted per event; a slice is a
        // millisecond or so, so with many tracks this is a short list.
        val active = arrayOfNulls<LayerRule>(enabledRules.size)
        var activeCount = 0
        for (rule in enabledRules) {
            if (rule.t1Us > tFirst && rule.t0Us <= tLast) active[activeCount++] = rule
        }
        var write = offset
        for (i in offset until end) {
            val packed = xyp[i]
            val x = packed ushr 11
            // y occupies bits 1..10 (720 rows); bit 11 already belongs to x, so mask 10 bits.
            val y = (packed ushr 1) and 0x3FF
            val p = packed and 1
            val tRel = ts[i].toLong() - base
            var id = 0
            for (k in 0 until activeCount) {
                val rule = active[k]!!
                if (rule.matches(x, y, p, tRel)) id = rule.layerId
            }
            if (isLayerVisible(id)) {
                if (write != i) {
                    xyp[write] = packed
                    ts[write] = ts[i]
                }
                write++
            }
        }
        val kept = write - offset
        if (stats != null) stats.kept += kept
        return kept
    }

    // ── Builders (each returns a new immutable set) ───────────────────────────────

    fun nextLayerId(): Int = (layers.maxOfOrNull { it.id } ?: 0) + 1
    fun nextRuleId(): Int = (rules.maxOfOrNull { it.id } ?: 0) + 1

    fun withLayer(layer: EventLayer): LayerSet =
        copy(layers = layers.filter { it.id != layer.id } + layer)

    fun withRule(rule: LayerRule): LayerSet =
        copy(rules = rules.filter { it.id != rule.id } + rule)

    /** [rule] at the lowest priority, below every existing rule: a background that the others carve. */
    fun withRuleFirst(rule: LayerRule): LayerSet =
        copy(rules = listOf(rule) + rules.filter { it.id != rule.id })

    fun withLayerVisible(id: Int, visible: Boolean): LayerSet =
        copy(layers = layers.map { if (it.id == id) it.copy(visible = visible) else it })

    fun withLayerRenamed(id: Int, name: String): LayerSet =
        copy(layers = layers.map { if (it.id == id) it.copy(name = name) else it })

    fun withBaseVisible(visible: Boolean): LayerSet = copy(baseVisible = visible)

    /** Shows only [id]: every other layer and the base are hidden. */
    fun solo(id: Int): LayerSet =
        copy(layers = layers.map { it.copy(visible = it.id == id) }, baseVisible = false)

    fun showAll(): LayerSet =
        copy(layers = layers.map { it.copy(visible = true) }, baseVisible = true)

    fun withoutLayer(id: Int): LayerSet =
        copy(layers = layers.filter { it.id != id }, rules = rules.filter { it.layerId != id })

    fun withoutRule(id: Int): LayerSet = copy(rules = rules.filter { it.id != id })

    /** [rule] in place of the rule with its id, at that rule's priority (unlike [withRule], which puts it on top). */
    fun withRuleReplaced(rule: LayerRule): LayerSet =
        copy(rules = rules.map { if (it.id == rule.id) rule else it })

    fun withRuleEnabled(id: Int, enabled: Boolean): LayerSet =
        copy(rules = rules.map { if (it.id == id) it.withEnabled(enabled) else it })

    fun rulesForLayer(id: Int): List<LayerRule> = rules.filter { it.layerId == id }

    /** Re-expresses every rule relative to [newBaseUs]; a sidecar written against another base stays exact. */
    fun rebased(newBaseUs: Long): LayerSet {
        if (newBaseUs == baseEventTsUs) return this
        val delta = baseEventTsUs - newBaseUs
        return LayerSet(newBaseUs, layers, rules.map { it.shiftedBy(delta) }, baseVisible)
    }

    fun rulesActiveAt(tRelUs: Long): List<LayerRule> = rules.filter { it.enabled && it.activeAt(tRelUs) }

    /** Layers produced by [AutoLayerAnalyzer]; a re-run replaces them, hand-made layers stay. */
    fun autoLayers(): List<EventLayer> = layers.filter { it.kind != LayerKind.MANUAL }

    /**
     * Adds an analysis result with fresh ids. Earlier automatic layers (and their rules) are
     * dropped first, so running the analysis twice does not pile up duplicates.
     */
    fun withAutoLayers(result: AutoLayerAnalyzer.Result): LayerSet {
        var set = this
        for (layer in autoLayers()) set = set.withoutLayer(layer.id)
        var nextLayer = set.nextLayerId()
        var nextRule = set.nextRuleId()
        val idMap = HashMap<Int, Int>()
        for (layer in result.layers) {
            val id = nextLayer++
            idMap[layer.id] = id
            set = set.withLayer(layer.copy(id = id, colorArgb = paletteColor(id)))
        }
        for (rule in result.rules) {
            val layerId = idMap[rule.layerId] ?: continue
            set = set.withRule(rule.withLayer(layerId).let { r ->
                when (r) {
                    is LayerRule.BoxTime -> r.copy(id = nextRule++)
                    is LayerRule.PixelSet -> r.copy(id = nextRule++)
                    is LayerRule.Track -> r.copy(id = nextRule++)
                    is LayerRule.Noise -> r.copy(id = nextRule++)
                    is LayerRule.MotionField -> r.copy(id = nextRule++)
                }
            })
        }
        return set
    }

    private fun copy(
        layers: List<EventLayer> = this.layers,
        rules: List<LayerRule> = this.rules,
        baseVisible: Boolean = this.baseVisible
    ) = LayerSet(baseEventTsUs, layers, rules, baseVisible)

    // ── Sidecar ───────────────────────────────────────────────────────────────────

    fun toJson(): String = buildString {
        append("{\n")
        append("  \"version\": ").append(SIDECAR_VERSION).append(",\n")
        append("  \"base_event_ts_us\": ").append(baseEventTsUs).append(",\n")
        append("  \"base_visible\": ").append(baseVisible).append(",\n")
        append("  \"layers\": [")
        layers.forEachIndexed { i, layer ->
            if (i > 0) append(',')
            append("\n    {\"id\": ").append(layer.id)
            append(", \"name\": ").append(MiniJson.quote(layer.name))
            append(", \"color\": ").append(MiniJson.quote(String.format("#%08X", layer.colorArgb)))
            append(", \"visible\": ").append(layer.visible)
            append(", \"kind\": ").append(MiniJson.quote(layer.kind.name)).append('}')
        }
        if (layers.isNotEmpty()) append("\n  ")
        append("],\n")
        append("  \"rules\": [")
        rules.forEachIndexed { i, rule ->
            if (i > 0) append(',')
            append("\n    ")
            when (rule) {
                is LayerRule.BoxTime -> {
                    append("{\"type\": \"box_time\", \"id\": ").append(rule.id)
                    append(", \"layer\": ").append(rule.layerId)
                    append(", \"x0\": ").append(rule.x0).append(", \"y0\": ").append(rule.y0)
                    append(", \"x1\": ").append(rule.x1).append(", \"y1\": ").append(rule.y1)
                    append(", \"t0_us\": ").append(rule.t0Us).append(", \"t1_us\": ").append(rule.t1Us)
                    append(", \"polarity\": ").append(rule.polarity?.toString() ?: "null")
                    append(", \"enabled\": ").append(rule.enabled).append('}')
                }
                is LayerRule.PixelSet -> {
                    append("{\"type\": \"pixel_set\", \"id\": ").append(rule.id)
                    append(", \"layer\": ").append(rule.layerId)
                    append(", \"cell\": ").append(rule.cellSize)
                    append(", \"cols\": ").append(rule.cols).append(", \"rows\": ").append(rule.rows)
                    append(", \"t0_us\": ").append(rule.t0Us).append(", \"t1_us\": ").append(rule.t1Us)
                    append(", \"polarity\": ").append(rule.polarity?.toString() ?: "null")
                    append(", \"enabled\": ").append(rule.enabled)
                    append(", \"cells\": [")
                    rule.cells.forEachIndexed { k, c -> if (k > 0) append(','); append(c) }
                    append("]}")
                }
                is LayerRule.Track -> {
                    append("{\"type\": \"track\", \"id\": ").append(rule.id)
                    append(", \"layer\": ").append(rule.layerId)
                    append(", \"hold_us\": ").append(rule.holdUs)
                    append(", \"lead_us\": ").append(rule.leadUs)
                    append(", \"enabled\": ").append(rule.enabled)
                    append(", \"keys\": [")
                    rule.keys.forEachIndexed { k, key ->
                        if (k > 0) append(',')
                        append('[').append(key.tUs).append(',').append(key.x0).append(',').append(key.y0)
                            .append(',').append(key.x1).append(',').append(key.y1)
                        val mask = key.mask
                        if (mask != null) {
                            // Sixth element: the shape's run lengths (clear, set, clear, …) over the box.
                            append(",[")
                            mask.toRuns().forEachIndexed { r, run -> if (r > 0) append(','); append(run) }
                            append(']')
                        }
                        append(']')
                    }
                    append("]}")
                }
                is LayerRule.Noise -> {
                    append("{\"type\": \"noise\", \"id\": ").append(rule.id)
                    append(", \"layer\": ").append(rule.layerId)
                    append(", \"model\": ").append(MiniJson.quote(rule.model))
                    append(", \"threshold_logit128\": ").append(rule.thresholdLogit128)
                    if (rule.isBaf) {
                        append(", \"radius\": ").append(rule.radius)
                        append(", \"dt_ticks\": ").append(rule.dtTicks)
                        append(", \"min_support\": ").append(rule.minSupport)
                    }
                    append(", \"t0_us\": ").append(rule.t0Us)
                    append(", \"t1_us\": ").append(if (rule.t1Us == Long.MAX_VALUE) "null" else rule.t1Us.toString())
                    append(", \"enabled\": ").append(rule.enabled).append('}')
                }
                is LayerRule.MotionField -> {
                    append("{\"type\": \"motion_field\", \"id\": ").append(rule.id)
                    append(", \"layer\": ").append(rule.layerId)
                    append(", \"model\": ").append(MiniJson.quote(if (rule.isGrid) LayerRule.MotionField.MODEL_GRID else LayerRule.MotionField.MODEL))
                    if (rule.isGrid) {
                        append(", \"grid\": [").append(rule.gridCols).append(", ").append(rule.gridRows).append(']')
                        append(", \"cell_px\": ").append(rule.cellPx)
                    }
                    append(", \"window_us\": ").append(rule.windowUs)
                    append(", \"t0_us\": ").append(rule.t0Us)
                    append(", \"fp_bits\": ").append(rule.fpBits)
                    append(", \"test\": ").append(MiniJson.quote(rule.test.json))
                    append(", \"threshold\": ").append(rule.threshold)
                    append(", \"gain_x100\": ").append(rule.gainX100)
                    if (rule.test == LayerRule.MotionField.Test.CONTRAST) {
                        append(", \"contrast_radius\": ").append(rule.contrastRadius)
                        append(", \"contrast_x100\": ").append(rule.contrastX100)
                    }
                    append(", \"polarity_aware\": ").append(rule.polarityAware)
                    rule.source?.let { append(", \"source\": ").append(MiniJson.quote(it)) }
                    rule.badge?.let { append(", \"badge\": ").append(MiniJson.quote(it)) }
                    append(", \"enabled\": ").append(rule.enabled)
                    rule.thresholds?.let { th ->
                        append(", \"thresholds\": [")
                        for (w in th.indices) {
                            if (w > 0) append(',')
                            if (th[w] < 0) append("null") else append(th[w])
                        }
                        append(']')
                    }
                    append(", \"params\": [")
                    val cells = rule.cells
                    for (w in 0 until rule.windows) {
                        if (w > 0) append(',')
                        if (!rule.present[w]) {
                            append("null")
                            continue
                        }
                        append('[')
                        for (c in 0 until cells) {
                            if (c > 0) append(',')
                            append(rule.vxFp[w * cells + c]).append(',').append(rule.vyFp[w * cells + c])
                        }
                        append(']')
                    }
                    append("]}")
                }
            }
        }
        if (rules.isNotEmpty()) append("\n  ")
        append("]\n}\n")
    }

    override fun equals(other: Any?): Boolean =
        other is LayerSet && other.baseEventTsUs == baseEventTsUs &&
            other.layers == layers && other.rules == rules && other.baseVisible == baseVisible

    override fun hashCode(): Int =
        ((baseEventTsUs.hashCode() * 31 + layers.hashCode()) * 31 + rules.hashCode()) * 31 +
            baseVisible.hashCode()

    companion object {
        const val SIDECAR_VERSION = 1
        const val SIDECAR_NAME = "layers.json"
        /** Layer ids up to this have their visibility in a table ([isLayerVisible]); larger ones are looked up. */
        private const val MAX_TABLE_ID = 4096

        /** Distinct, readable on the dark accumulation background. */
        val PALETTE = intArrayOf(
            0xFFFFD166.toInt(), // amber
            0xFFFF5C70.toInt(), // red
            0xFF38E69A.toInt(), // green
            0xFFC77DFF.toInt(), // violet
            0xFFFF9F43.toInt(), // orange
            0xFF2ADDF5.toInt(), // cyan
            0xFFF78FB3.toInt(), // pink
            0xFF56E3CA.toInt()  // teal
        )

        fun paletteColor(layerId: Int): Int = PALETTE[((layerId - 1) % PALETTE.size + PALETTE.size) % PALETTE.size]

        fun fromJson(text: String): LayerSet {
            val root = MiniJson.obj(MiniJson.parse(text))
            val version = MiniJson.int(root["version"], 1)
            require(version <= SIDECAR_VERSION) { "layers sidecar version $version is newer than supported" }
            val base = MiniJson.long(root["base_event_ts_us"], 0L)
            val baseVisible = MiniJson.bool(root["base_visible"], true)
            val layers = MiniJson.list(root["layers"] ?: emptyList<Any?>()).map { raw ->
                val o = MiniJson.obj(raw)
                val id = MiniJson.int(o["id"], 0)
                EventLayer(
                    id = id,
                    name = MiniJson.string(o["name"], "层 $id"),
                    colorArgb = parseColor(MiniJson.string(o["color"], ""), paletteColor(id)),
                    visible = MiniJson.bool(o["visible"], true),
                    kind = runCatching { LayerKind.valueOf(MiniJson.string(o["kind"], "MANUAL")) }
                        .getOrDefault(LayerKind.MANUAL)
                )
            }
            val rules = MiniJson.list(root["rules"] ?: emptyList<Any?>()).mapNotNull { raw ->
                val o = MiniJson.obj(raw)
                when (MiniJson.string(o["type"], "")) {
                    "box_time" -> LayerRule.BoxTime(
                        id = MiniJson.int(o["id"], 0),
                        layerId = MiniJson.int(o["layer"], 0),
                        x0 = MiniJson.int(o["x0"], 0),
                        y0 = MiniJson.int(o["y0"], 0),
                        x1 = MiniJson.int(o["x1"], 1),
                        y1 = MiniJson.int(o["y1"], 1),
                        t0Us = MiniJson.long(o["t0_us"], 0L),
                        t1Us = MiniJson.long(o["t1_us"], 1L),
                        polarity = (o["polarity"] as? Long)?.toInt(),
                        enabled = MiniJson.bool(o["enabled"], true)
                    )
                    "pixel_set" -> runCatching {
                        LayerRule.PixelSet(
                            id = MiniJson.int(o["id"], 0),
                            layerId = MiniJson.int(o["layer"], 0),
                            cellSize = MiniJson.int(o["cell"], 1),
                            cols = MiniJson.int(o["cols"], 1),
                            rows = MiniJson.int(o["rows"], 1),
                            cells = MiniJson.list(o["cells"] ?: emptyList<Any?>()).map { MiniJson.int(it, -1) }.toIntArray(),
                            t0Us = MiniJson.long(o["t0_us"], 0L),
                            t1Us = MiniJson.long(o["t1_us"], 1L),
                            polarity = (o["polarity"] as? Long)?.toInt(),
                            enabled = MiniJson.bool(o["enabled"], true)
                        )
                    }.getOrNull()
                    "track" -> runCatching {
                        LayerRule.Track(
                            id = MiniJson.int(o["id"], 0),
                            layerId = MiniJson.int(o["layer"], 0),
                            keys = MiniJson.list(o["keys"] ?: emptyList<Any?>()).map { raw ->
                                val k = MiniJson.list(raw)
                                val x0 = MiniJson.int(k[1], 0)
                                val y0 = MiniJson.int(k[2], 0)
                                val x1 = MiniJson.int(k[3], 1)
                                val y1 = MiniJson.int(k[4], 1)
                                val runs = if (k.size > 5 && k[5] is List<*>) MiniJson.list(k[5]) else null
                                LayerRule.Key(
                                    MiniJson.long(k[0], 0L), x0, y0, x1, y1,
                                    mask = runs?.let { r ->
                                        PixelMask.fromRuns(x1 - x0, y1 - y0, IntArray(r.size) { MiniJson.int(r[it], -1) })
                                    }
                                )
                            },
                            holdUs = MiniJson.long(o["hold_us"], 40_000L),
                            enabled = MiniJson.bool(o["enabled"], true),
                            leadUs = MiniJson.long(o["lead_us"], 0L)
                        )
                    }.getOrNull()
                    "noise" -> runCatching {
                        val model = MiniJson.string(o["model"], "")
                        require(model == LayerRule.Noise.MODEL || model == LayerRule.Noise.BAF) { "unknown noise model" }
                        LayerRule.Noise(
                            id = MiniJson.int(o["id"], 0),
                            layerId = MiniJson.int(o["layer"], 0),
                            thresholdLogit128 = MiniJson.int(o["threshold_logit128"], 0),
                            t0Us = MiniJson.long(o["t0_us"], 0L),
                            t1Us = if (o["t1_us"] == null) Long.MAX_VALUE else MiniJson.long(o["t1_us"], Long.MAX_VALUE),
                            enabled = MiniJson.bool(o["enabled"], true),
                            model = model,
                            radius = MiniJson.int(o["radius"], 1),
                            dtTicks = MiniJson.int(o["dt_ticks"], 8),
                            minSupport = MiniJson.int(o["min_support"], 1)
                        )
                    }.getOrNull()
                    "motion_field" -> runCatching {
                        val model = MiniJson.string(o["model"], "")
                        require(model == LayerRule.MotionField.MODEL || model == LayerRule.MotionField.MODEL_GRID) { "unknown motion model" }
                        val test = requireNotNull(LayerRule.MotionField.Test.fromJson(MiniJson.string(o["test"], "iwe_support"))) { "unknown motion-field test" }
                        val grid = if (model == LayerRule.MotionField.MODEL_GRID) MiniJson.list(requireNotNull(o["grid"]) { "a grid model needs its grid" }) else null
                        val gridCols = grid?.let { MiniJson.int(it[0], 0) } ?: 0
                        val gridRows = grid?.let { MiniJson.int(it[1], 0) } ?: 0
                        val cellPx = if (grid != null) MiniJson.int(o["cell_px"], 0) else 0
                        LayerRule.MotionField.of(
                            id = MiniJson.int(o["id"], 0),
                            layerId = MiniJson.int(o["layer"], 0),
                            windowUs = MiniJson.long(o["window_us"], 0L),
                            t0Us = MiniJson.long(o["t0_us"], 0L),
                            params = MiniJson.list(o["params"] ?: emptyList<Any?>()).map { raw ->
                                if (raw == null) null
                                else MiniJson.list(raw).let { v -> LongArray(v.size) { MiniJson.long(v[it], 0L) } }
                            },
                            gridCols = gridCols,
                            gridRows = gridRows,
                            cellPx = cellPx,
                            test = test,
                            threshold = MiniJson.int(o["threshold"], 2),
                            gainX100 = MiniJson.int(o["gain_x100"], 100),
                            fpBits = MiniJson.int(o["fp_bits"], LayerRule.MotionField.DEFAULT_FP_BITS),
                            polarityAware = MiniJson.bool(o["polarity_aware"], false),
                            source = o["source"] as? String,
                            badge = o["badge"] as? String,
                            enabled = MiniJson.bool(o["enabled"], true),
                            thresholds = (o["thresholds"] as? List<*>)?.let { th -> IntArray(th.size) { if (th[it] == null) -1 else MiniJson.int(th[it], -1) } },
                            contrastRadius = MiniJson.int(o["contrast_radius"], 4),
                            contrastX100 = MiniJson.int(o["contrast_x100"], 150)
                        )
                    }.getOrNull()
                    else -> null   // unknown rule kinds from a newer app are kept out, not fatal
                }
            }
            return LayerSet(base, layers, rules, baseVisible)
        }

        private fun parseColor(text: String, default: Int): Int {
            if (!text.startsWith("#") || text.length != 9) return default
            return text.substring(1).toLongOrNull(16)?.toInt() ?: default
        }
    }
}
