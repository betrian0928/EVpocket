package com.example.handyevent

/**
 * The MLPF logit of every event of a stream, one stretch after another, on [LayerAssigner]'s band scheme: row bands
 * with [LayerAssigner.HALO] extra rows on either side; each band's surface takes the events of its rows and halo rows
 * in stream order and gives the logits of its own rows, so every logit equals the one a single whole-sensor surface
 * fed the same stream gives. The bands of a stretch run on the common pool, and the surfaces carry over from one
 * stretch to the next, so consecutive stretches make one stream.
 *
 * A stretch is sorted by band first ([partition]: any thread, any order, since it reads only the stretch's events),
 * then judged ([judge]: the stretches in stream order, one at a time). Used for the whole file from the top by
 * [MlpfLogitCache.build] ([run]), and since 2026-12-11 by [PlaybackEngine] for every decoded span ahead of the playback
 * thread when there is no cache ([Evt3ParallelDecoder.SpanStage]: the partition right after the span's decode, the
 * judge in order).
 */
internal class MlpfLogitPass(private val width: Int, private val height: Int, parallelism: Int) {
    private val halo = LayerAssigner.HALO
    private val bands = if (parallelism > 1) minOf(2 * parallelism, height / (2 * halo + 1)).coerceAtLeast(1) else 1
    private val bandLo = IntArray(bands + 1) { b -> (b.toLong() * height / bands).toInt() }
    private val rowBase = IntArray(bands) { b -> maxOf(0, bandLo[b] - halo) }
    private val bandOfRow = IntArray(height).also { for (b in 0 until bands) java.util.Arrays.fill(it, bandLo[b], bandLo[b + 1], b) }
    private val surfaces = Array(bands) { b -> MlpfEventDenoiser(width, minOf(height, bandLo[b + 1] + halo) - rowBase[b]) }
    private val own = Partition()

    /** A stretch's in-sensor events listed by band ([partition]), each band's list in stream order. */
    inner class Partition {
        internal val start = IntArray(bands + 1)
        internal val next = IntArray(bands)
        internal var members = IntArray(0)
    }

    /**
     * Lists the in-sensor events of `[from, from + n)` by band into [part]: every one under its own band, and under the
     * neighbour as well when it is in a halo row, to be absorbed there. Writes 0 to [out] for the events outside the
     * sensor, which have no logit. Reads no surface: any thread, any stretch.
     */
    fun partition(xyp: IntArray, from: Int, n: Int, out: ShortArray, part: Partition) {
        val next = part.next
        val start = part.start
        java.util.Arrays.fill(next, 0)
        val end = from + maxOf(n, 0)
        for (i in from until end) {
            val packed = xyp[i]
            val x = packed ushr 11
            val y = (packed ushr 1) and 0x3FF
            if (x >= width || y >= height) {
                out[i] = 0
                continue
            }
            val b = bandOfRow[y]
            next[b]++
            if (b > 0 && y < bandLo[b] + halo) next[b - 1]++
            if (b + 1 < bands && y >= bandLo[b + 1] - halo) next[b + 1]++
        }
        var total = 0
        for (b in 0 until bands) {
            start[b] = total
            total += next[b]
            next[b] = start[b]
        }
        start[bands] = total
        if (part.members.size < total) part.members = IntArray(maxOf(total, part.members.size + part.members.size / 2))
        val m = part.members
        for (i in from until end) {
            val packed = xyp[i]
            val x = packed ushr 11
            val y = (packed ushr 1) and 0x3FF
            if (x >= width || y >= height) continue
            val b = bandOfRow[y]
            m[next[b]++] = i
            if (b > 0 && y < bandLo[b] + halo) m[next[b - 1]++] = i
            if (b + 1 < bands && y >= bandLo[b + 1] - halo) m[next[b + 1]++] = i
        }
    }

    /**
     * The logits of the stretch [part] lists into the same positions of [out], every listed event absorbed in stream
     * order. Stretches must come in stream order, one at a time: this is where the surfaces carry the stream.
     */
    fun judge(xyp: IntArray, ts: IntArray, part: Partition, out: ShortArray) {
        val m = part.members
        val start = part.start
        val band = java.util.function.IntConsumer { b ->
            val s = surfaces[b]
            val shift = rowBase[b]
            val lo = bandLo[b]
            val hi = bandLo[b + 1]
            for (k in start[b] until start[b + 1]) {
                val i = m[k]
                val packed = xyp[i]
                val x = packed ushr 11
                val y = (packed ushr 1) and 0x3FF
                val p = packed and 1
                val t = ts[i]
                if (y >= lo && y < hi) out[i] = s.logitNumerator128(x, y - shift, p, t).toShort()
                s.absorb(x, y - shift, p, t)
            }
        }
        if (bands == 1) band.accept(0) else java.util.stream.IntStream.range(0, bands).parallel().forEach(band)
    }

    /**
     * [partition] and [judge] in one call: the logits of events `[from, from + n)` into the same positions of [out]
     * (0 for an event outside the sensor), every in-sensor event absorbed in stream order. Nothing outside the range is
     * touched.
     */
    fun run(xyp: IntArray, ts: IntArray, from: Int, n: Int, out: ShortArray) {
        if (n <= 0) return
        partition(xyp, from, n, out, own)
        judge(xyp, ts, own, out)
    }
}
