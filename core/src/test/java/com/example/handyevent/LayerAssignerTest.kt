package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import kotlin.random.Random

/**
 * The assignment pass with the one stateful rule: the MLPF verdict as a layer. The known answers
 * come from MlpfEventDenoiserTest's reference vectors (all ages recent + centre on → 358, an
 * isolated OFF event → −197), so "noise" and "signal" below are the model's own words.
 */
class LayerAssignerTest {

    private val w = SensorDefaults.CAM_W
    private val h = SensorDefaults.CAM_H

    private fun packed(x: Int, y: Int, p: Int) = (x shl 11) or (y shl 1) or p

    private class Stream {
        val xyp = ArrayList<Int>()
        val ts = ArrayList<Int>()
        fun add(x: Int, y: Int, p: Int, t: Int) {
            xyp += (x shl 11) or (y shl 1) or p
            ts += t
        }
        /** Time order with insertion order kept among equal times, as the decoder would deliver them. */
        fun arrays(): Pair<IntArray, IntArray> {
            val order = ts.indices.sortedBy { ts[it] }
            return IntArray(order.size) { xyp[order[it]] } to IntArray(order.size) { ts[order[it]] }
        }
    }

    /** A noise layer (id 1) whose rule is the MLPF verdict; hidden unless asked otherwise. */
    private fun noiseSet(visible: Boolean = false, threshold: Int = 0) = LayerSet(baseEventTsUs = 0L)
        .withLayer(EventLayer(1, "噪声", 0, visible = visible, kind = LayerKind.NOISE))
        .withRule(LayerRule.Noise(id = 1, layerId = 1, thresholdLogit128 = threshold))

    /** The whole 7×7 patch around (cx, cy) fires at [tUs], then the centre again half a millisecond later. */
    private fun supported(s: Stream, cx: Int, cy: Int, tUs: Int) {
        for (dx in -3..3) for (dy in -3..3) s.add(cx + dx, cy + dy, 1, tUs)
        s.add(cx, cy, 1, tUs + 500)
    }

    /** 70 % of the events in a dense `region`² corner, 30 % scattered over the sensor: both verdicts occur. */
    private fun randomStream(seed: Int, events: Int, spanUs: Int, region: Int = 40): Pair<IntArray, IntArray> {
        val rnd = Random(seed)
        val s = Stream()
        repeat(events) {
            if (rnd.nextInt(10) < 7) s.add(100 + rnd.nextInt(region), 100 + rnd.nextInt(region), rnd.nextInt(2), rnd.nextInt(spanUs))
            else s.add(rnd.nextInt(w), rnd.nextInt(h), rnd.nextInt(2), rnd.nextInt(spanUs))
        }
        return s.arrays()
    }

    private fun assignAll(
        set: LayerSet, xyp: IntArray, ts: IntArray, chunk: Int = Int.MAX_VALUE, parallelism: Int = LayerAssigner.DEFAULT_PARALLELISM
    ): IntArray {
        val a = LayerAssigner(set, w, h, parallelism)
        val ids = IntArray(xyp.size)
        var off = 0
        while (off < xyp.size) {
            val n = minOf(chunk, xyp.size - off)
            a.assign(xyp, ts, off, n, ids)
            off += n
        }
        return ids
    }

    @Test
    fun `an isolated event is noise and a supported one is signal`() {
        val s = Stream()
        supported(s, 200, 200, 10_000)
        s.add(600, 400, 0, 20_000)                 // nothing near it in space or time
        val (xyp, ts) = s.arrays()
        val ids = assignAll(noiseSet(), xyp, ts)
        assertEquals("centre event with its whole patch recent", 0, ids[49])
        assertEquals("isolated event", 1, ids[50])

        // The per-event gather equals the model on the feature vector the surface implies: every
        // patch pixel recent (age 7) with its polarity on, the centre on; the isolated OFF event
        // is the third reference vector of MlpfEventDenoiserTest.
        val model = MlpfEventDenoiser(w, h)
        for (i in 0 until 49) model.absorb(xyp[i] ushr 11, (xyp[i] ushr 1) and 0x3FF, xyp[i] and 1, ts[i])
        val supportedLogit = model.logitNumerator128(200, 200, 1, ts[49])
        assertEquals(model.classifyQuantizedFeatures(IntArray(98) { 7 }), supportedLogit)
        assertTrue(supportedLogit >= 0)
        assertEquals(-197, model.logitNumerator128(600, 400, 0, ts[50]))

        // The one-call form compacts the hidden noise layer away.
        val copyX = xyp.copyOf()
        val copyT = ts.copyOf()
        val stats = LayerFilterStats()
        val kept = LayerAssigner(noiseSet(), w, h).filterInPlace(copyX, copyT, 0, xyp.size, stats)
        assertEquals(stats.kept.toInt(), kept)
        assertEquals(xyp.size.toLong(), stats.input)
        assertTrue(kept < xyp.size)
        assertFalse((0 until kept).any { copyX[it] == packed(600, 400, 0) })
        assertTrue((0 until kept).any { copyX[it] == packed(200, 200, 1) })

        // Shown instead of hidden, nothing is removed but the ids are the same.
        val shown = LayerAssigner(noiseSet(visible = true), w, h)
        val x2 = xyp.copyOf()
        val t2 = ts.copyOf()
        assertEquals(xyp.size, shown.filterInPlace(x2, t2, 0, xyp.size))
        assertArrayEquals(ids, assignAll(noiseSet(visible = true), xyp, ts))
    }

    @Test
    fun `a stricter threshold removes more and the time window limits the rule`() {
        val (xyp, ts) = randomStream(seed = 21, events = 20_000, spanUs = 200_000)
        val loose = assignAll(noiseSet(threshold = 0), xyp, ts).count { it == 1 }
        val strict = assignAll(noiseSet(threshold = 200), xyp, ts).count { it == 1 }
        assertTrue("threshold 200 must reject at least what threshold 0 rejects", strict >= loose)
        assertTrue(strict > loose)
        val windowed = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "噪声", 0, visible = false, kind = LayerKind.NOISE))
            .withRule(LayerRule.Noise(id = 1, layerId = 1, t0Us = 50_000L, t1Us = 100_000L))
        val ids = assignAll(windowed, xyp, ts)
        for (i in xyp.indices) {
            if (ts[i] < 50_000 || ts[i] >= 100_000) assertEquals(0, ids[i])
        }
        assertTrue(ids.any { it == 1 })
    }

    @Test
    fun `the verdict is the research path's verdict, event for event`() {
        val (xyp, ts) = randomStream(seed = 7, events = 30_000, spanUs = 250_000)
        val ids = assignAll(noiseSet(), xyp, ts, chunk = 1_000)
        val research = MlpfEventDenoiser(w, h)
        val copyX = xyp.copyOf()
        val copyT = ts.copyOf()
        val accepted = research.filterInPlace(copyX, copyT, count = xyp.size, emitAcceptedOnly = true)
        val keptByLayer = xyp.indices.filter { ids[it] == 0 }.map { xyp[it] }
        assertEquals(accepted, keptByLayer.size)
        assertEquals(keptByLayer, (0 until accepted).map { copyX[it] })
        assertEquals(0L, research.metricsSnapshot().timestampRegressions)
        assertTrue("both verdicts should occur", accepted in 1 until xyp.size)
    }

    @Test
    fun `a warm-up of one MLPF memory after a seek reproduces the run from the start`() {
        val (xyp, ts) = randomStream(seed = 11, events = 40_000, spanUs = 300_000)
        val set = noiseSet()
        val full = assignAll(set, xyp, ts, chunk = 777)
        val seekUs = 150_000
        val assigner = LayerAssigner(set, w, h)
        assertTrue(assigner.isStateful)
        assertEquals(66_560L, MlpfEventDenoiser.MEMORY_US)
        assertEquals(MlpfEventDenoiser.MEMORY_US, assigner.warmUpUs)
        val warmFrom = seekUs - assigner.warmUpUs.toInt()
        var i = 0
        while (i < xyp.size && ts[i] < warmFrom) i++
        var j = i
        while (j < xyp.size && ts[j] < seekUs) j++
        assigner.reset()
        assigner.warmUp(xyp, ts, i, j - i)
        val ids = IntArray(xyp.size)
        assigner.assign(xyp, ts, j, xyp.size - j, ids)
        assertArrayEquals(full.copyOfRange(j, xyp.size), ids.copyOfRange(j, xyp.size))
        val judged = full.copyOfRange(j, xyp.size)
        assertTrue("the stream must exercise both verdicts", judged.any { it == 1 } && judged.any { it == 0 })
    }

    @Test
    fun `rebuild keeps the surface across snapshot changes`() {
        val (xyp, ts) = randomStream(seed = 3, events = 30_000, spanUs = 200_000)
        val hidden = noiseSet(visible = false)
        val continuous = assignAll(hidden, xyp, ts)
        // Same rule shown → no rule at all → hidden: the surface never restarts, so the last third
        // is judged exactly as in the uninterrupted run.
        val none = LayerSet(baseEventTsUs = 0L)
        var a = LayerAssigner(noiseSet(visible = true), w, h)
        val ids = IntArray(xyp.size)
        val third = xyp.size / 3
        a.assign(xyp, ts, 0, third, ids)
        a = a.rebuild(none)
        assertFalse(a.isStateful)
        a.assign(xyp, ts, third, third, ids)
        a = a.rebuild(hidden)
        assertTrue(a.isStateful)
        a.assign(xyp, ts, 2 * third, xyp.size - 2 * third, ids)
        assertArrayEquals(continuous.copyOfRange(0, third), ids.copyOfRange(0, third))
        assertTrue(ids.copyOfRange(third, 2 * third).all { it == 0 })
        assertArrayEquals(continuous.copyOfRange(2 * third, xyp.size), ids.copyOfRange(2 * third, xyp.size))
        assertTrue(a.rebuild(hidden) === a)
    }

    @Test
    fun `rule order decides - noise beats a tube, a hot pixel beats noise`() {
        val s = Stream()
        s.add(300, 300, 0, 50_000)                 // isolated: noise by the MLPF
        val (xyp, ts) = s.arrays()
        val tube = LayerRule.Track(id = 2, layerId = 2, keys = listOf(LayerRule.Key(0L, 280, 280, 320, 320)), holdUs = 1_000_000L)
        val noise = LayerRule.Noise(id = 1, layerId = 1)
        val hot = LayerRule.PixelSet(id = 3, layerId = 3, cellSize = 1, cols = w, rows = h, cells = intArrayOf(300 * w + 300), t0Us = 0L, t1Us = 1_000_000L)
        fun idWith(vararg rules: LayerRule): Int {
            var set = LayerSet(baseEventTsUs = 0L)
                .withLayer(EventLayer(1, "噪声", 0, kind = LayerKind.NOISE))
                .withLayer(EventLayer(2, "对象", 0, kind = LayerKind.MOTION))
                .withLayer(EventLayer(3, "热像素", 0, kind = LayerKind.HOT_PIXEL))
            for (r in rules) set = set.withRule(r)
            return assignAll(set, xyp, ts)[0]
        }
        assertEquals(2, idWith(noise, tube))
        assertEquals(1, idWith(tube, noise))
        assertEquals(3, idWith(tube, noise, hot))
        assertEquals(1, idWith(hot, noise))
    }

    @Test
    fun `the sidecar keeps a noise rule, rebases it and skips an unknown model`() {
        val set = LayerSet(baseEventTsUs = 123L)
            .withLayer(EventLayer(1, "噪声", 0, visible = false, kind = LayerKind.NOISE))
            .withRule(LayerRule.Noise(id = 1, layerId = 1, thresholdLogit128 = 12, t0Us = 5L))
        val back = LayerSet.fromJson(set.toJson())
        assertEquals(set, back)
        assertEquals(Long.MAX_VALUE, (back.rules.single() as LayerRule.Noise).t1Us)
        assertTrue(back.isStateful)
        assertTrue(set.toJson().contains("\"model\": \"mlpf_7x7_q4\""))

        val other = set.toJson().replace(LayerRule.Noise.MODEL, "someone_elses_model")
        val loaded = LayerSet.fromJson(other)
        assertTrue(loaded.rules.isEmpty())
        assertFalse(loaded.isStateful)
        assertEquals(1, loaded.layers.size)

        val rebased = set.rebased(100L)
        val rule = rebased.rules.single() as LayerRule.Noise
        assertEquals(28L, rule.t0Us)
        assertEquals(Long.MAX_VALUE, rule.t1Us)
    }

    @Test
    fun `withAutoLayers renumbers a noise rule like any other`() {
        val manual = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "手工", 0))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 10, 10, 0L, 10L))
        val result = AutoLayerAnalyzer.Result(
            layers = listOf(EventLayer(AutoLayerAnalyzer.NOISE_LAYER, "噪声", 0, kind = LayerKind.NOISE)),
            rules = listOf(LayerRule.Noise(id = AutoLayerAnalyzer.NOISE_LAYER, layerId = AutoLayerAnalyzer.NOISE_LAYER)),
            report = AutoLayerAnalyzer.Report(0L, 0L, 0, 0, 16, 0, 0, 0, 0, 0L, 0L, noiseLayer = true)
        )
        val set = manual.withAutoLayers(result)
        val noise = set.rules.filterIsInstance<LayerRule.Noise>().single()
        assertEquals(2, noise.id)
        assertEquals(set.layers.single { it.kind == LayerKind.NOISE }.id, noise.layerId)
        assertTrue(set.isStateful)
        assertTrue(result.report.describe().contains("噪声层"))
        assertEquals(1, set.withAutoLayers(result).rules.count { it is LayerRule.Noise })
    }

    @Test
    fun `stateless entry points refuse a stateful set and the spatial view ignores it`() {
        val set = noiseSet()
        val xyp = intArrayOf(packed(1, 1, 1))
        val ts = intArrayOf(10)
        try {
            set.filterInPlace(xyp, ts, 0, 1)
            fail("filterInPlace must refuse a stateful set")
        } catch (_: IllegalArgumentException) {
        }
        val acc = AbWindowAccumulator(sink = {})
        try {
            acc.offer(xyp, ts, 0, 1, set)
            fail("the stateless offer must refuse a stateful set")
        } catch (_: IllegalArgumentException) {
        }
        assertEquals(0, set.layerOf(1, 1, 1, 10L))
        assertFalse(set.isIdentity)
    }

    @Test
    fun `the accumulator takes the assignment's ids and B is the visible subset`() {
        val out = ArrayList<MosAbWindow>()
        val acc = AbWindowAccumulator(sink = { out.add(it) })
        acc.reset(0L)
        val n = 10
        val xyp = IntArray(n) { packed(10 + it, 20, it and 1) }
        val ts = IntArray(n) { it * 1_000 }
        val ids = IntArray(n) { if (it % 3 == 0) 1 else 0 }
        acc.offer(xyp, ts, ids, 0, n, noiseSet())
        acc.flush(complete = false)
        val win = out.single()
        assertEquals(n, win.aCount)
        assertArrayEquals(ids, win.aLayer)
        assertEquals(ids.count { it == 0 }, win.bCount)
        assertEquals((0 until n).filter { ids[it] == 0 }.map { 10 + it }, win.bx.toList())
    }

    @Test
    fun `for a stateless set the assigner and LayerSet filterInPlace agree`() {
        val (xyp, ts) = randomStream(seed = 5, events = 20_000, spanUs = 100_000, region = 300)
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "a", 0, visible = false))
            .withLayer(EventLayer(2, "b", 0, visible = true))
            .withLayer(EventLayer(3, "c", 0, visible = false))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 200, 200, 0L, 60_000L))
            .withRule(LayerRule.Track(2, 2, listOf(LayerRule.Key(10_000L, 50, 50, 150, 150), LayerRule.Key(90_000L, 250, 250, 350, 350)), 10_000L))
            .withRule(LayerRule.PixelSet(3, 3, 16, (w + 15) / 16, (h + 15) / 16, intArrayOf(0, 1, 2, 30, 31, 500), 0L, 100_000L))
        assertFalse(set.isStateful)
        val a = xyp.copyOf()
        val at = ts.copyOf()
        val b = xyp.copyOf()
        val bt = ts.copyOf()
        val keptA = set.filterInPlace(a, at, 0, xyp.size)
        val keptB = LayerAssigner(set, w, h).filterInPlace(b, bt, 0, xyp.size)
        assertEquals(keptA, keptB)
        assertArrayEquals(a.copyOf(keptA), b.copyOf(keptB))
        assertArrayEquals(at.copyOf(keptA), bt.copyOf(keptB))
        assertTrue(keptA in 1 until xyp.size)
        // And the ids themselves agree with the stateless predicate.
        val ids = assignAll(set, xyp, ts, chunk = 999)
        for (i in xyp.indices) {
            val packed = xyp[i]
            assertEquals(set.layerOf(packed ushr 11, (packed ushr 1) and 0x3FF, packed and 1, ts[i].toLong()), ids[i])
        }
    }

    @Test
    fun `a large slice judged on several threads gives the single-threaded ids`() {
        // MLPF and BAF verdicts off the same banded surface, a tube and a hot pixel on top, events over the whole sensor
        val (xyp, ts) = randomStream(11, 150_000, 300_000, region = 500)
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "n", 0, kind = LayerKind.NOISE)).withLayer(EventLayer(2, "o", 0, kind = LayerKind.MOTION))
            .withLayer(EventLayer(3, "h", 0, kind = LayerKind.HOT_PIXEL)).withLayer(EventLayer(4, "b", 0, kind = LayerKind.NOISE))
            .withRule(LayerRule.Track(id = 2, layerId = 2, keys = listOf(LayerRule.Key(0L, 120, 120, 400, 400)), holdUs = 1_000_000L))
            .withRule(LayerRule.Noise(id = 1, layerId = 1))
            .withRule(LayerRule.Noise(id = 4, layerId = 4, model = LayerRule.Noise.BAF, radius = 2, dtTicks = 4))
            .withRule(LayerRule.PixelSet(id = 3, layerId = 3, cellSize = 1, cols = w, rows = h, cells = intArrayOf(130 * w + 130), t0Us = 0L, t1Us = 1_000_000L))
        val one = assignAll(set, xyp, ts, parallelism = 1)
        assertArrayEquals(one, assignAll(set, xyp, ts, parallelism = 4))
        assertArrayEquals(one, assignAll(set, xyp, ts, chunk = 20_000, parallelism = 3))     // the engine's slice cap
        assertArrayEquals(one, assignAll(set, xyp, ts, chunk = 1_000, parallelism = 4))      // below the fork bound: calling thread
        for (layer in 1..4) assertTrue("layer $layer appears", one.any { it == layer })
    }
}
