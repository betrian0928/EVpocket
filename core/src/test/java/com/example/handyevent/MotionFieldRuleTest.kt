package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import kotlin.random.Random

/**
 * The motion-field rule ([LayerRule.MotionField]) and the window-stateful assignment pass that
 * evaluates it. The known answer is a synthetic scene: a rigid pattern of edge points moving at a
 * known velocity through one 40 ms window, each point firing several times along its path, plus
 * uniform noise. Warped to the window midpoint by the true velocity the pattern's events pile up
 * on their source pixels (explained), the noise does not; at zero velocity the pattern is spread
 * along its path (not explained). The same stream is written as a fixture for the PC predicate
 * (`tools/evt3_layers.py selftest --fixtures`), so both sides judge identical events.
 */
class MotionFieldRuleTest {

    private val w = SensorDefaults.CAM_W
    private val h = SensorDefaults.CAM_H
    private val win = 40_000L
    private val mid = 20_000L

    private class Scene(val xyp: IntArray, val ts: IntArray, val isScene: BooleanArray)

    /** [points] rigid points at (vx, vy) px/s, [perPoint] events each, plus [noise] uniform events; time-sorted. */
    private fun scene(
        seed: Int, points: Int = 3_000, perPoint: Int = 12, noise: Int = 20_000,
        vx: Double = 600.0, vy: Double = -300.0, tOffsetUs: Long = 0L
    ): Scene {
        val rnd = Random(seed)
        val xyp = ArrayList<Int>()
        val ts = ArrayList<Long>()
        val scene = ArrayList<Boolean>()
        repeat(points) {
            val x0 = 80 + rnd.nextDouble() * (w - 160)
            val y0 = 80 + rnd.nextDouble() * (h - 160)
            repeat(perPoint) {
                val t = rnd.nextLong(win)
                val dt = (t - mid) * 1e-6
                val x = Math.round(x0 + vx * dt).toInt().coerceIn(0, w - 1)
                val y = Math.round(y0 + vy * dt).toInt().coerceIn(0, h - 1)
                xyp += (x shl 11) or (y shl 1) or rnd.nextInt(2)
                ts += t + tOffsetUs
                scene += true
            }
        }
        repeat(noise) {
            xyp += (rnd.nextInt(w) shl 11) or (rnd.nextInt(h) shl 1) or rnd.nextInt(2)
            ts += rnd.nextLong(win) + tOffsetUs
            scene += false
        }
        val order = ts.indices.sortedBy { ts[it] }
        return Scene(
            IntArray(order.size) { xyp[order[it]] },
            IntArray(order.size) { ts[order[it]].toInt() },
            BooleanArray(order.size) { scene[order[it]] }
        )
    }

    private fun fp(pxPerSecond: Double) = LayerRule.MotionField.fixedPoint(pxPerSecond)

    private fun rule(
        id: Int, layer: Int, vx: Double, vy: Double, test: LayerRule.MotionField.Test = LayerRule.MotionField.Test.SUPPORT,
        threshold: Int = 3, gain: Int = 150, t0Us: Long = 0L, windows: Int = 1, enabled: Boolean = true
    ) = LayerRule.MotionField.of(
        id, layer, win, t0Us, List(windows) { longArrayOf(fp(vx), fp(vy)) }, test, threshold, gain, enabled = enabled
    )

    private fun set(vararg rules: LayerRule): LayerSet {
        var s = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "背景", 0, visible = true, kind = LayerKind.BACKGROUND))
            .withLayer(EventLayer(2, "对象", 0, visible = true, kind = LayerKind.MOTION))
            .withLayer(EventLayer(3, "噪声", 0, visible = false, kind = LayerKind.NOISE))
            .withLayer(EventLayer(4, "手工", 0, visible = true))
        for (r in rules) s = s.withRule(r)
        return s
    }

    /** Offers the stream in [chunk]-sized pieces and flushes; the ids come back in stream order. */
    private fun runAll(
        set: LayerSet, xyp: IntArray, ts: IntArray, chunk: Int = Int.MAX_VALUE, from: Int = 0, warmFrom: Int = from,
        parallelism: Int = LayerAssigner.DEFAULT_PARALLELISM
    ): IntArray {
        val a = LayerAssigner(set, w, h, parallelism)
        val out = IntArray(xyp.size - from)
        var written = 0
        val sink = LayerAssigner.Sink { _, _, ids, off, n ->
            System.arraycopy(ids, off, out, written, n)
            written += n
        }
        if (from > warmFrom) a.warmUp(xyp, ts, warmFrom, from - warmFrom)
        var off = from
        while (off < xyp.size) {
            val n = minOf(chunk, xyp.size - off)
            a.offer(xyp, ts, off, n, sink)
            off += n
        }
        a.flush(sink)
        assertEquals("every offered event comes back once", out.size, written)
        return out
    }

    private fun share(ids: IntArray, sel: BooleanArray, layer: Int): Double {
        var hit = 0
        var all = 0
        for (i in ids.indices) if (sel[i]) {
            all++
            if (ids[i] == layer) hit++
        }
        return hit.toDouble() / all.coerceAtLeast(1)
    }

    @Test
    fun `the moving pattern is explained at its velocity, the noise is not, and little is at zero velocity`() {
        val s = scene(7)
        val notScene = BooleanArray(s.isScene.size) { !s.isScene[it] }
        val atTrue = runAll(set(rule(1, 1, 600.0, -300.0)), s.xyp, s.ts)
        assertTrue("pattern explained at its velocity", share(atTrue, s.isScene, 1) > 0.8)
        assertTrue("noise not explained", share(atTrue, notScene, 1) < 0.05)
        val atZero = runAll(set(rule(1, 1, 0.0, 0.0)), s.xyp, s.ts)
        assertTrue("pattern spread out at zero velocity", share(atZero, s.isScene, 1) < 0.2)
    }

    @Test
    fun `the gain test refuses what zero velocity explains just as well`() {
        val s = scene(11, points = 1_500, noise = 5_000)
        // A pixel firing 10 times over the window: dense, but no motion sharpens it.
        val xyp = s.xyp.toMutableList()
        val ts = s.ts.toMutableList()
        val still = (300 shl 11) or (300 shl 1)
        for (k in 0 until 10) {
            xyp += still
            ts += 2_000 + k * 3_500
        }
        val order = ts.indices.sortedBy { ts[it] }
        val x2 = IntArray(order.size) { xyp[order[it]] }
        val t2 = IntArray(order.size) { ts[order[it]] }
        val isStill = BooleanArray(order.size) { x2[it] == still }
        val isScene = BooleanArray(order.size) { val i = order[it]; i < s.isScene.size && s.isScene[i] }
        val support = runAll(set(rule(1, 1, 0.0, 0.0, LayerRule.MotionField.Test.SUPPORT)), x2, t2)
        assertEquals("support at zero velocity takes the still pixel", 1.0, share(support, isStill, 1), 0.0)
        val gain = runAll(set(rule(1, 1, 0.0, 0.0, LayerRule.MotionField.Test.GAIN)), x2, t2)
        assertEquals("gain at zero velocity takes nothing: nothing is sharper than still", 0.0, share(gain, isStill, 1), 0.0)
        val moving = runAll(set(rule(2, 2, 600.0, -300.0, LayerRule.MotionField.Test.GAIN)), x2, t2)
        assertTrue("gain at the true velocity takes the pattern", share(moving, isScene, 2) > 0.8)
        assertEquals("but not the still pixel", 0.0, share(moving, isStill, 2), 0.0)
    }

    @Test
    fun `windows without a motion and events outside the span are left alone`() {
        val s = scene(3, points = 800, noise = 3_000)
        val none = LayerRule.MotionField.of(1, 1, win, 0L, listOf(null))
        assertTrue(runAll(set(none), s.xyp, s.ts).all { it == 0 })
        val later = rule(1, 1, 600.0, -300.0, t0Us = win)          // its only window starts after the events
        assertTrue(runAll(set(later), s.xyp, s.ts).all { it == 0 })
        assertEquals(-1, later.windowOf(win - 1))
        assertEquals(0, later.windowOf(win))
        assertEquals(-1, later.windowOf(2 * win))
        // Two copies of the scene in consecutive windows; the rule stores a motion for the first only.
        val s2 = scene(3, points = 800, noise = 3_000, tOffsetUs = win)
        val xyp = s.xyp + s2.xyp
        val ts = s.ts + s2.ts
        val firstOnly = LayerRule.MotionField.of(1, 1, win, 0L, listOf(longArrayOf(fp(600.0), fp(-300.0)), null), threshold = 3)
        val ids = runAll(set(firstOnly), xyp, ts)
        val first = BooleanArray(ids.size) { it < s.xyp.size && s.isScene[it] }
        val second = BooleanArray(ids.size) { it >= s.xyp.size }
        assertTrue(share(ids, first, 1) > 0.8)
        assertEquals(0.0, share(ids, second, 1), 0.0)
    }

    @Test
    fun `chunking does not change the verdicts and a seek's warm-up reproduces a run from the top`() {
        val s = scene(5)
        val set = set(rule(1, 1, 600.0, -300.0))
        val whole = runAll(set, s.xyp, s.ts)
        assertArrayEquals(whole, runAll(set, s.xyp, s.ts, chunk = 777))
        assertArrayEquals(whole, runAll(set, s.xyp, s.ts, chunk = 1))
        // Present from the middle of the window: the warm-up (one window) brings the earlier events into the IWE.
        val a = LayerAssigner(set, w, h)
        assertEquals(win, a.warmUpUs)
        var from = 0
        while (from < s.ts.size && s.ts[from] < 25_000) from++
        val tail = runAll(set, s.xyp, s.ts, chunk = 500, from = from, warmFrom = 0)
        assertArrayEquals(whole.copyOfRange(from, whole.size), tail)
        // Without the warm-up the first window is judged over fewer events: a different answer, as expected.
        val cold = runAll(set, s.xyp, s.ts, from = from, warmFrom = from)
        assertFalse(whole.copyOfRange(from, whole.size).contentEquals(cold))
    }

    @Test
    fun `rule order decides and the noise surface stays in stream order inside a window`() {
        val s = scene(9, points = 1_000, noise = 4_000)
        val motion = rule(1, 1, 600.0, -300.0)
        val box = LayerRule.BoxTime(id = 2, layerId = 4, x0 = 0, y0 = 0, x1 = w / 2, y1 = h, t0Us = 0L, t1Us = win)
        val ids = runAll(set(motion, box), s.xyp, s.ts)
        for (i in ids.indices) {
            val x = s.xyp[i] ushr 11
            if (x < w / 2) assertTrue("the later box wins inside it", ids[i] == 4)
            else assertTrue(ids[i] == 0 || ids[i] == 1)
        }
        // With a noise rule after the motion rule: noise wins where the MLPF says noise, else the motion verdict.
        val noise = LayerRule.Noise(id = 3, layerId = 3)
        val both = runAll(set(motion, noise), s.xyp, s.ts)
        val noiseOnly = IntArray(s.xyp.size).also { LayerAssigner(set(noise), w, h).assign(s.xyp, s.ts, 0, s.xyp.size, it) }
        val motionOnly = runAll(set(motion), s.xyp, s.ts)
        for (i in both.indices) {
            val expected = if (noiseOnly[i] == 3) 3 else motionOnly[i]
            assertEquals("event $i", expected, both[i])
        }
        assertTrue(both.count { it == 3 } > 0)
        assertTrue(both.count { it == 1 } > 0)
    }

    @Test
    fun `stateless entry points refuse a motion-field set and the spatial view ignores it`() {
        val s = scene(2, points = 200, noise = 500)
        val set = set(rule(1, 1, 600.0, -300.0))
        assertTrue(set.isStateful)
        assertEquals(0, set.layerOf(100, 100, 1, 1_000L))
        try {
            set.filterInPlace(s.xyp.copyOf(), s.ts.copyOf(), 0, s.xyp.size)
            fail("filterInPlace must refuse a stateful set")
        } catch (_: IllegalArgumentException) {
        }
        val a = LayerAssigner(set, w, h)
        assertTrue(a.isWindowStateful)
        try {
            a.assign(s.xyp, s.ts, 0, s.xyp.size, IntArray(s.xyp.size))
            fail("assign must refuse a window-stateful set")
        } catch (_: IllegalStateException) {
        }
        // offer() on a set without a motion-field rule assigns on the spot.
        val plain = set(LayerRule.BoxTime(id = 2, layerId = 4, x0 = 0, y0 = 0, x1 = w, y1 = h, t0Us = 0L, t1Us = win))
        val ids = runAll(plain, s.xyp, s.ts, chunk = 100)
        assertTrue(ids.all { it == 4 })
    }

    @Test
    fun `rebuild carries the open window across a snapshot change`() {
        val s = scene(4, points = 800, noise = 2_000)
        val whole = runAll(set(rule(1, 1, 600.0, -300.0)), s.xyp, s.ts)
        var a = LayerAssigner(set(rule(1, 1, 600.0, -300.0)), w, h)
        val out = IntArray(s.xyp.size)
        var written = 0
        val sink = LayerAssigner.Sink { _, _, ids, off, n -> System.arraycopy(ids, off, out, written, n); written += n }
        val half = s.xyp.size / 2
        a.offer(s.xyp, s.ts, 0, half, sink)                      // nothing complete yet
        assertEquals(0, written)
        a = a.rebuild(set(rule(1, 1, 600.0, -300.0), LayerRule.Noise(id = 3, layerId = 3)))
        a.offer(s.xyp, s.ts, half, s.xyp.size - half, sink)
        a.flush(sink)
        assertEquals(s.xyp.size, written)
        for (i in out.indices) assertTrue(out[i] == whole[i] || out[i] == 3)
        // A rebuild to a set without the rule drops the buffer (the engine flushes first).
        val dropped = a.rebuild(set(LayerRule.Noise(id = 3, layerId = 3)))
        assertFalse(dropped.isWindowStateful)
    }

    @Test
    fun `warming up with presentable events pending is refused until they are flushed`() {
        val s = scene(6, points = 400, noise = 1_000)
        val a = LayerAssigner(set(rule(1, 1, 600.0, -300.0)), w, h)
        var seen = 0
        val sink = LayerAssigner.Sink { _, _, _, _, n -> seen += n }
        a.offer(s.xyp, s.ts, 0, s.xyp.size / 2, sink)
        assertEquals(s.xyp.size / 2, a.pending)
        try {
            a.warmUp(s.xyp, s.ts, s.xyp.size / 2, 10)
            fail("warm-up must not swallow a pending window")
        } catch (_: IllegalStateException) {
        }
        a.flush(sink)
        assertEquals(0, a.pending)
        assertEquals(s.xyp.size / 2, seen)
        a.warmUp(s.xyp, s.ts, s.xyp.size / 2, 10)      // fine now
        // A window judged on the pool but not yet handed over counts as pending too: offer one whole
        // window plus the first event of the next, so the window sits in the judging slot.
        val t = scene(7, points = 400, noise = 1_000)
        val two = scene(8, points = 100, noise = 100, tOffsetUs = win)
        val xyp = t.xyp + two.xyp.copyOf(1)
        val ts = t.ts + two.ts.copyOf(1)
        val b = LayerAssigner(set(rule(1, 1, 600.0, -300.0, windows = 2)), w, h)
        var seen2 = 0
        val sink2 = LayerAssigner.Sink { _, _, _, _, n -> seen2 += n }
        b.offer(xyp, ts, 0, xyp.size, sink2)
        assertEquals("the judged window and the open event are both pending", xyp.size, b.pending)
        try {
            b.warmUp(two.xyp, two.ts, 1, 10)
            fail("warm-up must not swallow a judged window")
        } catch (_: IllegalStateException) {
        }
        assertEquals(0, seen2)
        b.flush(sink2)
        assertEquals(xyp.size, seen2)
        assertEquals(0, b.pending)
    }

    @Test
    fun `the sidecar keeps a motion-field rule, rebases it, and skips unknown models and tests`() {
        val r = LayerRule.MotionField.of(
            7, 1, win, 2_829_557L, listOf(longArrayOf(1234L, -56L), null, longArrayOf(0L, 0L)),
            test = LayerRule.MotionField.Test.GAIN, threshold = 3, gainX100 = 150,
            polarityAware = true, source = "cmax_translation2_pc", badge = "prior:slow<=600px/s"
        )
        val set = set(r, LayerRule.Noise(id = 8, layerId = 3))
        val json = set.toJson()
        assertTrue(json.contains("\"type\": \"motion_field\""))
        assertTrue(json.contains("\"params\": [[1234,-56],null,[0,0]]"))
        val back = LayerSet.fromJson(json)
        assertEquals(set, back)
        val rule = back.rules.filterIsInstance<LayerRule.MotionField>().single()
        assertEquals(3 * win + 2_829_557L, rule.t1Us)
        assertFalse(rule.present[1])
        assertEquals(LayerRule.MotionField.Test.GAIN, rule.test)
        assertEquals("prior:slow<=600px/s", rule.badge)
        val shifted = back.rebased(100L).rules.filterIsInstance<LayerRule.MotionField>().single()
        assertEquals(2_829_457L, shifted.t0Us)
        val unknownModel = json.replace("\"model\": \"translation2\"", "\"model\": \"rotation3f\"")
        assertTrue(LayerSet.fromJson(unknownModel).rules.none { it is LayerRule.MotionField })
        val unknownTest = json.replace("\"test\": \"iwe_gain\"", "\"test\": \"iwe_magic\"")
        assertTrue(LayerSet.fromJson(unknownTest).rules.none { it is LayerRule.MotionField })
        // The PC's own grammar, as the fit script writes it.
        val pc = """{"version": 1, "base_event_ts_us": 0, "base_visible": true,
            "layers": [{"id": 9, "name": "背景（运动场）", "color": "#FF5B7C99", "visible": true, "kind": "BACKGROUND"}],
            "rules": [{"type": "motion_field", "id": 9, "layer": 9, "model": "translation2", "window_us": 40000, "t0_us": 0,
                       "fp_bits": 24, "polarity_aware": false, "source": "cmax_translation2_pc", "enabled": true,
                       "params": [[-2651, 0], null], "test": "iwe_support", "threshold": 3, "badge": "prior:slow<=600px/s"}]}"""
        val fromPc = LayerSet.fromJson(pc)
        assertEquals(LayerKind.BACKGROUND, fromPc.layer(9)!!.kind)
        val pr = fromPc.rules.single() as LayerRule.MotionField
        assertEquals(-2651L, pr.vxFp[0])
        assertEquals(100, pr.gainX100)
        assertTrue(pr.present[0] && !pr.present[1])
    }

    @Test
    fun `per-window thresholds override the rule's threshold where given and round-trip`() {
        val s1 = scene(13, points = 800, noise = 3_000)
        val s2 = scene(13, points = 800, noise = 3_000, tOffsetUs = win)
        val xyp = s1.xyp + s2.xyp
        val ts = s1.ts + s2.ts
        val v = longArrayOf(fp(600.0), fp(-300.0))
        val strictSecond = LayerRule.MotionField.of(1, 1, win, 0L, listOf(v, v), threshold = 3, thresholds = intArrayOf(-1, 100))
        assertEquals(3, strictSecond.thresholdAt(0))
        assertEquals(100, strictSecond.thresholdAt(1))
        val ids = runAll(set(strictSecond), xyp, ts)
        val first = BooleanArray(ids.size) { it < s1.xyp.size && s1.isScene[it] }
        val second = BooleanArray(ids.size) { it >= s1.xyp.size }
        assertTrue(share(ids, first, 1) > 0.8)
        assertEquals("a threshold of 100 explains nothing", 0.0, share(ids, second, 1), 0.0)
        val json = set(strictSecond).toJson()
        assertTrue(json.contains("\"thresholds\": [null,100]"))
        val back = LayerSet.fromJson(json).rules.single() as LayerRule.MotionField
        assertEquals(strictSecond, back)
        assertArrayEquals(intArrayOf(-1, 100), back.thresholds)
        try {
            LayerRule.MotionField.of(1, 1, win, 0L, listOf(v, v), thresholds = intArrayOf(3))
            fail("one threshold per window")
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test
    fun `a straggler older than the window boundary is judged with its own window and reset forgets everything`() {
        val s1 = scene(17, points = 600, noise = 2_000)
        val s2 = scene(17, points = 600, noise = 2_000, tOffsetUs = win)
        // A window-0 event arriving after the first window-1 event: a timestamp order the decoder never
        // produces, but the buffer must stay sane. Two cases: (A) it arrives in the same offer() as the
        // event that closes window 0, so the stable partition puts it back into window 0 and it is judged
        // exactly; (B) it arrives after window 0 was already closed and is judged with the window being
        // closed then. Either way every event comes back exactly once (runAll checks that).
        val late = (640 shl 11) or (360 shl 1)                  // at the midpoint its warp is the identity
        val v = longArrayOf(fp(600.0), fp(-300.0))
        val rule = LayerRule.MotionField.of(1, 1, win, 0L, listOf(v, null), threshold = 1)
        val xypA = s1.xyp + s2.xyp.copyOfRange(0, 1) + intArrayOf(late) + s2.xyp.copyOfRange(1, s2.xyp.size)
        val tsA = s1.ts + s2.ts.copyOfRange(0, 1) + intArrayOf(20_000) + s2.ts.copyOfRange(1, s2.ts.size)
        val idsA = runAll(set(rule), xypA, tsA)                  // one offer: the straggler is partitioned into window 0
        // The partition emits window 0's events first, the straggler last among them: output index s1.size.
        assertEquals("(A) judged in window 0: threshold 1, its own support suffices", 1, idsA[s1.xyp.size])
        assertTrue("window 0 events explained", share(idsA, BooleanArray(idsA.size) { it < s1.xyp.size && s1.isScene[it] }, 1) > 0.8)
        assertTrue("window 1 events stay unexplained", idsA.copyOfRange(s1.xyp.size + 1, idsA.size).all { it == 0 })
        val xypB = s1.xyp + s2.xyp.copyOfRange(0, 300) + intArrayOf(late) + s2.xyp.copyOfRange(300, s2.xyp.size)
        val tsB = s1.ts + s2.ts.copyOfRange(0, 300) + intArrayOf(20_000) + s2.ts.copyOfRange(300, s2.ts.size)
        val idsB = runAll(set(rule), xypB, tsB, chunk = 97)      // window 0 closed long before: judged with window 1 (no motion)
        assertEquals("(B) judged with the window being closed", 0, idsB[s1.xyp.size + 300])
        val xyp = xypB
        val ts = tsB
        // reset() drops a pending window
        val a = LayerAssigner(set(rule), w, h)
        a.offer(xyp, ts, 0, 500, LayerAssigner.Sink { _, _, _, _, _ -> fail("nothing complete yet") })
        assertEquals(500, a.pending)
        a.reset()
        assertEquals(0, a.pending)
        var seen = 0
        a.flush(LayerAssigner.Sink { _, _, _, _, n -> seen += n })
        assertEquals(0, seen)
    }

    /** A thin moving line and a filled moving square at the same velocity, each pixel firing [per] times. */
    private fun lineAndSquare(seed: Int, vx: Double = 300.0, per: Int = 10): Triple<IntArray, IntArray, BooleanArray> {
        val rnd = Random(seed)
        val xyp = ArrayList<Int>()
        val ts = ArrayList<Long>()
        val line = ArrayList<Boolean>()
        fun emit(x0: Double, y0: Double, isLine: Boolean) {
            repeat(per) {
                val t = rnd.nextLong(win)
                val dt = (t - mid) * 1e-6
                xyp += (Math.round(x0 + vx * dt).toInt().coerceIn(0, w - 1) shl 11) or (y0.toInt() shl 1)
                ts += t
                line += isLine
            }
        }
        for (k in 0 until 600) emit(400.0 + k * 0.5, 200.0, true)             // a 300 px line, 2 points per px
        for (i in 0 until 60) for (j in 0 until 60) emit(700.0 + i, 300.0 + j, false)   // a filled 60×60 square
        val order = ts.indices.sortedBy { ts[it] }
        return Triple(IntArray(order.size) { xyp[order[it]] }, IntArray(order.size) { ts[order[it]].toInt() }, BooleanArray(order.size) { line[order[it]] })
    }

    @Test
    fun `the contrast test keeps thin structure and drops a filled region, and round-trips`() {
        val (xyp, ts, isLine) = lineAndSquare(23)
        val notLine = BooleanArray(isLine.size) { !isLine[it] }
        val v = longArrayOf(fp(300.0), fp(0.0))
        val support = LayerRule.MotionField.of(1, 1, win, 0L, listOf(v), threshold = 3)
        val contrast = LayerRule.MotionField.of(1, 1, win, 0L, listOf(v), test = LayerRule.MotionField.Test.CONTRAST, threshold = 3,
            contrastRadius = 4, contrastX100 = 150)
        val idsS = runAll(set(support), xyp, ts)
        assertTrue(share(idsS, isLine, 1) > 0.9)
        assertTrue("the support test takes the filled square too", share(idsS, notLine, 1) > 0.9)
        val idsC = runAll(set(contrast), xyp, ts)
        assertTrue("the line stands above its neighbourhood", share(idsC, isLine, 1) > 0.8)
        assertTrue("the square's interior does not", share(idsC, notLine, 1) < 0.3)
        val json = set(contrast).toJson()
        assertTrue(json.contains("\"test\": \"iwe_contrast\"") && json.contains("\"contrast_radius\": 4, \"contrast_x100\": 150"))
        val back = LayerSet.fromJson(json).rules.single() as LayerRule.MotionField
        assertEquals(contrast, back)
        assertEquals(LayerRule.MotionField.Test.CONTRAST, back.test)
        assertTrue(!set(support).toJson().contains("contrast_radius"))
        try {
            LayerRule.MotionField.of(1, 1, win, 0L, listOf(v), test = LayerRule.MotionField.Test.CONTRAST, contrastRadius = 0)
            fail("radius 0 must be refused")
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test
    fun `the documented rule order holds with all five kinds in one window-stateful set`() {
        // 背景（运动场）< 闪烁 < 对象 k（框管）< 对象（运动场）< 噪声 < 热像素: the later rule wins where both fire.
        val s = scene(29, points = 1_200, noise = 3_000)
        val v = longArrayOf(fp(600.0), fp(-300.0))
        val background = LayerRule.MotionField.of(1, 1, win, 0L, listOf(v), threshold = 3)
        val flicker = LayerRule.PixelSet(id = 2, layerId = 5, cellSize = 32, cols = w / 32, rows = h / 32,
            cells = intArrayOf(6 * (w / 32) + 6), t0Us = 0L, t1Us = win)                       // cell (6,6): pixels 192..223 × 192..223, inside the pattern
        val track = LayerRule.Track(id = 3, layerId = 6, keys = listOf(LayerRule.Key(0L, 200, 200, 400, 400)), holdUs = win)
        val objectField = LayerRule.MotionField.of(4, 2, win, 0L, listOf(v), test = LayerRule.MotionField.Test.GAIN, threshold = 3)
        val noise = LayerRule.Noise(id = 5, layerId = 3, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8)
        val hot = LayerRule.PixelSet(id = 6, layerId = 7, cellSize = 1, cols = w, rows = h, cells = intArrayOf(300 * w + 300), t0Us = 0L, t1Us = win)
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "背景", 0, kind = LayerKind.BACKGROUND)).withLayer(EventLayer(5, "闪烁", 0, kind = LayerKind.FLICKER))
            .withLayer(EventLayer(6, "对象 1", 0, kind = LayerKind.MOTION)).withLayer(EventLayer(2, "对象（运动场）", 0, kind = LayerKind.MOTION))
            .withLayer(EventLayer(3, "噪声", 0, kind = LayerKind.NOISE)).withLayer(EventLayer(7, "热像素", 0, kind = LayerKind.HOT_PIXEL))
            .withRule(background).withRule(flicker).withRule(track).withRule(objectField).withRule(noise).withRule(hot)
        // a dozen events on the hot pixel (300,300), inside the track box, at the midpoint: hot wins over everything
        val xyp = s.xyp.toMutableList()
        val ts = s.ts.toMutableList()
        repeat(12) { xyp += (300 shl 11) or (300 shl 1); ts += 20_000 + it * 100 }
        // a static 3x3 block in the flicker cell, outside the track box, as 13 bursts spread over the window:
        // BAF-supported (neighbours fire within 8 ticks), and the GAIN warp smears it (warped support << static 13)
        for (burst in 0 until 13) repeat(9) { xyp += ((195 + it % 3) shl 11) or ((195 + it / 3) shl 1); ts += 1_000 + burst * 3_000 + it * 10 }
        val order = ts.indices.sortedBy { ts[it] }
        val x2 = IntArray(order.size) { xyp[order[it]] }
        val t2 = IntArray(order.size) { ts[order[it]] }
        val ids = runAll(set, x2, t2)
        val singles = mapOf(1 to background, 5 to flicker, 6 to track, 2 to objectField, 3 to noise, 7 to hot).mapValues { (layer, r) ->
            runAll(LayerSet(0L).withLayer(EventLayer(layer, "l", 0)).withRule(r), x2, t2)
        }
        val priority = listOf(7, 3, 2, 6, 5, 1)               // layer ids from the highest-priority rule down
        for (i in ids.indices) {
            val expected = priority.firstOrNull { layer -> singles[layer]!![i] == layer } ?: 0
            assertEquals("event $i", expected, ids[i])
        }
        for (layer in priority) assertTrue("layer $layer appears", ids.any { it == layer })
    }

    @Test
    fun `withAutoLayers renumbers a motion-field rule like any other`() {
        val manual = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "手工", 0))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 10, 10, 0L, 10L))
        val v = longArrayOf(fp(600.0), fp(-300.0))
        val result = AutoLayerAnalyzer.Result(
            layers = listOf(EventLayer(7, "背景（运动场）", 0, kind = LayerKind.BACKGROUND)),
            rules = listOf(LayerRule.MotionField.of(7, 7, win, 0L, listOf(v, null))),
            report = AutoLayerAnalyzer.Report(0L, 0L, 0, 0, 16, 0, 0, 0, 0, 0L, 0L)
        )
        val set = manual.withAutoLayers(result)
        val rule = set.rules.filterIsInstance<LayerRule.MotionField>().single()
        assertEquals(2, rule.id)
        assertEquals(set.layers.single { it.kind == LayerKind.BACKGROUND }.id, rule.layerId)
        assertTrue(set.isStateful)
        assertEquals(1, set.withAutoLayers(result).rules.count { it is LayerRule.MotionField })
        assertEquals(1, set.withAutoLayers(result).layers.count { it.kind == LayerKind.BACKGROUND })
    }

    @Test
    fun `rules on different window grids are refused`() {
        val a = rule(1, 1, 600.0, 0.0)
        val b = LayerRule.MotionField.of(2, 2, 20_000L, 0L, listOf(longArrayOf(0L, 0L)))
        try {
            LayerAssigner(set(a, b), w, h)
            fail("different windows must be refused")
        } catch (_: IllegalArgumentException) {
        }
        val c = rule(2, 2, 600.0, 0.0, t0Us = 10_000L)
        try {
            LayerAssigner(set(a, c), w, h)
            fail("a different phase must be refused")
        } catch (_: IllegalArgumentException) {
        }
    }

    @Test
    fun `fixture for the PC predicate`() {
        val s = scene(21)
        val v = longArrayOf(fp(600.0), fp(-300.0))
        val set = set(
            rule(1, 1, 600.0, -300.0, LayerRule.MotionField.Test.SUPPORT, threshold = 3),
            LayerRule.MotionField.of(3, 4, win, 0L, listOf(v), test = LayerRule.MotionField.Test.CONTRAST, threshold = 3,
                contrastRadius = 3, contrastX100 = 150, polarityAware = true),
            rule(2, 2, 600.0, -300.0, LayerRule.MotionField.Test.GAIN, threshold = 3, gain = 150)
        )
        val ids = runAll(set, s.xyp, s.ts)
        assertTrue(ids.count { it == 2 } > 0 && ids.count { it == 1 } > 0 && ids.count { it == 4 } > 0)
        val dir = File("build/layer-fixtures").also { it.mkdirs() }
        File(dir, "motion_field_layers.json").writeText(set.toJson())
        File(dir, "motion_field_points.csv").bufferedWriter().use { wr ->
            wr.write("t_us,x,y,p,layer\n")
            for (i in ids.indices) {
                val packed = s.xyp[i]
                wr.write("${s.ts[i]},${packed ushr 11},${(packed ushr 1) and 0x3FF},${packed and 1},${ids[i]}\n")
            }
        }
        assertNotNull(File(dir, "motion_field_points.csv").takeIf { it.length() > 0 })
    }

    @Test
    fun `a window judged on several threads gives the single-threaded ids`() {
        // three windows of ~112k events each (>= PARALLEL_MIN_EVENTS), every rule kind, all three motion tests,
        // windows without a motion (null) so the live-rule bits are not a straight copy of the rule list
        val parts = listOf(
            scene(31, points = 6_000, noise = 40_000), scene(32, points = 6_000, noise = 40_000, tOffsetUs = win),
            scene(33, points = 6_000, noise = 40_000, tOffsetUs = 2 * win)
        )
        val xyp = parts.flatMap { it.xyp.asList() }
        val ts = parts.flatMap { it.ts.asList() }
        val order = ts.indices.sortedBy { ts[it] }
        val x2 = IntArray(order.size) { xyp[order[it]] }
        val t2 = IntArray(order.size) { ts[order[it]] }
        assertTrue(x2.size >= 3 * LayerAssigner.PARALLEL_MIN_EVENTS)
        val v = longArrayOf(fp(600.0), fp(-300.0))
        val still = longArrayOf(0L, 0L)
        val background = LayerRule.MotionField.of(1, 1, win, 0L, listOf(v, v, v), threshold = 3, polarityAware = true)
        val contrast = LayerRule.MotionField.of(2, 4, win, 0L, listOf(still, v, null), test = LayerRule.MotionField.Test.CONTRAST, threshold = 2)
        val track = LayerRule.Track(id = 3, layerId = 6, keys = listOf(LayerRule.Key(0L, 200, 200, 500, 500)), holdUs = 3 * win)
        val objectField = LayerRule.MotionField.of(4, 2, win, 0L, listOf(v, null, v), test = LayerRule.MotionField.Test.GAIN, threshold = 3, polarityAware = true)
        val gainBlind = LayerRule.MotionField.of(5, 2, win, 0L, listOf(v, v, v), test = LayerRule.MotionField.Test.GAIN, threshold = 4)
        val noise = LayerRule.Noise(id = 6, layerId = 3, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8)
        val hot = LayerRule.PixelSet(id = 7, layerId = 7, cellSize = 16, cols = w / 16, rows = h / 16, cells = intArrayOf(5 * (w / 16) + 5), t0Us = 0L, t1Us = 3 * win)
        val set = LayerSet(0L).withLayer(EventLayer(1, "bg", 0)).withLayer(EventLayer(2, "obj", 0)).withLayer(EventLayer(3, "noise", 0))
            .withLayer(EventLayer(4, "contrast", 0)).withLayer(EventLayer(6, "track", 0)).withLayer(EventLayer(7, "hot", 0))
            .withRule(background).withRule(contrast).withRule(track).withRule(objectField).withRule(gainBlind).withRule(noise).withRule(hot)
        val one = runAll(set, x2, t2, parallelism = 1)
        assertArrayEquals(one, runAll(set, x2, t2, parallelism = 4))
        assertArrayEquals(one, runAll(set, x2, t2, chunk = 7_919, parallelism = 3))
        for (layer in intArrayOf(1, 2, 3, 4, 6, 7)) assertTrue("layer $layer appears", one.any { it == layer })
        // without a noise rule the verdict pass itself is split over the threads
        val noSurface = set.withRuleEnabled(6, false)
        assertArrayEquals(runAll(noSurface, x2, t2, parallelism = 1), runAll(noSurface, x2, t2, parallelism = 5))
        // the MLPF noise rule reads the whole 7x7 patch: the full halo of a band surface
        val mlpf = noSurface.withRule(LayerRule.Noise(id = 8, layerId = 3))
        val oneMlpf = runAll(mlpf, x2, t2, parallelism = 1)
        assertArrayEquals(oneMlpf, runAll(mlpf, x2, t2, parallelism = 4))
        assertArrayEquals(oneMlpf, runAll(mlpf, x2, t2, chunk = 50_000, parallelism = 2))
        assertTrue("MLPF noise appears", oneMlpf.any { it == 3 })
        // the small-window path (below PARALLEL_MIN_EVENTS) judges on the calling thread, the band surfaces still in use
        val small = scene(34, points = 400, noise = 2_000)
        assertArrayEquals(runAll(mlpf, small.xyp, small.ts, parallelism = 1), runAll(mlpf, small.xyp, small.ts, parallelism = 4))
    }

    @Test
    fun `withRuleFirst puts a background rule below every other rule`() {
        val track = LayerRule.Track(id = 7, layerId = 2, keys = listOf(LayerRule.Key(0L, 100, 100, 200, 200)), holdUs = win)
        val noise = LayerRule.Noise(id = 8, layerId = 3, model = LayerRule.Noise.BAF)
        val background = rule(9, 1, 600.0, -300.0)
        val set = set(track, noise).withRuleFirst(background)
        assertEquals(listOf(9, 7, 8), set.rules.map { it.id })
        // re-inserting moves it, nothing is duplicated
        assertEquals(listOf(9, 7, 8), set.withRuleFirst(background).rules.map { it.id })
        // where the tube and the background both match, the tube (later rule) wins
        val s = scene(35, points = 300, noise = 500)
        val ids = runAll(set, s.xyp, s.ts)
        for (i in ids.indices) {
            val x = s.xyp[i] ushr 11
            val y = (s.xyp[i] ushr 1) and 0x3FF
            if (ids[i] == 1) assertFalse("background event $i inside the tube", x in 100 until 200 && y in 100 until 200)
        }
        assertTrue(ids.any { it == 1 } && ids.any { it == 2 })
    }

    // ── velocity grid (model translation_grid, 2026-11-14): one velocity per cell per window ──

    private class GridScene(val xyp: IntArray, val ts: IntArray, val isScene: BooleanArray, val isLeft: BooleanArray)

    /** Rigid points on the left half at (vxL, vyL), on the right half at (vxR, vyR), plus uniform noise; time-sorted. */
    private fun twoRegionScene(
        seed: Int, points: Int = 3_000, perPoint: Int = 12, noise: Int = 20_000,
        vxL: Double = 600.0, vyL: Double = -300.0, vxR: Double = -400.0, vyR: Double = 250.0, tOffsetUs: Long = 0L
    ): GridScene {
        val rnd = Random(seed)
        val xyp = ArrayList<Int>()
        val ts = ArrayList<Long>()
        val scene = ArrayList<Boolean>()
        val left = ArrayList<Boolean>()
        repeat(points) { k ->
            val isLeft = k % 2 == 0
            // 80 px clear of the halves' border so a point never leaves its cell column (|v| dt <= 12 px)
            val x0 = if (isLeft) 80 + rnd.nextDouble() * (w / 2 - 160) else w / 2 + 80 + rnd.nextDouble() * (w / 2 - 160)
            val y0 = 80 + rnd.nextDouble() * (h - 160)
            val vx = if (isLeft) vxL else vxR
            val vy = if (isLeft) vyL else vyR
            repeat(perPoint) {
                val t = rnd.nextLong(win)
                val dt = (t - mid) * 1e-6
                val x = Math.round(x0 + vx * dt).toInt().coerceIn(0, w - 1)
                val y = Math.round(y0 + vy * dt).toInt().coerceIn(0, h - 1)
                xyp += (x shl 11) or (y shl 1) or rnd.nextInt(2)
                ts += t + tOffsetUs
                scene += true
                left += isLeft
            }
        }
        repeat(noise) {
            xyp += (rnd.nextInt(w) shl 11) or (rnd.nextInt(h) shl 1) or rnd.nextInt(2)
            ts += rnd.nextLong(win) + tOffsetUs
            scene += false
            left += false
        }
        val order = ts.indices.sortedBy { ts[it] }
        return GridScene(
            IntArray(order.size) { xyp[order[it]] }, IntArray(order.size) { ts[order[it]].toInt() },
            BooleanArray(order.size) { scene[order[it]] }, BooleanArray(order.size) { left[order[it]] }
        )
    }

    private val cellPx = 40

    /** A grid rule whose left-half cells move at [left] and right-half cells at [right] (fixed point), the same in every window. */
    private fun gridRule(
        id: Int, layer: Int, left: LongArray?, right: LongArray?, windows: Int = 1,
        test: LayerRule.MotionField.Test = LayerRule.MotionField.Test.SUPPORT, threshold: Int = 3,
        polarityAware: Boolean = false, contrastRadius: Int = 4, contrastX100: Int = 150
    ): LayerRule.MotionField {
        val cols = w / cellPx
        val rows = h / cellPx
        val p = LongArray(2 * cols * rows)
        for (cy in 0 until rows) for (cx in 0 until cols) {
            val v = (if (cx < cols / 2) left else right) ?: longArrayOf(0L, 0L)
            p[2 * (cy * cols + cx)] = v[0]
            p[2 * (cy * cols + cx) + 1] = v[1]
        }
        return LayerRule.MotionField.of(
            id, layer, win, 0L, List(windows) { p }, test, threshold, polarityAware = polarityAware,
            contrastRadius = contrastRadius, contrastX100 = contrastX100, gridCols = cols, gridRows = rows, cellPx = cellPx
        )
    }

    @Test
    fun `a velocity grid with one velocity in every cell judges exactly like translation2`() {
        val s = scene(41)
        val v = longArrayOf(fp(600.0), fp(-300.0))
        assertArrayEquals(
            runAll(set(rule(1, 1, 600.0, -300.0, threshold = 3)), s.xyp, s.ts),
            runAll(set(gridRule(1, 1, v, v, threshold = 3)), s.xyp, s.ts)
        )
        val contrastFlat = LayerRule.MotionField.of(1, 1, win, 0L, listOf(v), test = LayerRule.MotionField.Test.CONTRAST,
            threshold = 2, contrastRadius = 3, contrastX100 = 150, polarityAware = true)
        assertArrayEquals(
            runAll(set(contrastFlat), s.xyp, s.ts),
            runAll(set(gridRule(1, 1, v, v, test = LayerRule.MotionField.Test.CONTRAST, threshold = 2, polarityAware = true, contrastRadius = 3)), s.xyp, s.ts)
        )
    }

    @Test
    fun `each cell of a velocity grid warps its own events by its own velocity`() {
        val s = twoRegionScene(42)
        val a = longArrayOf(fp(600.0), fp(-300.0))
        val b = longArrayOf(fp(-400.0), fp(250.0))
        val left = BooleanArray(s.isScene.size) { s.isScene[it] && s.isLeft[it] }
        val right = BooleanArray(s.isScene.size) { s.isScene[it] && !s.isLeft[it] }
        val noise = BooleanArray(s.isScene.size) { !s.isScene[it] }
        val ids = runAll(set(gridRule(1, 1, a, b, threshold = 3)), s.xyp, s.ts)
        assertTrue("left pattern explained by its cells' velocity", share(ids, left, 1) > 0.8)
        assertTrue("right pattern explained by its cells' velocity", share(ids, right, 1) > 0.8)
        assertTrue("noise not explained", share(ids, noise, 1) < 0.05)
        // one velocity for the whole sensor explains one half only
        val flatA = runAll(set(LayerRule.MotionField.of(1, 1, win, 0L, listOf(a), threshold = 3)), s.xyp, s.ts)
        assertTrue(share(flatA, left, 1) > 0.8)
        assertTrue("the other half is spread out under the wrong velocity", share(flatA, right, 1) < 0.2)
        // swapped cells explain neither half
        val swapped = runAll(set(gridRule(1, 1, b, a, threshold = 3)), s.xyp, s.ts)
        assertTrue(share(swapped, left, 1) < 0.2 && share(swapped, right, 1) < 0.2)
    }

    @Test
    fun `a velocity grid round-trips, is judged identically on several threads, and a broken one is skipped`() {
        val a = longArrayOf(fp(600.0), fp(-300.0))
        val b = longArrayOf(fp(-400.0), fp(250.0))
        val g = gridRule(1, 1, a, b, windows = 3, threshold = 3, polarityAware = true)
        val withNull = LayerRule.MotionField.of(
            2, 2, win, 0L, listOf(null, LongArray(2 * g.cells) { if (it % 2 == 0) a[0] else a[1] }, null),
            gridCols = g.gridCols, gridRows = g.gridRows, cellPx = g.cellPx
        )
        val json = set(g, withNull).toJson()
        assertTrue(json.contains("\"translation_grid\"") && json.contains("\"cell_px\": 40"))
        val back = LayerSet.fromJson(json).rules.filterIsInstance<LayerRule.MotionField>()
        assertEquals(listOf(g, withNull), back)
        assertTrue(back.all { it.isGrid && it.windows == 3 && it.cells == (w / 40) * (h / 40) })
        // a grid model without its grid is skipped like an unknown model
        val noGrid = json.replace("\"grid\": [${g.gridCols}, ${g.gridRows}], ", "")
        assertTrue(noGrid != json && LayerSet.fromJson(noGrid).rules.none { it is LayerRule.MotionField })
        // threads: three windows of the two-region scene, >= PARALLEL_MIN_EVENTS each
        val parts = listOf(
            twoRegionScene(43, points = 6_000, noise = 40_000), twoRegionScene(44, points = 6_000, noise = 40_000, tOffsetUs = win),
            twoRegionScene(45, points = 6_000, noise = 40_000, tOffsetUs = 2 * win)
        )
        val xyp = parts.flatMap { it.xyp.asList() }
        val ts = parts.flatMap { it.ts.asList() }
        val order = ts.indices.sortedBy { ts[it] }
        val x2 = IntArray(order.size) { xyp[order[it]] }
        val t2 = IntArray(order.size) { ts[order[it]] }
        assertTrue(x2.size >= 3 * LayerAssigner.PARALLEL_MIN_EVENTS)
        // contrast only on the right half (zero velocity on the left), so the background keeps the left pattern
        val contrast = gridRule(3, 4, null, b, windows = 3, test = LayerRule.MotionField.Test.CONTRAST, threshold = 2)
        val many = set(g, contrast, LayerRule.Noise(id = 4, layerId = 3, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8))
        val one = runAll(many, x2, t2, parallelism = 1)
        assertArrayEquals(one, runAll(many, x2, t2, parallelism = 4))
        assertArrayEquals(one, runAll(many, x2, t2, chunk = 6_007, parallelism = 3))
        assertTrue(one.any { it == 1 } && one.any { it == 4 } && one.any { it == 3 })
    }

    @Test
    fun `velocity grid fixture for the PC predicate`() {
        val s = twoRegionScene(46)
        val a = longArrayOf(fp(600.0), fp(-300.0))
        val b = longArrayOf(fp(-400.0), fp(250.0))
        val set = set(
            gridRule(1, 1, a, b, threshold = 3),
            gridRule(3, 4, a, null, test = LayerRule.MotionField.Test.CONTRAST, threshold = 2, polarityAware = true, contrastRadius = 3),
            gridRule(2, 2, null, b, test = LayerRule.MotionField.Test.GAIN, threshold = 3)
        )
        val ids = runAll(set, s.xyp, s.ts)
        assertTrue(ids.count { it == 1 } > 0 && ids.count { it == 2 } > 0 && ids.count { it == 4 } > 0)
        val dir = File("build/layer-fixtures").also { it.mkdirs() }
        File(dir, "motion_grid_layers.json").writeText(set.toJson())
        File(dir, "motion_grid_points.csv").bufferedWriter().use { wr ->
            wr.write("t_us,x,y,p,layer\n")
            for (i in ids.indices) {
                val packed = s.xyp[i]
                wr.write("${s.ts[i]},${packed ushr 11},${(packed ushr 1) and 0x3FF},${packed and 1},${ids[i]}\n")
            }
        }
        assertTrue(File(dir, "motion_grid_points.csv").length() > 0)
    }
}
