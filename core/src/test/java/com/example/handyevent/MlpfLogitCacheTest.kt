package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.random.Random

/**
 * [MlpfLogitCache]: the stored logits equal one whole-sensor MLPF surface fed the whole stream; a cache that does not
 * belong to the RAW, its index, the sensor or the model is refused; and the [LayerAssigner] and the [PlaybackEngine]
 * give the same layer ids reading the cache as computing the verdicts, from the top of the file, after seeks, on the
 * span-parallel and the sequential decode, with and without a surface for a BAF rule, and in the window-delayed mode.
 */
class MlpfLogitCacheTest {

    private val w = SensorDefaults.CAM_W
    private val h = SensorDefaults.CAM_H
    private val geometry = SensorGeometry(w, h)
    private val win = 40_000L

    // ── A synthetic recording ─────────────────────────────────────────────

    private class Scene(val raw: File, val xyp: IntArray, val ts: IntArray)

    /**
     * A rigid pattern moving through [windows] windows of 40 ms plus uniform noise and a few events right of the
     * sensor (x 1,300: decoded, never in the surface), encoded as EVT3 the way `tools/aedat4_to_evt3.py` does.
     */
    private fun scene(seed: Int, windows: Int = 3, points: Int = 1_500, perPoint: Int = 16, noise: Int = 6_000): Scene {
        val rnd = Random(seed)
        val xs = ArrayList<Int>()
        val tss = ArrayList<Long>()
        for (wi in 0 until windows) {
            val base = wi * win
            repeat(points) {
                val x0 = 80 + rnd.nextDouble() * (w - 160)
                val y0 = 80 + rnd.nextDouble() * (h - 160)
                repeat(perPoint) {
                    val t = rnd.nextLong(win)
                    val dt = (t - win / 2) * 1e-6
                    xs += (Math.round(x0 + 600.0 * dt).toInt().coerceIn(0, w - 1) shl 11) or
                        (Math.round(y0 - 300.0 * dt).toInt().coerceIn(0, h - 1) shl 1) or rnd.nextInt(2)
                    tss += base + t
                }
            }
            repeat(noise) {
                xs += (rnd.nextInt(w) shl 11) or (rnd.nextInt(h) shl 1) or rnd.nextInt(2)
                tss += base + rnd.nextLong(win)
            }
            repeat(40) {
                xs += (1_300 shl 11) or (rnd.nextInt(h) shl 1) or rnd.nextInt(2)
                tss += base + rnd.nextLong(win)
            }
        }
        val order = tss.indices.sortedBy { tss[it] }
        val xyp = IntArray(order.size) { xs[order[it]] }
        val ts = IntArray(order.size) { tss[order[it]].toInt() }
        val out = ByteArrayOutputStream()
        fun word(type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0xFFF)
            out.write(token and 0xFF)
            out.write((token ushr 8) and 0xFF)
        }
        var lastHi = -1
        var lastLo = -1
        var lastY = -1
        for (i in xyp.indices) {
            val t = ts[i]
            val hi = (t ushr 12) and 0xFFF
            val lo = t and 0xFFF
            if (hi != lastHi) { word(0x8, hi); lastHi = hi; lastLo = -1 }
            if (lo != lastLo) { word(0x6, lo); lastLo = lo }
            val y = (xyp[i] ushr 1) and 0x3FF
            if (y != lastY) { word(0x0, y); lastY = y }
            word(0x2, (xyp[i] ushr 11) or ((xyp[i] and 1) shl 11))
        }
        val dir = Files.createTempDirectory("mlpf-cache").toFile().also { it.deleteOnExit() }
        val header = "% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n".toByteArray(Charsets.US_ASCII)
        val raw = File(dir, "scene.raw").apply { writeBytes(header + out.toByteArray()); deleteOnExit() }
        return Scene(raw, xyp, ts)
    }

    private fun index(raw: File, stepUs: Long = 4_096L): Evt3TimeIndex =
        Evt3TimeIndex.loadOrBuild(raw, stepUs)!!.also { Evt3TimeIndex.sidecarFor(raw).deleteOnExit() }

    private fun build(s: Scene, index: Evt3TimeIndex, parallelism: Int = 4, name: String = "scene.mlpf"): MlpfLogitCache {
        val target = File(s.raw.parentFile, name).also { it.deleteOnExit() }
        return MlpfLogitCache.build(s.raw, index, geometry, target, parallelism)!!
    }

    /** One whole-sensor surface fed every in-sensor event in stream order: the logit each event gets. */
    private fun reference(xyp: IntArray, ts: IntArray): ShortArray {
        val s = MlpfEventDenoiser(w, h)
        val out = ShortArray(xyp.size)
        for (i in xyp.indices) {
            val p = xyp[i]
            val x = p ushr 11
            val y = (p ushr 1) and 0x3FF
            if (x >= w || y >= h) continue
            out[i] = s.logitNumerator128(x, y, p and 1, ts[i]).toShort()
            s.absorb(x, y, p and 1, ts[i])
        }
        return out
    }

    private fun MlpfLogitCache.all(): ShortArray = ShortArray(eventCount.toInt()).also { read(0L, it.size, it) }

    // ── Rule sets ─────────────────────────────────────────────────────────

    /** Two MLPF rules (different thresholds and spans), a box over them, and a BAF rule when [baf]. */
    private fun noiseSet(baf: Boolean, motion: Boolean = false, windows: Int = 3): LayerSet {
        var set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(2, "噪声", 0, visible = false, kind = LayerKind.NOISE))
            .withLayer(EventLayer(4, "噪声 2", 0, visible = true, kind = LayerKind.NOISE))
            .withLayer(EventLayer(5, "盒子", 0, visible = true))
        if (motion) {
            val v = longArrayOf(LayerRule.MotionField.fixedPoint(600.0), LayerRule.MotionField.fixedPoint(-300.0))
            set = set.withLayer(EventLayer(1, "背景", 0, visible = true, kind = LayerKind.BACKGROUND))
                .withRule(LayerRule.MotionField.of(1, 1, win, 0L, List(windows) { v }, threshold = 3))
        }
        set = set.withRule(LayerRule.Noise(id = 2, layerId = 2, thresholdLogit128 = 0, t1Us = 70_000L))
            .withRule(LayerRule.Noise(id = 4, layerId = 4, thresholdLogit128 = -64, t0Us = 50_000L))
            .withRule(LayerRule.BoxTime(5, 5, 300, 200, 500, 400, 20_000L, 90_000L))
        if (baf) {
            set = set.withLayer(EventLayer(3, "BAF", 0, visible = true, kind = LayerKind.NOISE))
                .withRule(LayerRule.Noise(id = 3, layerId = 3, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8, t0Us = 80_000L))
        }
        return set
    }

    // ── The cache itself ──────────────────────────────────────────────────

    @Test
    fun `the cached logits equal one whole-sensor surface fed the whole stream`() {
        val s = scene(51)
        val index = index(s.raw)
        assertTrue("several spans: ${index.entryCount}", index.entryCount >= 20)
        val expected = reference(s.xyp, s.ts)
        assertTrue("the logits vary", expected.toSet().size > 50)
        for (parallelism in intArrayOf(1, 4, 24)) {
            build(s, index, parallelism, "p$parallelism.mlpf").use { cache ->
                assertEquals(s.xyp.size.toLong(), cache.eventCount)
                assertArrayEquals("parallelism $parallelism", expected, cache.all())
                assertEquals(MlpfLogitCache.expectedBytes(index), cache.sizeBytes)
                assertEquals(cache.sizeBytes, cache.file.length())
            }
        }
        // The span table: every span starts where a decode resumed at its entry starts.
        build(s, index).use { cache ->
            var k = -1
            var total = 0L
            Evt3ParallelDecoder(s.raw, index, 2).decode(Long.MIN_VALUE) { _, _, count ->
                assertEquals("span $k", total, cache.ordinalOf(k))
                assertEquals("span $k", count, cache.eventsOf(k))
                total += count
                k++
                true
            }
            assertEquals(index.entryCount, k)
            assertEquals(s.xyp.size.toLong(), total)
        }
    }

    @Test
    fun `an interrupted reader leaves the cache readable for every thread`() {
        val s = scene(53, windows = 1)
        val index = index(s.raw)
        build(s, index, name = "interrupt.mlpf").use { cache ->
            val expected = cache.all()
            // The engine interrupts its playback thread on every seek, maybe while it reads logits (a channel read
            // would then close the file for everyone).
            val got = ShortArray(expected.size)
            Thread.currentThread().interrupt()
            try {
                cache.read(0L, got.size, got)
            } finally {
                assertTrue("the interrupt is still pending", Thread.interrupted())
            }
            assertArrayEquals(expected, got)
            val again = ShortArray(expected.size)
            val reader = Thread { cache.read(0L, again.size, again) }
            reader.start()
            reader.join()
            assertArrayEquals(expected, again)
        }
    }

    @Test
    fun `a cache that belongs to another recording, index, sensor or file state is refused`() {
        val s = scene(52)
        val index = index(s.raw)
        val file = build(s, index).use { it.file }
        MlpfLogitCache.open(file, s.raw, index, geometry).use { assertNotNull(it) }
        assertNull("another sensor size", MlpfLogitCache.open(file, s.raw, index, SensorGeometry(640, 480)))
        assertNull("another index step", MlpfLogitCache.open(file, s.raw, Evt3TimeIndex.build(s.raw, 8_192L)!!, geometry))
        // The same length, one byte of the first event data changed.
        val other = File(s.raw.parentFile, "other.raw").apply { deleteOnExit() }
        s.raw.copyTo(other)
        RandomAccessFile(other, "rw").use { f ->
            val at = index.dataOffset + 7
            f.seek(at)
            val b = f.read()
            f.seek(at)
            f.write(b xor 0x01)
        }
        assertNull("another recording of the same length", MlpfLogitCache.open(file, other, index, geometry))
        // A truncated cache.
        val cut = File(s.raw.parentFile, "cut.mlpf").apply { deleteOnExit() }
        file.copyTo(cut)
        RandomAccessFile(cut, "rw").use { it.setLength(it.length() - 2) }
        assertNull("a truncated file", MlpfLogitCache.open(cut, s.raw, index, geometry))
        assertNull("no file", MlpfLogitCache.open(File(s.raw.parentFile, "missing.mlpf"), s.raw, index, geometry))
        assertEquals(File(s.raw.parentFile, "scene.mlpf").absoluteFile, MlpfLogitCache.fileFor(s.raw))
    }

    @Test
    fun `a cancelled build leaves nothing behind`() {
        val s = scene(53)
        val index = index(s.raw)
        val target = File(s.raw.parentFile, "cancelled.mlpf")
        var spans = 0
        val cache = MlpfLogitCache.build(s.raw, index, geometry, target, 4, isCancelled = { ++spans > 3 })
        assertNull(cache)
        assertFalse(target.exists())
        assertFalse(File(target.parentFile, target.name + ".tmp").exists())
    }

    // ── The assigner ──────────────────────────────────────────────────────

    /** Ids of the whole stream in chunks of [chunk] events: computed, or with the cache's logits. */
    private fun assignAll(set: LayerSet, xyp: IntArray, ts: IntArray, logits: ShortArray?, parallelism: Int, chunk: Int): IntArray {
        val a = LayerAssigner(set, w, h, parallelism, mlpfFromCache = logits != null)
        val ids = IntArray(xyp.size)
        if (a.isWindowStateful) {
            var written = 0
            val sink = LayerAssigner.Sink { _, _, got, off, n -> System.arraycopy(got, off, ids, written, n); written += n }
            var i = 0
            while (i < xyp.size) {
                val n = minOf(chunk, xyp.size - i)
                a.offer(xyp, ts, i, n, sink, logits)
                i += n
            }
            a.flush(sink)
            assertEquals(xyp.size, written)
        } else {
            var i = 0
            while (i < xyp.size) {
                val n = minOf(chunk, xyp.size - i)
                a.assign(xyp, ts, i, n, ids, logits)
                i += n
            }
        }
        return ids
    }

    @Test
    fun `the assigner gives the same ids reading the cache as computing the verdicts`() {
        val s = scene(54)
        val index = index(s.raw)
        build(s, index).use { cache ->
            val logits = cache.all()
            for (baf in listOf(false, true)) for (motion in listOf(false, true)) {
                val set = noiseSet(baf, motion)
                val computed = assignAll(set, s.xyp, s.ts, null, 4, 5_000)
                assertTrue("both MLPF rules fire (baf $baf, motion $motion)", computed.count { it == 2 } > 100 && computed.count { it == 4 } > 100)
                for (parallelism in intArrayOf(1, 4)) for (chunk in intArrayOf(700, 20_000)) {
                    assertArrayEquals(
                        "baf $baf, motion $motion, parallelism $parallelism, chunk $chunk",
                        computed, assignAll(set, s.xyp, s.ts, logits, parallelism, chunk)
                    )
                }
                val cached = LayerAssigner(set, w, h, mlpfFromCache = true)
                assertEquals("only a BAF rule needs the surface", baf, cached.isStateful)
            }
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun `an assigner fed from a cache refuses events without logits`() {
        val s = scene(55, windows = 1)
        LayerAssigner(noiseSet(baf = false), w, h, mlpfFromCache = true).assign(s.xyp, s.ts, 0, 100, IntArray(100))
    }

    // ── The engine ────────────────────────────────────────────────────────

    /** Records what one job presents (the engine calls [start] at the beginning of each job). */
    private class Recorder : EventPresenter {
        override var timelineRate: Float = 1f
        override var presentationHold: Boolean = false
        override val colorByLayer: Boolean = true          // ids on the A side too
        var n = 0
        var xyp = IntArray(1 shl 16)
        var ts = IntArray(1 shl 16)
        var ids = IntArray(1 shl 16)
        override fun start() { n = 0 }
        override fun stop() {}
        override fun pushEventsBatch(xypBuf: IntArray, tsBuf: IntArray, count: Int, offset: Int, publishClock: Boolean, layerIds: IntArray?) {
            if (n + count > xyp.size) {
                val cap = maxOf(n + count, xyp.size * 2)
                xyp = xyp.copyOf(cap)
                ts = ts.copyOf(cap)
                ids = ids.copyOf(cap)
            }
            System.arraycopy(xypBuf, offset, xyp, n, count)
            System.arraycopy(tsBuf, offset, ts, n, count)
            for (i in 0 until count) ids[n + i] = layerIds?.get(offset + i) ?: -1
            n += count
            onPush?.invoke(n)
        }
        /** Called on the playback thread after every push with the events presented so far in the job. */
        @Volatile var onPush: ((Int) -> Unit)? = null
        override fun advanceEventClock(timestampUs: Int) {}
        fun take() = Triple(xyp.copyOf(n), ts.copyOf(n), ids.copyOf(n))
    }

    private class Run(val engine: PlaybackEngine, val recorder: Recorder) {
        @Volatile var finished = CountDownLatch(1)
        @Volatile var frame = CountDownLatch(1)
        @Volatile var target = Long.MIN_VALUE
    }

    private fun engine(
        raw: File,
        index: Evt3TimeIndex,
        set: LayerSet,
        cache: MlpfLogitCache?,
        parallel: Boolean,
        applied: Boolean,
        sensor: SensorGeometry = geometry,
        ahead: Boolean = true
    ): Run {
        val recorder = Recorder()
        lateinit var run: Run
        val engine = PlaybackEngine(raw, recorder, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) {
                if (timestampUs == run.target) run.frame.countDown()
            }
            override fun onFinished() { run.finished.countDown() }
        }, geometry = sensor)
        run = Run(engine, recorder)
        engine.index = index
        engine.parallelDecode = parallel
        engine.layers = set
        engine.layersApplied = applied
        engine.mlpfCache = cache
        engine.judgeAhead = ahead
        engine.speed = 8f
        return run
    }

    private fun Run.playThrough(): Triple<IntArray, IntArray, IntArray> {
        finished = CountDownLatch(1)
        engine.play()
        assertTrue("playback finished", finished.await(60, TimeUnit.SECONDS))
        engine.pause()
        return recorder.take()
    }

    private fun Run.frameAt(targetUs: Long, prerollUs: Long): Triple<IntArray, IntArray, IntArray> {
        engine.framePrerollUs = prerollUs
        target = targetUs
        frame = CountDownLatch(1)
        engine.seekTo(targetUs)
        assertTrue("the frame at $targetUs finished", frame.await(60, TimeUnit.SECONDS))
        return recorder.take()
    }

    @Test
    fun `the engine plays the same ids judged ahead or slice by slice, with the cache or without, from the top and after seeks`() {
        val s = scene(56)
        val index = index(s.raw)
        build(s, index).use { cache ->
            for (baf in listOf(false, true)) for (motion in listOf(false, true)) for (parallel in listOf(true, false)) {
                val set = noiseSet(baf, motion)
                val label = "baf $baf, motion $motion, parallel decode $parallel"
                // The reference: the verdicts computed slice by slice by the playback thread's own assigner (before 2026-12-11).
                val reference = engine(s.raw, index, set, null, parallel, applied = false, ahead = false)
                val variants = listOf(
                    "computed ahead" to engine(s.raw, index, set, null, parallel, applied = false, ahead = true),
                    "cached ahead" to engine(s.raw, index, set, cache, parallel, applied = false, ahead = true),
                    "cached slice by slice" to engine(s.raw, index, set, cache, parallel, applied = false, ahead = false)
                )
                // Ids judged ahead need the spans and a set without a BAF rule or a motion field; elsewhere only the logits are.
                val idsAhead = parallel && !baf && !motion
                try {
                    val (rx, rt, ri) = reference.playThrough()
                    assertEquals("$label: every event once", s.xyp.size, rx.size)
                    assertTrue("$label: the MLPF rules fire", ri.count { it == 2 } > 100 && ri.count { it == 4 } > 100)
                    for ((name, run) in variants) {
                        val (kx, kt, ki) = run.playThrough()
                        assertArrayEquals("$label, $name", rx, kx)
                        assertArrayEquals("$label, $name", rt, kt)
                        assertArrayEquals("$label, $name", ri, ki)
                        val ahead = run.engine.judgedAheadEvents
                        if (idsAhead && name.endsWith("ahead")) assertEquals("$label, $name: every event judged ahead", s.xyp.size.toLong(), ahead)
                        else assertEquals("$label, $name: none judged ahead", 0L, ahead)
                    }
                    // Still frames after seeks: the warm-up (or none, with the cache and no BAF rule) and the event numbers.
                    for (target in longArrayOf(23_456L, 61_000L, 99_999L)) {
                        val a = reference.frameAt(target, prerollUs = 30_000L)
                        assertTrue("$label: frame at $target has events", a.first.size > 1_000)
                        for ((name, run) in variants) {
                            val b = run.frameAt(target, prerollUs = 30_000L)
                            assertArrayEquals("$label, $name: frame at $target", a.first, b.first)
                            assertArrayEquals("$label, $name: frame at $target", a.third, b.third)
                        }
                    }
                } finally {
                    reference.engine.stop()
                    variants.forEach { it.second.engine.stop() }
                }
            }
        }
    }

    @Test
    fun `an edit while playing is judged on the spot until the spans ahead catch up with it`() {
        val s = scene(59, windows = 4)
        val index = index(s.raw)
        val before = noiseSet(baf = false)
        // Another threshold for the first noise rule and the box moved and lengthened: every span already judged ahead
        // with the old set has stale ids.
        val after = before
            .withRuleReplaced(LayerRule.Noise(id = 2, layerId = 2, thresholdLogit128 = 64, t1Us = 70_000L))
            .withRuleReplaced(LayerRule.BoxTime(5, 5, 600, 100, 900, 500, 10_000L, 150_000L))
        val switchAt = s.xyp.size / 3
        fun edited(cache: MlpfLogitCache?, ahead: Boolean): Run {
            val run = engine(s.raw, index, before, cache, parallel = true, applied = false, ahead = ahead)
            var switched = false
            run.recorder.onPush = { n ->
                if (!switched && n >= switchAt) {
                    switched = true
                    run.engine.layers = after
                }
            }
            return run
        }
        build(s, index).use { cache ->
            val reference = edited(null, ahead = false)
            val variants = listOf("computed ahead" to edited(null, ahead = true), "cached ahead" to edited(cache, ahead = true))
            try {
                val (rx, rt, ri) = reference.playThrough()
                assertEquals(s.xyp.size, rx.size)
                // The edit took effect: the moved box has events after the switch.
                assertTrue("the new box", (switchAt until rx.size).count { i -> ri[i] == 5 && (rx[i] ushr 11) >= 600 } > 50)
                for ((name, run) in variants) {
                    val (kx, kt, ki) = run.playThrough()
                    assertArrayEquals(name, rx, kx)
                    assertArrayEquals(name, rt, kt)
                    assertArrayEquals(name, ri, ki)
                    // Judged ahead before the edit and again after it (the spans the stage judged with the old set in
                    // between, how many depends on how far ahead it was, were judged on the spot).
                    val ahead = run.engine.judgedAheadEvents
                    assertTrue("$name: judged ahead before and after the edit ($ahead)", ahead > switchAt && ahead <= s.xyp.size)
                }
            } finally {
                reference.engine.stop()
                variants.forEach { it.second.engine.stop() }
            }
        }
    }

    @Test
    fun `the B view hides the same events with the cache`() {
        val s = scene(57)
        val index = index(s.raw)
        build(s, index).use { cache ->
            val set = noiseSet(baf = true)
            val computed = engine(s.raw, index, set, null, parallel = true, applied = true)
            val cached = engine(s.raw, index, set, cache, parallel = true, applied = true)
            try {
                val a = computed.playThrough()
                val b = cached.playThrough()
                assertTrue("the hidden noise layer took events", a.first.size < s.xyp.size)
                assertArrayEquals(a.first, b.first)
                assertArrayEquals(a.third, b.third)
                assertEquals(computed.engine.layerStats.kept, cached.engine.layerStats.kept)
            } finally {
                computed.engine.stop()
                cached.engine.stop()
            }
        }
    }

    @Test
    fun `the engine reads its verdicts off the cache`() {
        // A cache whose every logit is -600, below any threshold: every in-sensor event in the rule's span becomes
        // noise, which only happens if the engine reads the file instead of computing.
        val s = scene(58)
        val index = index(s.raw)
        val doctored = File(s.raw.parentFile, "doctored.mlpf").apply { deleteOnExit() }
        build(s, index).use { it.file.copyTo(doctored, overwrite = true) }
        val dataStart = MlpfLogitCache.HEADER_BYTES + 8L * (index.entryCount + 2)
        RandomAccessFile(doctored, "rw").use { f ->
            val bytes = ByteArray((f.length() - dataStart).toInt())
            for (i in bytes.indices step 2) {
                bytes[i] = (-600 and 0xFF).toByte()
                bytes[i + 1] = ((-600 shr 8) and 0xFF).toByte()
            }
            f.seek(dataStart)
            f.write(bytes)
        }
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(2, "噪声", 0, visible = true, kind = LayerKind.NOISE))
            .withRule(LayerRule.Noise(id = 2, layerId = 2, thresholdLogit128 = -500))
        MlpfLogitCache.open(doctored, s.raw, index, geometry)!!.use { cache ->
            val run = engine(s.raw, index, set, cache, parallel = true, applied = false)
            try {
                val (xyp, _, ids) = run.playThrough()
                for (i in xyp.indices) {
                    val inside = (xyp[i] ushr 11) < w
                    assertEquals("event $i", if (inside) 2 else 0, ids[i])
                }
            } finally {
                run.engine.stop()
            }
        }
        // Computed, the same rule leaves most events alone.
        val run = engine(s.raw, index, set, null, parallel = true, applied = false)
        try {
            val (_, _, ids) = run.playThrough()
            assertTrue(ids.count { it == 2 } < ids.size / 2)
        } finally {
            run.engine.stop()
        }
    }

    // ── A real recording (opt-in) ─────────────────────────────────────────

    /**
     * `-Dhandyevent.realRaw=<evt3.raw>` (and optionally `-Dhandyevent.realOut=<dir>` for the cache): builds or opens
     * the recording's cache there and compares the engine's still frames with and without it, ids included, at a few
     * points of the recording, with the phone's automatic noise rule (MLPF, threshold 0) on the whole recording and a
     * BAF rule on its second half.
     */
    @Test
    fun `on a real recording the engine's frames are the same with the cache`() {
        val rawPath = System.getProperty("handyevent.realRaw").orEmpty()
        assumeTrue("set -Dhandyevent.realRaw to run", rawPath.isNotEmpty())
        val raw = File(rawPath)
        val outDir = System.getProperty("handyevent.realOut").orEmpty().ifEmpty { "build/real-data" }.let { File(it) }
        val g = EvLayersCli.geometryOf(raw, null)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val target = MlpfLogitCache.fileFor(raw, outDir)
        val started = System.nanoTime()
        val cache = MlpfLogitCache.open(target, raw, index, g)
            ?: MlpfLogitCache.build(raw, index, g, target)!!
        val buildS = (System.nanoTime() - started) / 1e9
        val base = index.firstEventUs
        val half = index.durationUs / 2
        val set = LayerSet(baseEventTsUs = base)
            .withLayer(EventLayer(2, "噪声", 0, visible = false, kind = LayerKind.NOISE))
            .withLayer(EventLayer(3, "BAF", 0, visible = true, kind = LayerKind.NOISE))
            .withRule(LayerRule.Noise(id = 2, layerId = 2, thresholdLogit128 = 0))
            .withRule(LayerRule.Noise(id = 3, layerId = 3, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8, t0Us = half))
        val report = StringBuilder()
        report.append(String.format(Locale.US, "%s: %,d events, cache %.1f MB, opened or built in %.1f s%n", raw.name, cache.eventCount, cache.sizeBytes / 1e6, buildS))
        cache.use {
            for (frac in doubleArrayOf(0.1, 0.5, 0.94)) {
                val at = base + (index.durationUs * frac).toLong()
                // Slice by slice on the playback thread (the reference), with the logits computed ahead, and from the cache.
                val reference = engine(raw, index, set, null, parallel = true, applied = false, sensor = g, ahead = false)
                val computed = engine(raw, index, set, null, parallel = true, applied = false, sensor = g)
                val cached = engine(raw, index, set, it, parallel = true, applied = false, sensor = g)
                try {
                    val t0 = System.nanoTime()
                    val r = reference.frameAt(at, prerollUs = 100_000L)
                    val t1 = System.nanoTime()
                    val a = computed.frameAt(at, prerollUs = 100_000L)
                    val t2 = System.nanoTime()
                    val b = cached.frameAt(at, prerollUs = 100_000L)
                    val t3 = System.nanoTime()
                    assertTrue("frame at $at has events", r.first.size > 10_000)
                    assertArrayEquals("events at $at, computed ahead", r.first, a.first)
                    assertArrayEquals("ids at $at, computed ahead", r.third, a.third)
                    assertArrayEquals("events at $at, cached", r.first, b.first)
                    assertArrayEquals("ids at $at, cached", r.third, b.third)
                    val noise = b.third.count { id -> id == 2 }
                    report.append(
                        String.format(
                            Locale.US, "  %.3f s: %,d events, %.1f %% MLPF noise, %,d BAF; slice by slice %.2f s, computed ahead %.2f s, cached %.2f s%n",
                            (at - base) / 1e6, r.first.size, 100.0 * noise / r.first.size, b.third.count { id -> id == 3 },
                            (t1 - t0) / 1e9, (t2 - t1) / 1e9, (t3 - t2) / 1e9
                        )
                    )
                } finally {
                    reference.engine.stop()
                    computed.engine.stop()
                    cached.engine.stop()
                }
            }
        }
        outDir.mkdirs()
        File(outDir, raw.nameWithoutExtension + "_mlpf_cache_parity.txt").writeText(report.toString())
        println(report)
    }
}
