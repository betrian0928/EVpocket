package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.random.Random

/**
 * The census of where each layer takes events: per layer and bin, the ids the engine's slice tap sees when the
 * recording plays through from the top, for stateless rules, MLPF and BAF noise (computed or read off the cache) and a
 * motion field; it holds while layers are hidden and goes stale when a rule changes.
 */
class LayerCensusTest {

    private val w = 1280
    private val h = 720
    private val win = 40_000L
    private val geometry = SensorGeometry(w, h)

    /** A pattern moving through [windows] windows of 40 ms over uniform noise, encoded as EVT3 (as in MlpfLogitCacheTest). */
    private fun scene(seed: Int, windows: Int = 3): File {
        val rnd = Random(seed)
        val xs = ArrayList<Int>()
        val tss = ArrayList<Long>()
        for (wi in 0 until windows) {
            val base = wi * win
            repeat(1_200) {
                val x0 = 80 + rnd.nextDouble() * (w - 160)
                val y0 = 80 + rnd.nextDouble() * (h - 160)
                repeat(14) {
                    val t = rnd.nextLong(win)
                    val dt = (t - win / 2) * 1e-6
                    xs += (Math.round(x0 + 600.0 * dt).toInt().coerceIn(0, w - 1) shl 11) or
                        (Math.round(y0 - 300.0 * dt).toInt().coerceIn(0, h - 1) shl 1) or rnd.nextInt(2)
                    tss += base + t
                }
            }
            repeat(6_000) {
                xs += (rnd.nextInt(w) shl 11) or (rnd.nextInt(h) shl 1) or rnd.nextInt(2)
                tss += base + rnd.nextLong(win)
            }
        }
        val order = tss.indices.sortedBy { tss[it] }
        val out = ByteArrayOutputStream()
        fun word(type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0xFFF)
            out.write(token and 0xFF)
            out.write((token ushr 8) and 0xFF)
        }
        var lastHi = -1
        var lastLo = -1
        var lastY = -1
        for (k in order) {
            val t = tss[k].toInt()
            val p = xs[k]
            val hi = (t ushr 12) and 0xFFF
            val lo = t and 0xFFF
            if (hi != lastHi) { word(0x8, hi); lastHi = hi; lastLo = -1 }
            if (lo != lastLo) { word(0x6, lo); lastLo = lo }
            val y = (p ushr 1) and 0x3FF
            if (y != lastY) { word(0x0, y); lastY = y }
            word(0x2, (p ushr 11) or ((p and 1) shl 11))
        }
        val dir = Files.createTempDirectory("census").toFile().also { it.deleteOnExit() }
        val header = "% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n".toByteArray(Charsets.US_ASCII)
        return File(dir, "scene.raw").apply { writeBytes(header + out.toByteArray()); deleteOnExit() }
    }

    /** A box, an MLPF and a BAF noise rule, a motion field when [motion]; layer 2 hidden. */
    private fun ruleSet(motion: Boolean, baf: Boolean = true): LayerSet {
        var set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(2, "噪声", 0, visible = false, kind = LayerKind.NOISE))
            .withLayer(EventLayer(5, "盒子", 0, visible = true))
        if (motion) {
            val v = longArrayOf(LayerRule.MotionField.fixedPoint(600.0), LayerRule.MotionField.fixedPoint(-300.0))
            set = set.withLayer(EventLayer(1, "背景", 0, visible = true, kind = LayerKind.BACKGROUND))
                .withRule(LayerRule.MotionField.of(1, 1, win, 0L, List(3) { v }, threshold = 3))
        }
        set = set.withRule(LayerRule.Noise(id = 2, layerId = 2, thresholdLogit128 = 0, t1Us = 90_000L))
            .withRule(LayerRule.BoxTime(5, 5, 300, 200, 700, 500, 20_000L, 100_000L))
        if (baf) {
            set = set.withLayer(EventLayer(3, "BAF", 0, visible = true, kind = LayerKind.NOISE))
                .withRule(LayerRule.Noise(id = 3, layerId = 3, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8, t0Us = 70_000L))
        }
        return set
    }

    /** Bins of the ids the engine's tap sees while it plays [raw] through from the top. */
    private fun engineBins(raw: File, index: Evt3TimeIndex, set: LayerSet, cache: MlpfLogitCache?, census: LayerCensus): Map<Int, IntArray> {
        val bins = HashMap<Int, IntArray>()
        val finished = CountDownLatch(1)
        val presenter = object : EventPresenter {
            override var timelineRate: Float = 1f
            override var presentationHold: Boolean = false
            override val colorByLayer: Boolean = false
            override fun start() {}
            override fun stop() {}
            override fun pushEventsBatch(xypBuf: IntArray, tsBuf: IntArray, count: Int, offset: Int, publishClock: Boolean, layerIds: IntArray?) {}
            override fun advanceEventClock(timestampUs: Int) {}
        }
        val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) {}
            override fun onFinished() { finished.countDown() }
        }, geometry = geometry)
        engine.index = index
        engine.layers = set
        engine.layersApplied = true
        engine.mlpfCache = cache
        engine.speed = 8f
        engine.sliceTap = object : PlaybackEngine.SliceTap {
            override fun onSegmentStart(anchorUs: Long) {}
            override fun onSlice(xyp: IntArray, ts: IntArray, layerIds: IntArray, offset: Int, count: Int, layers: LayerSet) {
                for (i in offset until offset + count) {
                    val b = ((ts[i] - census.startUs) / census.binUs).toInt()
                    bins.getOrPut(layerIds[i]) { IntArray(census.binCount) }[b]++
                }
            }
            override fun onSegmentEnd(flush: Boolean, complete: Boolean) {}
        }
        engine.play()
        assertTrue("playback finished", finished.await(60, TimeUnit.SECONDS))
        engine.stop()
        return bins
    }

    private fun assertSameBins(label: String, expected: Map<Int, IntArray>, census: LayerCensus) {
        for (id in census.layerIds()) {
            val want = expected[id] ?: IntArray(census.binCount)
            assertArrayEquals("$label, layer $id", want, census.counts(id))
            assertEquals("$label, layer $id total", want.sum().toLong(), census.total(id))
        }
        for (id in expected.keys) assertTrue("$label: layer $id is counted", id in census.layerIds())
    }

    @Test
    fun `the census counts the ids the engine shows playing through, computed or from the cache`() {
        val raw = scene(61)
        val index = Evt3TimeIndex.build(raw, 4_096L)!!
        val target = File(raw.parentFile, "scene.mlpf").also { it.deleteOnExit() }
        MlpfLogitCache.build(raw, index, geometry, target, 4)!!.use { cache ->
            for (motion in listOf(false, true)) for (fromCache in listOf(false, true)) {
                val set = ruleSet(motion)
                val label = "motion $motion, cache $fromCache"
                val census = LayerCensus.forIndex(set, index)
                assertEquals(Evt3EventHistogram.TICK_US, census.binUs)
                assertTrue(census.run(raw, index, geometry, if (fromCache) cache else null, parallelism = 4))
                assertTrue(census.complete)
                assertEquals(1f, census.progress, 0f)
                assertEquals(index.eventCount, census.counted)
                val expected = engineBins(raw, index, set, if (fromCache) cache else null, census)
                assertSameBins(label, expected, census)
                // Every rule takes events somewhere: the comparison is not between empty lanes.
                for (id in census.layerIds()) assertTrue("$label: layer $id has events", census.total(id) > 0)
            }
        }
    }

    @Test
    fun `a census holds while layers are hidden and goes stale when a rule changes`() {
        val set = ruleSet(motion = false)
        val index = Evt3TimeIndex.build(scene(62, windows = 1), 4_096L)!!
        val census = LayerCensus.forIndex(set, index)
        assertTrue(census.countsFor(set.withLayerVisible(2, true).withLayerVisible(5, false).withLayerRenamed(5, "x")))
        assertTrue(census.countsFor(set.solo(5)))
        // A disabled rule assigns nothing: disabling and dropping it are the same census.
        assertTrue(LayerCensus.forIndex(set.withRuleEnabled(3, false), index).countsFor(set.withoutRule(3)))
        assertFalse(census.countsFor(set.withoutRule(5)))
        assertFalse(census.countsFor(set.withRule(LayerRule.BoxTime(5, 5, 300, 200, 700, 501, 20_000L, 100_000L))))
        assertFalse(census.countsFor(set.withRuleEnabled(2, false)))
        assertEquals(listOf(0, 2, 3, 5), census.layerIds())
    }

    @Test
    fun `long recordings get coarser bins, at most MAX_BINS`() {
        val tick = Evt3EventHistogram.TICK_US
        val raw = scene(63, windows = 1)
        val index = Evt3TimeIndex.build(raw, 4_096L)!!
        val census = LayerCensus.forIndex(LayerSet(baseEventTsUs = 0L), index)
        assertEquals(0L, Math.floorMod(census.startUs, tick))
        assertTrue(census.endUs > index.lastEventUs)
        assertTrue(census.binCount <= LayerCensus.MAX_BINS)
        // No rule: everything is layer 0.
        assertTrue(census.run(raw, index, geometry))
        assertEquals(listOf(0), census.layerIds())
        assertEquals(index.eventCount, census.total(0))
    }

    /**
     * `-Dhandyevent.realRaw=<evt3.raw> -Dhandyevent.realSidecar=<layers.json>` (and `-Dhandyevent.realOut=<dir>` where
     * an MLPF cache of the RAW may be): times the census of a real recording, with the cache when there is one, and
     * prints each layer's share.
     */
    @Test
    fun `on a real recording the census covers every event`() {
        val rawPath = System.getProperty("handyevent.realRaw").orEmpty()
        val sidecarPath = System.getProperty("handyevent.realSidecar").orEmpty()
        org.junit.Assume.assumeTrue("set -Dhandyevent.realRaw and -Dhandyevent.realSidecar to run", rawPath.isNotEmpty() && sidecarPath.isNotEmpty())
        val raw = File(rawPath)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        val set = LayerSet.fromJson(File(sidecarPath).readText()).rebased(index.firstEventUs)
        val g = EvLayersCli.geometryOf(raw, null)
        val cacheDir = System.getProperty("handyevent.realOut").orEmpty().takeIf { it.isNotEmpty() }?.let { File(it) }
        val cache = MlpfLogitCache.open(MlpfLogitCache.fileFor(raw, cacheDir), raw, index, g)
        cache.use {
            val census = LayerCensus.forIndex(set, index)
            val started = System.nanoTime()
            assertTrue(census.run(raw, index, g, cache))
            val seconds = (System.nanoTime() - started) / 1e9
            assertEquals(index.eventCount, census.counted)
            assertEquals(index.eventCount, census.layerIds().sumOf { census.total(it) })
            println(
                String.format(
                    java.util.Locale.US, "%s: census of %d rules, %,d events, %d bins of %d us, cache %s: %.1f s (%.1f M ev/s)",
                    raw.name, census.rules.size, census.counted, census.binCount, census.binUs, if (cache != null) "yes" else "no",
                    seconds, census.counted / seconds / 1e6
                )
            )
            for (id in census.layerIds()) {
                println(String.format(java.util.Locale.US, "  layer %2d %-12s %,13d  %5.1f%%", id, set.layer(id)?.name ?: "原始", census.total(id), census.total(id) * 100.0 / census.counted))
            }
        }
    }

    /**
     * The decoder's timestamps are Ints and wrap after 2^31 us (~35.8 min): a recording that runs past that point (here
     * TIME_HIGH tokens every 4 s for 2^31 us, then events on both sides of it) is binned on, as the event counts are.
     */
    @Test
    fun `the census carries on past the decoder's 2^31 us timestamp wrap`() {
        val out = ByteArrayOutputStream()
        fun word(type: Int, payload: Int) {
            val token = (type shl 12) or (payload and 0xFFF)
            out.write(token and 0xFF)
            out.write((token ushr 8) and 0xFF)
        }
        val wrap = 1L shl 31
        var t = 0L
        while (t < wrap - 200_000L) {
            word(0x8, ((t ushr 12) and 0xFFF).toInt())
            t += 4_000_000L
        }
        val rnd = Random(65)
        var lastHi = -1
        var lastLo = -1
        var n = 0
        t = wrap - 150_000L
        while (t < wrap + 150_000L) {
            val hi = ((t ushr 12) and 0xFFF).toInt()
            val lo = (t and 0xFFF).toInt()
            if (hi != lastHi) { word(0x8, hi); lastHi = hi; lastLo = -1 }
            if (lo != lastLo) { word(0x6, lo); lastLo = lo }
            word(0x0, rnd.nextInt(h))
            word(0x2, rnd.nextInt(w))
            n++
            t += 1 + rnd.nextInt(30)
        }
        val dir = Files.createTempDirectory("census-wrap").toFile().also { it.deleteOnExit() }
        val header = "% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n".toByteArray(Charsets.US_ASCII)
        val raw = File(dir, "wrap.raw").apply { writeBytes(header + out.toByteArray()); deleteOnExit() }
        val index = Evt3TimeIndex.build(raw, 20_000L)!!
        assertEquals(n.toLong(), index.eventCount)
        assertTrue("the recording runs past 2^31 us", index.lastEventUs > wrap)
        val hist = Evt3EventHistogram.build(raw, index)!!
        val census = LayerCensus.forIndex(LayerSet(baseEventTsUs = index.firstEventUs), index)
        assertTrue(census.run(raw, index, geometry))
        val counts = census.counts(0)!!
        assertEquals(n.toLong(), counts.sum().toLong())
        // Bin for bin the same as the event counts, on both sides of the wrap.
        for (b in 0 until census.binCount) {
            val from = (census.startUs + b * census.binUs).toDouble()
            assertEquals("bin $b", hist.eventsBetween(from, from + census.binUs), counts[b].toDouble(), 1e-6)
        }
        val wrapBin = ((wrap - census.startUs) / census.binUs).toInt()
        assertTrue(counts.drop(wrapBin + 1).sum() > 0)
    }

    @Test
    fun `a cancelled census stops`() {
        val raw = scene(64)
        val index = Evt3TimeIndex.build(raw, 4_096L)!!
        val census = LayerCensus.forIndex(ruleSet(motion = false), index)
        var spans = 0
        assertFalse(census.run(raw, index, geometry, isCancelled = { ++spans > 2 }))
        assertFalse(census.complete)
        assertTrue(census.counted < index.eventCount)
    }
}
