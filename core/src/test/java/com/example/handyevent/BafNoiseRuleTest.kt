package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import kotlin.random.Random

/**
 * The background-activity filter as a second noise model ([LayerRule.Noise.BAF]): an event is
 * noise when fewer than `minSupport` neighbours within `radius` fired in the last `dtTicks`
 * surface ticks (1,024 µs). It reads the MLPF's surface, so it shares warm-up, seek and chunking
 * behaviour with the MLPF verdict, and the PC port is checked on a written fixture.
 */
class BafNoiseRuleTest {

    private val w = SensorDefaults.CAM_W
    private val h = SensorDefaults.CAM_H

    private class Stream {
        val xyp = ArrayList<Int>()
        val ts = ArrayList<Int>()
        fun add(x: Int, y: Int, p: Int, t: Int) {
            xyp += (x shl 11) or (y shl 1) or p
            ts += t
        }
        fun arrays(): Pair<IntArray, IntArray> {
            val order = ts.indices.sortedBy { ts[it] }
            return IntArray(order.size) { xyp[order[it]] } to IntArray(order.size) { ts[order[it]] }
        }
    }

    private fun bafSet(radius: Int = 1, dt: Int = 8, minSupport: Int = 1, visible: Boolean = false) = LayerSet(baseEventTsUs = 0L)
        .withLayer(EventLayer(1, "噪声", 0, visible = visible, kind = LayerKind.NOISE))
        .withRule(LayerRule.Noise(id = 1, layerId = 1, model = LayerRule.Noise.BAF, radius = radius, dtTicks = dt, minSupport = minSupport))

    private fun assignAll(set: LayerSet, xyp: IntArray, ts: IntArray, chunk: Int = Int.MAX_VALUE): IntArray {
        val a = LayerAssigner(set, w, h)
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
    fun `an isolated event is noise, a recently supported one is signal, an old neighbour does not count`() {
        val s = Stream()
        s.add(200, 200, 1, 10_000)                       // neighbour of (201, 200)
        s.add(201, 200, 1, 12_000)                       // 2 ms later: supported (2 ticks ≤ 8)
        s.add(600, 400, 0, 20_000)                       // nothing near it
        s.add(300, 300, 1, 30_000)                       // neighbour of (301, 300) …
        s.add(301, 300, 1, 30_000 + 9 * 1024 + 100)      // … but 9 ticks later: too old for dt 8
        s.add(500, 100, 1, 40_000)                       // two pixels away from (502, 100)
        s.add(502, 100, 1, 41_000)                       // radius 1 misses it, radius 2 catches it
        val (xyp, ts) = s.arrays()
        val r1 = assignAll(bafSet(radius = 1, dt = 8), xyp, ts)
        assertArrayEquals(intArrayOf(1, 0, 1, 1, 1, 1, 1), r1)
        val r2 = assignAll(bafSet(radius = 2, dt = 8), xyp, ts)
        assertArrayEquals(intArrayOf(1, 0, 1, 1, 1, 1, 0), r2)
        val r1dt9 = assignAll(bafSet(radius = 1, dt = 9), xyp, ts)
        assertEquals("with dt 9 the 9-tick-old neighbour counts", 0, r1dt9[4])
    }

    @Test
    fun `min support counts neighbours`() {
        val s = Stream()
        s.add(100, 100, 1, 1_000)
        s.add(101, 101, 1, 1_100)
        s.add(100, 101, 1, 1_200)                        // supported by two
        val (xyp, ts) = s.arrays()
        assertEquals(0, assignAll(bafSet(minSupport = 2), xyp, ts)[2])
        assertEquals(1, assignAll(bafSet(minSupport = 3), xyp, ts)[2])
    }

    private fun randomStream(seed: Int, events: Int, spanUs: Int): Pair<IntArray, IntArray> {
        val rnd = Random(seed)
        val s = Stream()
        repeat(events) {
            if (rnd.nextInt(10) < 7) s.add(100 + rnd.nextInt(40), 100 + rnd.nextInt(40), rnd.nextInt(2), rnd.nextInt(spanUs))
            else s.add(rnd.nextInt(w), rnd.nextInt(h), rnd.nextInt(2), rnd.nextInt(spanUs))
        }
        return s.arrays()
    }

    @Test
    fun `chunking does not change the verdicts and a warm-up of one MLPF memory reproduces the run from the start`() {
        val (xyp, ts) = randomStream(3, 40_000, 400_000)
        val set = bafSet(radius = 1, dt = 8)
        val whole = assignAll(set, xyp, ts)
        assertArrayEquals(whole, assignAll(set, xyp, ts, chunk = 999))
        val cut = 200_000
        var from = 0
        while (from < ts.size && ts[from] < cut) from++
        var warmFrom = 0
        val a = LayerAssigner(set, w, h)
        while (warmFrom < ts.size && ts[warmFrom] < cut - a.warmUpUs) warmFrom++
        a.warmUp(xyp, ts, warmFrom, from - warmFrom)
        val tail = IntArray(xyp.size)
        a.assign(xyp, ts, from, xyp.size - from, tail)
        assertArrayEquals(whole.copyOfRange(from, whole.size), tail.copyOfRange(from, tail.size))
        assertTrue(whole.count { it == 1 } > 0 && whole.count { it == 0 } > 0)
    }

    @Test
    fun `both models share one surface and the later rule wins`() {
        val (xyp, ts) = randomStream(5, 20_000, 300_000)
        val both = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "BAF", 0, visible = false, kind = LayerKind.NOISE))
            .withLayer(EventLayer(2, "MLPF", 0, visible = false, kind = LayerKind.NOISE))
            .withRule(LayerRule.Noise(id = 1, layerId = 1, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8))
            .withRule(LayerRule.Noise(id = 2, layerId = 2))
        val ids = assignAll(both, xyp, ts)
        val baf = assignAll(bafSet(), xyp, ts)
        val mlpf = assignAll(LayerSet(0L).withLayer(EventLayer(2, "MLPF", 0, visible = false, kind = LayerKind.NOISE)).withRule(LayerRule.Noise(id = 2, layerId = 2)), xyp, ts)
        for (i in ids.indices) {
            val expected = if (mlpf[i] == 2) 2 else if (baf[i] == 1) 1 else 0
            assertEquals("event $i", expected, ids[i])
        }
    }

    @Test
    fun `the sidecar keeps a BAF rule and refuses bad parameters`() {
        val set = bafSet(radius = 2, dt = 3, minSupport = 2)
        val json = set.toJson()
        assertTrue(json.contains("\"model\": \"baf\""))
        assertTrue(json.contains("\"radius\": 2, \"dt_ticks\": 3, \"min_support\": 2"))
        assertEquals(set, LayerSet.fromJson(json))
        val mlpf = LayerSet(0L).withRule(LayerRule.Noise(id = 1, layerId = 1))
        assertTrue(!mlpf.toJson().contains("dt_ticks"))
        assertEquals(mlpf, LayerSet.fromJson(mlpf.toJson()))
        for (bad in listOf({ LayerRule.Noise(1, 1, model = "other") }, { LayerRule.Noise(1, 1, model = LayerRule.Noise.BAF, radius = 4) },
            { LayerRule.Noise(1, 1, model = LayerRule.Noise.BAF, dtTicks = 65) }, { LayerRule.Noise(1, 1, model = LayerRule.Noise.BAF, minSupport = 0) })) {
            try {
                bad()
                fail("bad parameters must be refused")
            } catch (_: IllegalArgumentException) {
            }
        }
    }

    @Test
    fun `fixture for the PC predicate`() {
        val (xyp, ts) = randomStream(11, 30_000, 300_000)
        val set = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "BAF r1", 0, visible = false, kind = LayerKind.NOISE))
            .withLayer(EventLayer(2, "BAF r2", 0, visible = false, kind = LayerKind.NOISE))
            .withRule(LayerRule.Noise(id = 1, layerId = 1, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8))
            .withRule(LayerRule.Noise(id = 2, layerId = 2, model = LayerRule.Noise.BAF, radius = 2, dtTicks = 2, minSupport = 2))
        val ids = assignAll(set, xyp, ts)
        val dir = File("build/layer-fixtures").also { it.mkdirs() }
        File(dir, "baf_noise_layers.json").writeText(set.toJson())
        File(dir, "baf_noise_points.csv").bufferedWriter().use { wr ->
            wr.write("t_us,x,y,p,layer\n")
            for (i in ids.indices) {
                val packed = xyp[i]
                wr.write("${ts[i]},${packed ushr 11},${(packed ushr 1) and 0x3FF},${packed and 1},${ids[i]}\n")
            }
        }
        assertTrue(ids.count { it == 1 } > 0 && ids.count { it == 2 } > 0)
    }
}
