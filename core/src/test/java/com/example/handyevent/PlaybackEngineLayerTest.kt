package com.example.handyevent

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.random.Random

/**
 * [PlaybackEngine] driven on the JVM through a fake [EventPresenter]: with a motion-field set the
 * engine takes the window-delayed path (every slice is buffered, judged when its window is
 * complete, flushed at the end of the file), and what reaches the presenter must be every event
 * exactly once, in stream order, with the ids a standalone [LayerAssigner] gives the same events.
 */
class PlaybackEngineLayerTest {

    private val w = SensorDefaults.CAM_W
    private val h = SensorDefaults.CAM_H
    private val win = 40_000L

    /** EVT3 words for time-sorted events, as `tools/aedat4_to_evt3.py` encodes them. */
    private fun encodeRaw(xyp: IntArray, ts: IntArray): File {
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
        val header = "% evt 3.0\n% format EVT3;height=720;width=1280\n% end\n".toByteArray(Charsets.US_ASCII)
        return File.createTempFile("engine-layers", ".raw").apply {
            deleteOnExit()
            writeBytes(header + out.toByteArray())
        }
    }

    /** A rigid pattern moving at (vx, vy) px/s through [windows] consecutive windows, plus uniform noise. */
    private fun scene(seed: Int, windows: Int, points: Int = 1_500, perPoint: Int = 16, noise: Int = 6_000, vx: Double = 600.0, vy: Double = -300.0): Pair<IntArray, IntArray> {
        val rnd = Random(seed)
        val xyp = ArrayList<Int>()
        val ts = ArrayList<Long>()
        for (wi in 0 until windows) {
            val base = wi * win
            repeat(points) {
                val x0 = 80 + rnd.nextDouble() * (w - 160)
                val y0 = 80 + rnd.nextDouble() * (h - 160)
                repeat(perPoint) {
                    val t = rnd.nextLong(win)
                    val dt = (t - win / 2) * 1e-6
                    xyp += (Math.round(x0 + vx * dt).toInt().coerceIn(0, w - 1) shl 11) or (Math.round(y0 + vy * dt).toInt().coerceIn(0, h - 1) shl 1) or rnd.nextInt(2)
                    ts += base + t
                }
            }
            repeat(noise) {
                xyp += (rnd.nextInt(w) shl 11) or (rnd.nextInt(h) shl 1) or rnd.nextInt(2)
                ts += base + rnd.nextLong(win)
            }
        }
        val order = ts.indices.sortedBy { ts[it] }
        return IntArray(order.size) { xyp[order[it]] } to IntArray(order.size) { ts[order[it]].toInt() }
    }

    private class FakePresenter : EventPresenter {
        override var timelineRate: Float = 1f
        override var presentationHold: Boolean = false
        override val colorByLayer: Boolean = true          // so the engine asks for ids even on the A side
        val xyp = ArrayList<Int>()
        val ts = ArrayList<Int>()
        val ids = ArrayList<Int>()
        var batches = 0
        var started = 0
        override fun start() { started++ }
        override fun stop() {}
        override fun pushEventsBatch(xypBuf: IntArray, tsBuf: IntArray, count: Int, offset: Int, publishClock: Boolean, layerIds: IntArray?) {
            batches++
            for (i in offset until offset + count) {
                xyp += xypBuf[i]
                ts += tsBuf[i]
                ids += (layerIds?.get(i) ?: -1)
            }
        }
        override fun advanceEventClock(timestampUs: Int) {}
    }

    private fun motionSet(windows: Int, visibleBase: Boolean = true): LayerSet {
        val v = longArrayOf(LayerRule.MotionField.fixedPoint(600.0), LayerRule.MotionField.fixedPoint(-300.0))
        return LayerSet(baseEventTsUs = 0L, baseVisible = visibleBase)
            .withLayer(EventLayer(1, "背景", 0, visible = true, kind = LayerKind.BACKGROUND))
            .withLayer(EventLayer(3, "噪声", 0, visible = true, kind = LayerKind.NOISE))
            .withRule(LayerRule.MotionField.of(1, 1, win, 0L, List(windows) { v }, threshold = 3))
            .withRule(LayerRule.Noise(id = 3, layerId = 3, model = LayerRule.Noise.BAF, radius = 1, dtTicks = 8))
    }

    @Test
    fun `a motion-field set is played through the window-delayed path - every event once, in order, with the assigner's ids`() {
        val windows = 3
        val (xyp, ts) = scene(31, windows)
        val raw = encodeRaw(xyp, ts)
        val set = motionSet(windows)
        val presenter = FakePresenter()
        val latch = CountDownLatch(1)
        val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) {}
            override fun onFinished() { latch.countDown() }
        })
        engine.layers = set
        engine.layersApplied = true
        engine.speed = 8f
        engine.play()
        assertTrue("playback finished", latch.await(30, TimeUnit.SECONDS))
        engine.stop()
        assertEquals("every event presented exactly once", xyp.size, presenter.xyp.size)
        assertArrayEquals(ts, presenter.ts.toIntArray())
        assertArrayEquals(xyp, presenter.xyp.toIntArray())
        // The same events through a standalone assigner, one window late, give the same ids.
        val a = LayerAssigner(set, w, h)
        val expected = IntArray(xyp.size)
        var written = 0
        val sink = LayerAssigner.Sink { _, _, ids, off, n -> System.arraycopy(ids, off, expected, written, n); written += n }
        a.offer(xyp, ts, 0, xyp.size, sink)
        a.flush(sink)
        assertEquals(xyp.size, written)
        assertArrayEquals(expected, presenter.ids.toIntArray())
        // Both stateful kinds took part (the BAF rule comes last, so it overrides the motion verdict where it fires).
        assertTrue("the motion field explained a share", expected.count { it == 1 } > xyp.size / 10)
        assertTrue("the BAF took some noise", expected.count { it == 3 } > 0)
        assertTrue("one batch per completed window at least", presenter.batches >= windows)
    }

    @Test
    fun `hidden layers are compacted away on the buffered path and the counters agree`() {
        val windows = 2
        val (xyp, ts) = scene(32, windows)
        val raw = encodeRaw(xyp, ts)
        val set = motionSet(windows).withLayerVisible(1, false)        // hide the background layer
        val presenter = FakePresenter()
        val latch = CountDownLatch(1)
        val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) {}
            override fun onFinished() { latch.countDown() }
        })
        engine.layers = set
        engine.layersApplied = true
        engine.speed = 8f
        engine.play()
        assertTrue(latch.await(30, TimeUnit.SECONDS))
        engine.stop()
        assertTrue(presenter.ids.none { it == 1 })
        assertEquals(xyp.size.toLong(), engine.layerStats.input)
        assertEquals(presenter.xyp.size.toLong(), engine.layerStats.kept)
        assertTrue(engine.layerStats.removed > 0)
    }

    @Test
    fun `with an index the spans decode on the pool and the presentation is the same`() {
        val windows = 3
        val (xyp, ts) = scene(32, windows)
        val raw = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(raw, stepUs = 4_096L)!!
        Evt3TimeIndex.sidecarFor(raw).deleteOnExit()
        assertTrue("several spans: ${index.entryCount}", index.entryCount >= 10)
        val set = motionSet(windows)
        fun play(parallel: Boolean): FakePresenter {
            val presenter = FakePresenter()
            val latch = CountDownLatch(1)
            val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
                override fun onPosition(timestampUs: Long) {}
                override fun onFinished() { latch.countDown() }
            })
            engine.index = index
            engine.parallelDecode = parallel
            engine.layers = set
            engine.layersApplied = true
            engine.speed = 8f
            engine.play()
            assertTrue("playback finished", latch.await(30, TimeUnit.SECONDS))
            engine.stop()
            return presenter
        }
        val spans = play(true)
        val blocks = play(false)
        assertEquals("every event presented exactly once", xyp.size, spans.xyp.size)
        assertArrayEquals(xyp, spans.xyp.toIntArray())
        assertArrayEquals(ts, spans.ts.toIntArray())
        assertArrayEquals("the same ids as the sequential decode", blocks.ids.toIntArray(), spans.ids.toIntArray())
        assertTrue(spans.ids.any { it == 1 })
    }

    /** A presenter whose next push stalls for [stallNs] and ignores interrupts meanwhile, as a busy pool or a slow screen can. */
    private class StallingPresenter(private val stallNs: Long) : EventPresenter {
        override var timelineRate: Float = 1f
        override var presentationHold: Boolean = false
        override val colorByLayer: Boolean = false
        @Volatile var stallNext = false
        /** Stall once at the first batch that starts at or after this time. */
        @Volatile var stallFromUs = Int.MAX_VALUE
        override fun start() {}
        override fun stop() {}
        override fun pushEventsBatch(xypBuf: IntArray, tsBuf: IntArray, count: Int, offset: Int, publishClock: Boolean, layerIds: IntArray?) {
            if (count > 0 && tsBuf[offset] >= stallFromUs) {
                stallFromUs = Int.MAX_VALUE
                stallNext = true
            }
            if (stallNext) {
                stallNext = false
                val until = System.nanoTime() + stallNs
                while (System.nanoTime() < until) {
                    try {
                        Thread.sleep(5)
                    } catch (_: InterruptedException) {
                        // a stall that does not end on an interrupt
                    }
                }
            }
        }
        override fun advanceEventClock(timestampUs: Int) {}
    }

    @Test
    fun `a frame is ready only once its job has presented it, and the report says so`() {
        val (xyp, ts) = scene(51, windows = 4)
        val raw = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(raw, stepUs = 4_096L)!!
        Evt3TimeIndex.sidecarFor(raw).deleteOnExit()
        val reports = java.util.concurrent.LinkedBlockingQueue<Pair<Long, Boolean>>()
        lateinit var engine: PlaybackEngine
        engine = PlaybackEngine(raw, FakePresenter(), object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) { reports.add(timestampUs to engine.frameReady) }
            override fun onFinished() {}
        })
        engine.index = index
        assertFalse("no frame yet", engine.frameReady)
        engine.seekTo(100_000L)
        assertFalse("a frame job has just started", engine.frameReady)
        val (t, ready) = reports.poll(10, TimeUnit.SECONDS)!!
        assertEquals(100_000L, t)
        assertTrue("the report comes with the frame complete", ready)
        engine.refreshFrame()
        assertFalse("a refresh empties the activity map again", engine.frameReady)
        assertEquals(100_000L, reports.poll(10, TimeUnit.SECONDS)!!.first)
        assertTrue(engine.frameReady)
        engine.stop()
    }

    @Test
    fun `a stalled job that outlives its stop leaves the frame to the job that replaced it`() {
        // Job A stalls for 1.6 s in its first push, ignoring the interrupt, so the next seek's one-second join gives
        // up and job B runs and completes meanwhile. With one shared "running" flag A then woke up into B's run,
        // presented its own frame and reported it, and the position ended at A's target (2026-11-28: taps on the PC
        // found the activity map of the wrong frame).
        val (xyp, ts) = scene(52, windows = 5)
        val raw = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(raw, stepUs = 4_096L)!!
        Evt3TimeIndex.sidecarFor(raw).deleteOnExit()
        val presenter = StallingPresenter(stallNs = 1_600_000_000L)
        val reports = java.util.concurrent.CopyOnWriteArrayList<Long>()
        val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) { reports += timestampUs }
            override fun onFinished() {}
        })
        engine.index = index
        presenter.stallNext = true
        engine.seekTo(60_000L)                 // job A: stalls in its first push
        Thread.sleep(150)
        engine.seekTo(120_000L)                // job B: starts after the join times out, completes at once
        val deadline = System.currentTimeMillis() + 10_000L
        while (reports.isEmpty() && System.currentTimeMillis() < deadline) Thread.sleep(10)
        assertEquals(listOf(120_000L), reports.toList())
        Thread.sleep(2_000)                    // A wakes up long before this
        assertEquals("only B reported", listOf(120_000L), reports.toList())
        assertEquals("the position is B's frame", 120_000L, engine.positionUs)
        assertTrue(engine.frameReady)
        engine.stop()
    }

    @Test
    fun `a refresh while a seek is still presenting goes on to the seek's target, not back`() {
        // The editor refreshes the frame after every edit; one that came while a seek was still presenting used to
        // restart the frame BEFORE the seek (the engine's position only moves when a frame is complete).
        val (xyp, ts) = scene(53, windows = 5)
        val raw = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(raw, stepUs = 4_096L)!!
        Evt3TimeIndex.sidecarFor(raw).deleteOnExit()
        val presenter = StallingPresenter(stallNs = 600_000_000L)
        val reports = java.util.concurrent.LinkedBlockingQueue<Long>()
        val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) { reports.add(timestampUs) }
            override fun onFinished() {}
        })
        engine.index = index
        engine.seekTo(40_000L)
        assertEquals(40_000L, reports.poll(10, TimeUnit.SECONDS))
        presenter.stallNext = true
        engine.seekTo(120_000L)                // still presenting (stalled) when the refresh comes
        Thread.sleep(100)
        engine.refreshFrame()
        assertEquals("the refresh presents the seek's frame", 120_000L, reports.poll(10, TimeUnit.SECONDS))
        assertEquals(120_000L, engine.positionUs)
        assertTrue(engine.frameReady)
        engine.stepBy(40_000L)
        assertEquals("a step goes on from there", 160_000L, reports.poll(10, TimeUnit.SECONDS))
        engine.stop()
    }

    @Test
    fun `a pause during a seek's pre-roll presents the seek's frame instead of calling half of it complete`() {
        // A seek while playing presents the 40 ms before its target first, without moving the position. Paused then,
        // the engine used to call the frame complete, with the position still before the seek and half the target's
        // frame in the activity map, so a tap read the wrong time against the wrong events.
        val (xyp, ts) = scene(54, windows = 5)
        val raw = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(raw, stepUs = 4_096L)!!
        Evt3TimeIndex.sidecarFor(raw).deleteOnExit()
        val presenter = StallingPresenter(stallNs = 400_000_000L)
        val reports = java.util.concurrent.CopyOnWriteArrayList<Long>()
        val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) { reports += timestampUs }
            override fun onFinished() {}
        })
        engine.index = index
        engine.seekTo(20_000L)
        val deadline0 = System.currentTimeMillis() + 10_000L
        while (reports.isEmpty() && System.currentTimeMillis() < deadline0) Thread.sleep(10)
        engine.speed = 0.1f                     // 10 ms of recording per 100 ms: playback stays far from the seek
        engine.play()
        Thread.sleep(100)
        presenter.stallFromUs = 120_000         // the seek's pre-roll (from 120 ms) stalls in its first push
        engine.seekTo(160_000L)
        Thread.sleep(100)
        val before = reports.size
        presenter.stallFromUs = 120_000         // and so does the frame the pause presents, so its start can be seen
        engine.pause()
        assertFalse("still in the seek's pre-roll: the frame is not complete", engine.frameReady)
        assertEquals("the frame meant is the seek's", 160_000L, engine.intendedPositionUs)
        val deadline = System.currentTimeMillis() + 10_000L
        while (reports.drop(before).none { it == 160_000L } && System.currentTimeMillis() < deadline) Thread.sleep(10)
        assertTrue("the seek's frame is presented: ${reports.drop(before)}", reports.drop(before).contains(160_000L))
        assertEquals(160_000L, engine.positionUs)
        assertTrue(engine.frameReady)
        assertFalse(engine.isPlaying)
        engine.stop()
    }

    @Test
    fun `a span longer than the old id buffer goes through the plain assignment path`() {
        // One 40 ms window of 400k events: each 20 ms index span holds about 200k, more than the 150k
        // the engine's id buffer used to be fixed at. With the parallel decoder and a set without a
        // motion-field rule that overflow ended the playback thread on the phone (2026-11-09).
        val (xyp, ts) = scene(41, windows = 1, points = 20_000, perPoint = 16, noise = 80_000)
        val raw = encodeRaw(xyp, ts)
        val index = Evt3TimeIndex.loadOrBuild(raw)!!
        Evt3TimeIndex.sidecarFor(raw).deleteOnExit()
        val presenter = FakePresenter()
        val latch = CountDownLatch(1)
        val engine = PlaybackEngine(raw, presenter, object : PlaybackEngine.Listener {
            override fun onPosition(timestampUs: Long) {}
            override fun onFinished() { latch.countDown() }
        })
        engine.index = index
        engine.parallelDecode = true
        engine.layers = LayerSet(baseEventTsUs = 0L)      // no rule: assign() writes ids at the span's own offsets
        engine.layersApplied = true
        engine.speed = 8f
        engine.play()
        assertTrue("playback finished", latch.await(30, TimeUnit.SECONDS))
        engine.stop()
        assertEquals("every event presented exactly once", xyp.size, presenter.xyp.size)
        assertArrayEquals(xyp, presenter.xyp.toIntArray())
        assertArrayEquals(ts, presenter.ts.toIntArray())
        assertTrue("no rule, so every id is the base layer", presenter.ids.all { it == 0 })
    }
}
