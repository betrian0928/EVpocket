package com.example.handyevent.desktop

import com.example.handyevent.EvLayersCli
import com.example.handyevent.EventLayer
import com.example.handyevent.Evt3TimeIndex
import com.example.handyevent.LayerKind
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import com.example.handyevent.MlpfLogitCache
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.awt.EventQueue

/**
 * The MLPF verdict cache on the desktop: a still frame with a hidden MLPF noise layer is pixel for pixel the same read
 * off the cache as computed; the session builds the cache on request, hands it to the engine without changing the frame
 * on screen, and finds it again the next time the recording is opened.
 */
class MlpfCacheFlowTest {

    private fun <T> onUi(block: () -> T): T {
        var result: Result<T>? = null
        EventQueue.invokeAndWait { result = runCatching(block) }
        return result!!.getOrThrow()
    }

    private fun waitFor(what: String, timeoutMs: Long = 30_000L, condition: () -> Boolean) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (!onUi(condition)) {
            check(System.currentTimeMillis() < deadline) { "timed out waiting for $what" }
            Thread.sleep(10)
        }
    }

    /** A hidden noise layer from the MLPF verdict (threshold 0, the phone's automatic noise rule) over the recording. */
    private fun noiseSet(base: Long) = LayerSet(baseEventTsUs = base)
        .withLayer(EventLayer(2, "噪声", LayerSet.paletteColor(2), visible = false, kind = LayerKind.NOISE))
        .withRule(LayerRule.Noise(id = 2, layerId = 2, thresholdLogit128 = 0))

    private fun shown(session: RecordingSession): IntArray = onUi {
        val p = session.presenter!!
        IntArray(p.width * p.height).also { p.render(it, session.windowUs, 0L) }
    }

    @Test
    fun `a still frame with a hidden MLPF noise layer is the same read off the cache`() {
        val s = SyntheticScene.create(seed = 21)
        val index = Evt3TimeIndex.loadOrBuild(s.raw)!!
        val set = noiseSet(index.firstEventUs)
        val target = MlpfLogitCache.fileFor(s.raw).also { it.deleteOnExit() }
        MlpfLogitCache.build(s.raw, index, EvLayersCli.geometryOf(s.raw, null), target)!!.use { cache ->
            for (at in longArrayOf(60_000L, 150_000L, 280_000L)) {
                val computed = Snapshot.frame(s.raw, index, set, atRelUs = at, windowUs = 20_000L, applied = true)
                val cached = Snapshot.frame(s.raw, index, set, atRelUs = at, windowUs = 20_000L, applied = true, mlpfCache = cache)
                assertArrayEquals("frame at $at", computed.pixels, cached.pixels)
                assertEquals("events at $at", computed.events, cached.events)
                val all = Snapshot.frame(s.raw, index, set, atRelUs = at, windowUs = 20_000L, applied = false, mlpfCache = cache)
                assertTrue("the hidden noise layer took events at $at", cached.events < all.events)
            }
        }
    }

    @Test
    fun `the session builds the cache, keeps the frame and finds the cache again on the next open`() {
        val s = SyntheticScene.create(seed = 22)
        val session = RecordingSession()
        try {
            onUi { session.open(s.raw) }
            waitFor("the index and the first frame") { session.layerSet != null && session.lastStillFrameUs >= 0 }
            assertNull(onUi { session.mlpfCache })
            assertFalse(onUi { session.usesMlpf })
            val base = onUi { session.index!!.firstEventUs }
            onUi {
                session.changeWindow(20_000L)
                session.seekRel(150_000L)
            }
            waitFor("the frame at 150 ms") { session.lastStillFrameUs == base + 150_000L }
            var frames = onUi { session.stillFrames }
            onUi { session.apply(noiseSet(base)) }
            waitFor("the frame with the noise layer") { session.stillFrames > frames }
            assertTrue(onUi { session.usesMlpf })
            val computed = shown(session)
            frames = onUi { session.stillFrames }
            onUi { session.buildMlpfCache() }
            waitFor("the cache") { session.mlpfCache != null && session.mlpfCacheProgress == null }
            waitFor("the frame read off the cache") { session.stillFrames > frames }
            assertArrayEquals(computed, shown(session))
            val file = onUi { session.mlpfCache!!.file }.also { it.deleteOnExit() }
            assertEquals(MlpfLogitCache.fileFor(s.raw, RecordingSession.cacheDir()).absoluteFile, file.absoluteFile)
            assertEquals(onUi { session.mlpfCacheBytes }, file.length())
            onUi { session.close() }
            assertNull(onUi { session.mlpfCache })
            // Opened again, the cache is found and handed to the engine at once.
            onUi { session.open(s.raw) }
            waitFor("the index and the first frame") { session.layerSet != null && session.lastStillFrameUs >= 0 }
            assertNotNull(onUi { session.mlpfCache })
        } finally {
            onUi { session.close() }
        }
    }
}
