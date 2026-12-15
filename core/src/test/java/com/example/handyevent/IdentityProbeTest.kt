package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The probe's answer is known before any data: with the engine's defaults an identity survives
 * a gap of at most 200 ms and is reissued beyond it. These tests pin that step, the playback
 * corner cases (duplicate pre-roll window, backward seek, dropped window) and the attribution
 * of an absence to the edit.
 */
class IdentityProbeTest {

    private val geometry = SensorGeometry(1280, 720)
    private val w = 40_000L

    private fun det(x1: Float, y1: Float, x2: Float, y2: Float, score: Float = 0.8f) =
        AlgorithmDetection(0, "person", score, AlgorithmBox(x1, y1, x2, y2))

    private val person = listOf(det(100f, 100f, 200f, 300f))
    private val none = emptyList<AlgorithmDetection>()

    /** Window k = [k·40 ms, (k+1)·40 ms), capture at its end. */
    private fun IdentityProbe.window(
        k: Int,
        a: List<AlgorithmDetection>,
        b: List<AlgorithmDetection>,
        layers: LayerSet? = null
    ) = onWindow(k * w, (k + 1) * w, a, b, layers)

    @Test
    fun `continuous object keeps one identity per side and records nothing`() {
        val probe = IdentityProbe(geometry)
        for (k in 0 until 10) {
            val f = probe.window(k, person, person)
            assertFalse(f.skipped)
            assertFalse(f.restarted)
            assertEquals(k > 0, f.contiguous)
            val pairing = f.pairings.single()
            assertEquals(1L, pairing.aId)
            assertEquals(1L, pairing.bId)
            assertTrue(f.episodes.isEmpty())
            assertTrue(f.openGaps.isEmpty())
            assertTrue(f.tracksA.single().observed)
            assertTrue(f.tracksB.single().observed)
            assertEquals(k + 1, f.tracksA.single().hits)
            assertEquals(0, f.survived + f.switched + f.lost + f.unpaired + f.restarts)
        }
        assertEquals(10L, probe.windowsProcessed)
    }

    @Test
    fun `B absent for exactly the TTL comes back with the same identity`() {
        val probe = IdentityProbe(geometry)
        for (k in 0..2) probe.window(k, person, person)
        for (k in 3..6) {
            val f = probe.window(k, person, none)
            assertTrue(f.pairings.isEmpty())
            val held = f.tracksB.single()
            assertFalse(held.observed)
            assertEquals(1L, held.id)
            assertEquals(120_000L, held.lastSeenUs)
            val gap = f.openGaps.single()
            assertEquals(1L, gap.aId)
            assertEquals(1L, gap.bId)
            assertEquals(120_000L, gap.sinceUs)
            assertTrue(gap.aObserved)
            assertFalse(gap.editCovered)
            assertTrue(gap.contiguous)
            assertTrue(f.episodes.isEmpty())
        }
        val f = probe.window(7, person, person)
        val e = f.episodes.single()
        assertEquals(IdentityProbe.Outcome.SURVIVED, e.outcome)
        assertEquals(200_000L, e.gapUs)
        assertEquals(1L, e.bIdBefore)
        assertEquals(1L, e.bIdAfter)
        assertEquals(320_000L, e.resolvedAtUs)
        assertTrue(e.contiguous)
        assertFalse(e.editCovered)
        assertEquals(1, f.survived)
        assertEquals(0, f.switched)
        assertTrue(f.openGaps.isEmpty())
        assertEquals(1L, f.tracksB.single().id)
        assertTrue(f.tracksB.single().observed)
    }

    @Test
    fun `B absent longer than the TTL comes back as a new identity`() {
        val probe = IdentityProbe(geometry)
        for (k in 0..2) probe.window(k, person, person)
        for (k in 3..7) {
            val f = probe.window(k, person, none)
            // 320 ms − 120 ms = 200 ms at k = 7: not yet beyond the TTL, still held.
            assertFalse(f.tracksB.single().observed)
        }
        val f = probe.window(8, person, person)
        val e = f.episodes.single()
        assertEquals(IdentityProbe.Outcome.SWITCHED, e.outcome)
        assertEquals(240_000L, e.gapUs)
        assertEquals(1L, e.bIdBefore)
        assertEquals(2L, e.bIdAfter)
        assertTrue(f.transitionsB.any {
            it.type == CrossModalTransitionType.EVENT_CANDIDATE_EXPIRED && it.globalId == 1L
        })
        val b = f.tracksB.single()
        assertEquals(2L, b.id)
        assertTrue(b.observed)
        assertEquals(1, f.switched)
        assertEquals(0, f.survived)
        // A never lost the object, so its identity and hit count ran through.
        assertEquals(1L, f.tracksA.single().id)
        assertEquals(9, f.tracksA.single().hits)
    }

    @Test
    fun `a window ending where the last one ended is skipped`() {
        val probe = IdentityProbe(geometry)
        probe.window(0, person, person)
        val f1 = probe.window(1, person, person)
        assertEquals(2, f1.tracksA.single().hits)
        val dup = probe.onWindow(w, 2 * w, person, person, null)
        assertTrue(dup.skipped)
        assertEquals(2, dup.tracksA.single().hits)
        assertEquals(1, dup.pairings.size)
        assertTrue(dup.episodes.isEmpty())
        val f2 = probe.window(2, person, person)
        assertFalse(f2.skipped)
        assertTrue(f2.contiguous)
        assertEquals(3, f2.tracksA.single().hits)
        assertEquals(3L, probe.windowsProcessed)
    }

    @Test
    fun `a window ending earlier restarts both engines and forgets lineages`() {
        val probe = IdentityProbe(geometry)
        for (k in 0..2) probe.window(k, person, person)
        assertEquals(1, probe.window(3, person, none).openGaps.size)
        val f = probe.window(0, person, person)
        assertTrue(f.restarted)
        assertFalse(f.contiguous)
        assertEquals(1L, f.tracksA.single().id)
        assertEquals(1, f.tracksA.single().hits)
        assertEquals(1L, f.tracksB.single().id)
        assertTrue(f.episodes.isEmpty())
        assertTrue(f.openGaps.isEmpty())
        assertEquals(1, f.restarts)
        assertEquals(0, f.lost)
    }

    @Test
    fun `A ending while B is still absent is recorded as lost`() {
        val probe = IdentityProbe(geometry)
        for (k in 0..2) probe.window(k, person, person)
        for (k in 3..4) probe.window(k, person, none)
        var lostFrame: IdentityProbe.Frame? = null
        for (k in 5..12) {
            val f = probe.window(k, none, none)
            if (f.episodes.isNotEmpty()) {
                lostFrame = f
                break
            }
        }
        assertNotNull(lostFrame)
        val f = lostFrame!!
        val e = f.episodes.single()
        assertEquals(IdentityProbe.Outcome.LOST, e.outcome)
        assertNull(e.bIdAfter)
        assertEquals(1L, e.bIdBefore)
        // A last saw the object at 200 ms, B was last paired at 120 ms.
        assertEquals(80_000L, e.gapUs)
        // A's own TTL: expired at the first capture more than 200 ms after 200 ms.
        assertEquals(440_000L, f.captureUs)
        assertEquals(1, f.lost)
        assertTrue(f.tracksA.isEmpty())
        assertTrue(f.openGaps.isEmpty())
    }

    @Test
    fun `zero-area detections are dropped instead of rejected`() {
        val probe = IdentityProbe(geometry)
        val edge = det(1280f, 100f, 1280f, 300f)
        val f = probe.window(0, person + edge, listOf(edge))
        assertEquals(1, f.tracksA.size)
        assertTrue(f.tracksB.isEmpty())
    }

    @Test
    fun `an absence inside a hidden layer is attributed to the edit`() {
        val cut = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "cut", 0xFFFF0000.toInt(), visible = false))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 1280, 720, t0Us = 100_000L, t1Us = 300_000L))
        val probe = IdentityProbe(geometry)
        for (k in 0..2) probe.window(k, person, person, cut)
        val during = probe.window(3, person, none, cut)          // [120, 160) ms lies inside the rule
        assertTrue(during.openGaps.single().editCovered)
        for (k in 4..6) probe.window(k, person, none, cut)
        val back = probe.window(7, person, person, cut)
        assertTrue(back.episodes.single().editCovered)

        // Same gap with a layer set that hides nothing: detector flicker, not the edit.
        val plain = LayerSet(baseEventTsUs = 0L)
        val control = IdentityProbe(geometry)
        for (k in 0..2) control.window(k, person, person, plain)
        for (k in 3..6) assertFalse(control.window(k, person, none, plain).openGaps.single().editCovered)
        assertFalse(control.window(7, person, person, plain).episodes.single().editCovered)
    }

    @Test
    fun `a jumped-over window marks the episode as non-contiguous`() {
        val probe = IdentityProbe(geometry)
        for (k in 0..2) probe.window(k, person, person)
        val f4 = probe.window(4, person, none)                   // window 3 was dropped
        assertFalse(f4.contiguous)
        assertFalse(f4.openGaps.single().contiguous)
        val f5 = probe.window(5, person, person)
        assertTrue(f5.contiguous)
        val e = f5.episodes.single()
        assertEquals(IdentityProbe.Outcome.SURVIVED, e.outcome)
        assertEquals(120_000L, e.gapUs)
        assertFalse(e.contiguous)
    }

    @Test
    fun `an A identity B never matched counts as unpaired when it ends`() {
        val probe = IdentityProbe(geometry)
        for (k in 0..2) probe.window(k, person, none)
        var last: IdentityProbe.Frame? = null
        for (k in 3..12) {
            last = probe.window(k, none, none)
            if (last.unpaired > 0) break
        }
        assertEquals(1, last!!.unpaired)
        assertTrue(last.episodes.isEmpty())
        assertEquals(360_000L, last.captureUs)
    }

    @Test
    fun `status line names the open gap and the totals`() {
        val probe = IdentityProbe(geometry)
        for (k in 0..2) probe.window(k, person, person)
        val line = probe.window(3, person, none).statusLine()
        assertTrue(line, line.contains("A{#1}"))
        assertTrue(line, line.contains("B{}"))
        assertTrue(line, line.contains("B 记忆中 1"))
        assertTrue(line, line.contains("B 缺席 40 ms (A#1)"))
        assertTrue(line, line.contains("存活 0 / 切换 0 / 丢失 0"))
    }
}
