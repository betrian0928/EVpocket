package com.example.handyevent.desktop

import com.example.handyevent.EventLayer
import com.example.handyevent.LayerRule
import com.example.handyevent.LayerSet
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File
import java.nio.file.Files

class SidecarsTest {

    private fun tempDir(): File = Files.createTempDirectory("sidecars").toFile().also { it.deleteOnExit() }

    private fun sampleSet(base: Long) = LayerSet(baseEventTsUs = base)
        .withLayer(EventLayer(1, "对象", LayerSet.paletteColor(1), visible = false))
        .withRule(LayerRule.BoxTime(1, 1, 10, 10, 50, 40, 1_000L, 9_000L))

    @Test
    fun `a session folder uses layers_json, a shared folder the per-RAW name`() {
        val session = tempDir()
        val raw = File(session, "events.raw").apply { writeText("x") }
        assertNull(Sidecars.find(raw))
        assertEquals(File(session, "layers.json"), Sidecars.defaultTarget(raw))
        File(session, "layers.json").writeText("{}")
        assertEquals(File(session, "layers.json"), Sidecars.find(raw))

        val shared = tempDir()
        val s4 = File(shared, "s4_events.raw").apply { writeText("x") }
        File(shared, "s1_events.raw").writeText("x")
        File(shared, "layers.json").writeText("{}")
        // Two RAWs: a shared layers.json belongs to neither of them.
        assertNull(Sidecars.find(s4))
        assertEquals(File(shared, "s4_events_layers.json"), Sidecars.defaultTarget(s4))
        File(shared, "s4_events_layers.json").writeText("{}")
        assertEquals(File(shared, "s4_events_layers.json"), Sidecars.find(s4))
    }

    @Test
    fun `the per-RAW name wins over layers_json`() {
        val dir = tempDir()
        val raw = File(dir, "rec.raw").apply { writeText("x") }
        File(dir, "layers.json").writeText("{}")
        File(dir, "rec_layers.json").writeText("{}")
        assertEquals(File(dir, "rec_layers.json"), Sidecars.find(raw))
    }

    @Test
    fun `write then load round-trips the set, rebased to the recording`() {
        val dir = tempDir()
        val file = File(dir, "rec_layers.json")
        val set = sampleSet(base = 5_000L)
        Sidecars.write(file, set)
        assertFalse(File(dir, "rec_layers.json.tmp").exists())
        assertEquals(set, Sidecars.load(file, 5_000L))
        // Against a recording whose first event is 1 ms later, the rule keeps its absolute times.
        val rebased = Sidecars.load(file, 6_000L)
        val rule = rebased.rules.single() as LayerRule.BoxTime
        assertEquals(0L, rule.t0Us)
        assertEquals(8_000L, rule.t1Us)
        // Overwriting replaces the file.
        Sidecars.write(file, set.withLayerVisible(1, true))
        assertEquals(true, Sidecars.load(file, 5_000L).layer(1)?.visible)
    }
}
