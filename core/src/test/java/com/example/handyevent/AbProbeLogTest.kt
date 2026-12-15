package com.example.handyevent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class AbProbeLogTest {

    @Test
    fun `encode formats numbers, strings, nulls and nesting`() {
        assertEquals("0.5", AbProbeLog.encode(0.5f))
        assertEquals("0.81", AbProbeLog.encode(0.81f))
        assertEquals("12", AbProbeLog.encode(12.0))
        assertEquals("null", AbProbeLog.encode(Float.NaN))
        assertEquals("-3", AbProbeLog.encode(-3L))
        assertEquals("[1,\"a\",null,true]", AbProbeLog.encode(listOf(1, "a", null, true)))
        assertEquals("{\"k\":1.25,\"s\":\"x\\\"y\"}", AbProbeLog.encode(linkedMapOf("k" to 1.25, "s" to "x\"y")))
        assertEquals("\"SURVIVED\"", AbProbeLog.encode(IdentityProbe.Outcome.SURVIVED))
        assertEquals("{\"raw\":{\"a\":1}}", AbProbeLog.encode(mapOf("raw" to AbProbeLog.Raw("{\"a\":1}"))))
    }

    @Test
    fun `writes header, layers and window lines that parse back`() {
        val file = File.createTempFile("ab_probe", ".jsonl")
        file.deleteOnExit()
        val log = AbProbeLog(file)
        log.header(linkedMapOf("source" to "events.raw", "window_us" to 40_000L))

        val layers = LayerSet(baseEventTsUs = 0L)
            .withLayer(EventLayer(1, "cut", 0xFFFF0000.toInt(), visible = false))
            .withRule(LayerRule.BoxTime(1, 1, 0, 0, 1280, 720, t0Us = 0L, t1Us = 1_000_000L))
        log.layers(0, layers)

        val det = AlgorithmDetection(0, "person", 0.81f, AlgorithmBox(100f, 100f, 200f, 300f))
        val probe = IdentityProbe(SensorGeometry(1280, 720))
        probe.onWindow(0L, 40_000L, listOf(det), listOf(det), layers)
        val frame = probe.onWindow(40_000L, 80_000L, listOf(det), emptyList(), layers)
        val window = MosAbWindow(
            index = 1, startUs = 40_000L, endUs = 80_000L, firstEventUs = 40_100L, lastEventUs = 79_900L,
            complete = true, rawCount = 1000, stride = 1, aCount = 1000, bCount = 900,
            ax = IntArray(0), ay = IntArray(0), at = LongArray(0), ap = IntArray(0),
            bx = IntArray(0), by = IntArray(0), bt = LongArray(0), bp = IntArray(0),
            layers = layers
        )
        log.window(window, listOf(det), emptyList(), 7L, 6L, 0L, frame, 0)
        log.close()
        assertEquals(1L, log.windows)
        assertEquals(3L, log.lines)

        val lines = file.readLines().filter { it.isNotBlank() }
        assertEquals(3, lines.size)

        val header = MiniJson.obj(MiniJson.parse(lines[0]))
        assertEquals("header", header["type"])
        assertEquals(1L, header["version"])
        assertEquals("events.raw", header["source"])
        assertEquals(40_000L, header["window_us"])
        assertTrue(header.containsKey("written_at"))

        val layersLine = MiniJson.obj(MiniJson.parse(lines[1]))
        assertEquals("layers", layersLine["type"])
        assertEquals(0L, layersLine["before_w"])
        assertEquals(false, layersLine["identity"])
        val embedded = MiniJson.obj(layersLine["layers"])
        assertEquals(1, MiniJson.list(embedded["layers"]).size)
        assertEquals(1, MiniJson.list(embedded["rules"]).size)

        val w = MiniJson.obj(MiniJson.parse(lines[2]))
        assertEquals("window", w["type"])
        assertEquals(1L, w["w"])
        assertEquals(80_000L, w["t1"])
        assertEquals(listOf(7L, 6L), w["ms"])
        assertEquals(1, MiniJson.list(w["det_a"]).size)
        assertEquals(0, MiniJson.list(w["det_b"]).size)
        val detA = MiniJson.obj(MiniJson.list(w["det_a"]).single())
        assertEquals(0.81, detA["s"] as Double, 1e-9)
        assertEquals(listOf(100L, 100L, 200L, 300L), detA["box"])

        val id = MiniJson.obj(w["id"])
        assertEquals(false, id["skipped"])
        assertEquals(true, id["contig"])
        assertEquals(1, MiniJson.list(id["a"]).size)
        val held = MiniJson.obj(MiniJson.list(id["b"]).single())
        assertEquals(false, held["obs"])
        assertEquals(1L, held["id"])
        assertEquals(40_000L, held["seen"])
        assertEquals(0, MiniJson.list(id["pairs"]).size)
        assertEquals(0, MiniJson.list(id["gaps"]).size)
        val open = MiniJson.obj(MiniJson.list(id["open"]).single())
        assertEquals(1L, open["a"])
        assertEquals(40_000L, open["since"])
        assertEquals(true, open["edit"])
        val totals = MiniJson.obj(id["totals"])
        assertEquals(0L, totals["survived"])
        assertEquals(0L, totals["switched"])
    }

    @Test
    fun `newFile creates the probe directory and never overwrites`() {
        val dir = Files.createTempDirectory("rec").toFile()
        try {
            val a = AbProbeLog.newFile(dir, 0L)
            assertTrue(a.parentFile.isDirectory)
            assertEquals(AbProbeLog.DIRECTORY_NAME, a.parentFile.name)
            assertTrue(a.name.startsWith("ab_") && a.name.endsWith(".jsonl"))
            a.writeText("x")
            val b = AbProbeLog.newFile(dir, 0L)
            assertNotEquals(a, b)
            assertTrue(b.name.startsWith("ab_"))
        } finally {
            dir.deleteRecursively()
        }
    }
}
