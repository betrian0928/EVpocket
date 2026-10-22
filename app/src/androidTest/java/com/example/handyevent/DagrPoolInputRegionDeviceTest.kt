package com.example.handyevent

import android.os.PowerManager
import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Changes only Java -> mapped pool input transfer; every shader and output path stays fixed. */
@RunWith(AndroidJUnit4::class)
class DagrPoolInputRegionDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun native(ok: Boolean) = assertTrue(DagrGraphNative.lastError(), ok)

    private fun bits(label: String, expected: FloatArray, actual: FloatArray) {
        assertEquals("$label length", expected.size, actual.size)
        for (i in expected.indices) if (expected[i].toRawBits() != actual[i].toRawBits()) {
            fail("$label raw bits differ at $i: ${expected[i].toRawBits()} vs ${actual[i].toRawBits()}")
        }
    }

    private fun heads(expected: DagrEventResult, actual: DagrEventResult) {
        assertEquals(expected.poolNodeCounts, actual.poolNodeCounts)
        assertEquals(expected.poolEdgeCounts, actual.poolEdgeCounts)
        assertEquals(expected.heads.size, actual.heads.size)
        expected.heads.zip(actual.heads).forEachIndexed { k, (a, b) ->
            bits("head$k cls", a.cls, b.cls)
            bits("head$k reg", a.reg, b.reg)
            bits("head$k obj", a.obj, b.obj)
        }
    }

    @Test fun poolRegionsRespectActivePrefixesAndRecoverAfterRejectedInputs() {
        native(DagrGraphNative.create(context.assets))
        try {
            native(DagrGraphNative.configure(16, 16, 128, 215, 320, 19, 16, 5))
            native(DagrGraphNative.configurePool(16, 16, 80, 16, 32))
            data class Output(val x: FloatArray, val pos: FloatArray, val edge: IntArray,
                              val attr: FloatArray, val inv: IntArray, val counts: IntArray,
                              val summary: IntArray)
            fun run(n: Int, invalid: String? = null): Output {
                val x = FloatArray(80 * 4096) { Float.NaN }
                val pos = FloatArray(3 * 4096) { Float.NaN }
                val batch = IntArray(4096) { Int.MAX_VALUE }
                val edges = IntArray(8192) { Int.MAX_VALUE }
                for (i in 0 until n) {
                    for (c in 0 until 80) x[80 * i + c] = when (c % 4) {
                        0 -> -0.0f
                        1 -> Float.MIN_VALUE
                        else -> (i - c) * 0.125f
                    }
                    pos[3 * i] = (if (i / 2 % 2 == 0) 0.1f else 0.6f) + (i % 2) * 0.05f
                    pos[3 * i + 1] = if (i / 4 == 0) 0.1f else 0.6f
                    pos[3 * i + 2] = i * 0.01f
                    batch[i] = 0
                    edges[i] = maxOf(0, i - 1)
                    edges[n + i] = i
                }
                val cfg = intArrayOf(n, n, n, 80, 16, 1, 2, 4, 4, 0)
                if (invalid == "nodes") cfg[0] = 17
                if (invalid == "empty") cfg[0] = 0
                if (invalid == "channels") cfg[3] = 81
                val scales = floatArrayOf(.5f, .5f, 1f, 1f, 1f / 320, 1f / 215, .1f)
                if (invalid == "scale") scales[6] = Float.NaN
                val out = Output(FloatArray(16 * 80) { Float.NaN }, FloatArray(16 * 3) { Float.NaN },
                    IntArray(64) { -7 }, FloatArray(96) { Float.NaN }, IntArray(4096) { -7 },
                    IntArray(16) { -7 }, IntArray(3) { -7 })
                val ok = DagrGraphNative.runPool(
                    if (invalid == "x") x.copyOf(n * 80 - 1) else x,
                    if (invalid == "pos") pos.copyOf(n * 3 - 1) else pos,
                    if (invalid == "batch") batch.copyOf(n - 1) else batch,
                    if (invalid == "edges") edges.copyOf(n * 2 - 1) else edges,
                    cfg, scales, out.inv, out.counts,
                    if (invalid == "outX") out.x.copyOf(out.x.size - 1) else out.x,
                    out.pos, out.edge, out.attr, out.summary)
                if (invalid != null) {
                    assertFalse("$invalid must be rejected", ok)
                    assertTrue("$invalid must explain rejection", DagrGraphNative.lastError().isNotEmpty())
                    assertArrayEquals("Rejected input must not publish a summary", intArrayOf(-7, -7, -7), out.summary)
                    return out
                }
                native(ok)
                val clusters = out.summary[0]
                val edgeCount = out.summary[1]
                assertEquals(0, out.summary[2])
                assertTrue(clusters in 1..n)
                assertTrue(out.x.drop(clusters * 80).all { it.isNaN() })
                assertTrue(out.pos.drop(clusters * 3).all { it.isNaN() })
                assertTrue(out.edge.drop(edgeCount * 2).all { it == -7 })
                assertTrue(out.inv.drop(n).all { it == -7 })
                return out.copy(x = out.x.copyOf(clusters * 80), pos = out.pos.copyOf(clusters * 3),
                    edge = out.edge.copyOf(edgeCount * 2), attr = out.attr.copyOf(edgeCount * 3),
                    inv = out.inv.copyOf(n), counts = out.counts.copyOf(clusters))
            }
            fun compare(a: Output, b: Output) {
                bits("pool x", a.x, b.x); bits("pool pos", a.pos, b.pos); bits("pool attr", a.attr, b.attr)
                assertArrayEquals(a.edge, b.edge); assertArrayEquals(a.inv, b.inv)
                assertArrayEquals(a.counts, b.counts); assertArrayEquals(a.summary, b.summary)
            }
            // Includes poisoned spare capacity on all four inputs and a large -> small -> large transition.
            for (n in listOf(8, 3, 1, 8)) {
                native(DagrGraphNative.setPoolInputRegions(false)); val reference = run(n)
                native(DagrGraphNative.setPoolInputRegions(true)); compare(reference, run(n))
            }
            native(DagrGraphNative.setPoolInputRegions(false)); val reference = run(8)
            for (regions in listOf(false, true)) {
                native(DagrGraphNative.setPoolInputRegions(regions))
                for (invalid in listOf("x", "pos", "batch", "edges", "outX", "nodes", "empty", "channels", "scale")) {
                    run(8, invalid)
                    compare(reference, run(8))
                }
            }
        } finally {
            DagrGraphNative.destroy()
        }
    }

    @Test fun poolRegionsMatchEveryStageAcrossResidentWindowSizes() {
        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val fullPos = g.floats("event_pos"); val fullPolarity = g.floats("event_polarity")
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx")).use { it.run(g.floats("image")) }
        DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
            residentStages = true, reuseHostScratch = true).use { pipeline ->
            for (n in listOf(1000, 0, 1, 20_000, fullPolarity.size, 1000)) {
                val pos = fullPos.copyOf(3 * n); val polarity = fullPolarity.copyOf(n)
                val referenceStages = arrayListOf<DagrEventStageOutput>()
                native(DagrGraphNative.setPoolInputRegions(false))
                val reference = pipeline.run(pos, polarity, rgb) { s ->
                    referenceStages.add(s.copy(values = s.values.copyOf(), positions = s.positions.copyOf(),
                        edges = s.edges?.copyOf(), clusterCounts = s.clusterCounts?.copyOf()))
                }
                native(DagrGraphNative.setPoolInputRegions(true))
                var stageIndex = 0
                val actual = pipeline.run(pos, polarity, rgb) { s ->
                    val r = referenceStages[stageIndex++]
                    assertEquals(r.stage, s.stage); assertEquals(r.nodeCount, s.nodeCount)
                    assertEquals(r.channels, s.channels); assertEquals(r.edgeCount, s.edgeCount)
                    bits("N=$n ${s.stage} values", r.values, s.values)
                    bits("N=$n ${s.stage} positions", r.positions, s.positions)
                    assertArrayEquals(r.edges, s.edges); assertArrayEquals(r.clusterCounts, s.clusterCounts)
                }
                assertEquals(referenceStages.size, stageIndex)
                heads(reference, actual)
                if (n == 0) actual.heads.forEach { h ->
                    assertTrue(h.cls.all { it == 0f } && h.reg.all { it == 0f } && h.obj.all { it == 0f })
                }
            }
        }
        println("DAGR_POOL_REGIONS_BITS_JSON " + JSONObject().put("allStageRawBitsPassed", true)
            .put("sizes", JSONArray(listOf(1000, 0, 1, 20_000, fullPolarity.size, 1000))))
    }

    @Test fun warmResidentPoolRegionsReportAbba() {
        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val pos = g.floats("event_pos"); val polarity = g.floats("event_polarity")
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx")).use { it.run(g.floats("image")) }
        val rows = JSONArray()
        DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
            residentStages = true, reuseHostScratch = true).use { pipeline ->
            for ((leg, regions) in listOf(false, true, true, false).withIndex()) {
                native(DagrGraphNative.setPoolInputRegions(regions))
                repeat(2) { pipeline.run(pos, polarity, rgb) }
                val thermalBefore = thermal()
                assertTrue("Cool phone before pool transfer ABBA", thermalBefore < PowerManager.THERMAL_STATUS_SEVERE)
                val samples = ArrayList<DagrEventResult>(5)
                val cpuBefore = Process.getElapsedCpuTime()
                repeat(5) { samples.add(pipeline.run(pos, polarity, rgb)) }
                val cpuAfter = Process.getElapsedCpuTime()
                val thermalAfter = thermal()
                // JSON construction and correctness checks are outside the CPU and wall measurements.
                val row = JSONObject().put("leg", leg).put("poolInputRegions", regions)
                    .put("reuseHostScratch", true).put("residentStages", true)
                    .put("processCpuMs", cpuAfter - cpuBefore).put("thermalBefore", thermalBefore)
                    .put("thermalAfter", thermalAfter).put("perfThermalStable", thermalBefore == thermalAfter)
                    .put("hostScratchBytes", pipeline.hostScratchBytes)
                    .put("samples", JSONArray(samples.map { r -> JSONObject().put("wallNs", r.wallNs)
                        .put("gpuNs", r.gpuNs).put("observerNs", r.observerNs)
                        .put("stages", JSONArray(r.timings.map { t -> JSONObject().put("stage", t.stage)
                            .put("wallNs", t.wallNs).put("engineWallNs", t.engineWallNs)
                            .put("prepareNs", t.prepareNs).put("dispatchWallNs", t.dispatchWallNs)
                            .put("gpuNs", t.gpuNs).put("readbackNs", t.readbackNs) })) }))
                rows.put(row)
                val report = JSONObject().put("legs", rows).put("nodeCount", polarity.size)
                    .put("scope", "same warm pipeline; pool Java input access only: elements/regions/regions/elements")
                File(context.filesDir, "dagr-pool-regions-abba.json").writeText(report.toString(2))
                println("DAGR_POOL_REGIONS_ROW_JSON $row")
                assertTrue("Pool transfer ABBA reached severe thermal throttling",
                    thermalAfter < PowerManager.THERMAL_STATUS_SEVERE)
            }
        }
        println("DAGR_POOL_REGIONS_ABBA_JSON " + JSONObject().put("legs", rows).put("nodeCount", polarity.size))
    }
}
