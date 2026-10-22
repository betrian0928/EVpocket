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

/** Only mapped -> Java pool output transport differs; no global candidate setter. */
@RunWith(AndroidJUnit4::class)
class DagrPoolOutputRegionDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private fun native(ok: Boolean) = assertTrue(DagrGraphNative.lastError(), ok)
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private val poison = Float.fromBits(0x7fc12345)
    private fun bits(label: String, a: FloatArray, b: FloatArray) {
        assertEquals("$label length", a.size, b.size)
        for (i in a.indices) assertEquals("$label[$i]", a[i].toRawBits(), b[i].toRawBits())
    }
    private fun heads(a: DagrEventResult, b: DagrEventResult) {
        assertEquals(a.poolNodeCounts, b.poolNodeCounts); assertEquals(a.poolEdgeCounts, b.poolEdgeCounts)
        a.heads.zip(b.heads).forEachIndexed { k, (x, y) ->
            bits("head$k cls", x.cls, y.cls); bits("head$k reg", x.reg, y.reg); bits("head$k obj", x.obj, y.obj)
        }
    }

    @Test fun activeOutputPrefixesKeepPackedEdgesTailsAndFailureRecovery() {
        native(DagrGraphNative.create(context.assets))
        try {
            native(DagrGraphNative.configure(16, 16, 128, 215, 320, 3, 1, 5))
            native(DagrGraphNative.configurePool(16, 16, 7, 16, 32))
            native(DagrGraphNative.configurePoolImage(3, 4, 3, 5, 215, 320))
            data class Output(val x: FloatArray = FloatArray(4096) { poison },
                val pos: FloatArray = FloatArray(4096) { poison }, val edges: IntArray = IntArray(4096) { -7 },
                val attr: FloatArray = FloatArray(4096) { poison }, val inv: IntArray = IntArray(4096) { -7 },
                val counts: IntArray = IntArray(4096) { -7 }, val summary: IntArray = IntArray(3) { -7 })
            fun compare(a: Output, b: Output) {
                bits("x", a.x, b.x); bits("pos", a.pos, b.pos); bits("attr", a.attr, b.attr)
                assertArrayEquals(a.edges, b.edges); assertArrayEquals(a.inv, b.inv)
                assertArrayEquals(a.counts, b.counts); assertArrayEquals(a.summary, b.summary)
            }
            fun run(n: Int, image: Boolean, regions: Boolean, fallback: Boolean, invalid: String? = null): Output {
                val events = FloatArray(n * 3) { (it - 7) * .125f }
                val feature = FloatArray(60) { (it - 17) * .0625f }
                if (fallback) feature[0] = Float.MIN_VALUE
                val pos = FloatArray(n * 3) { i -> when (i % 3) {
                    0 -> if (i / 3 / 2 % 2 == 0) .125f else .625f
                    1 -> if (i / 3 / 4 == 0) .125f else .625f
                    else -> .125f
                } }
                val packed = IntArray(n * 2) { i -> if (i < n) maxOf(0, i - 1) else i - n }
                val cpu = FloatArray(n * 7)
                DagrImageNative.sampleAlignedInto(feature, 4, 3, 5, pos, 215, 320, events, 3, cpu, 7, 3)
                val config = intArrayOf(n, n, n, 7, 16, 1, 2, 4, 4, 0)
                val scales = floatArrayOf(.5f, .5f, 1f, 1f, 1f / 320, 1f / 215, .1f)
                if (invalid == "scale") scales[6] = Float.NaN
                val out = Output()
                val x = if (invalid == "x") FloatArray(111) { poison } else out.x
                val attr = if (invalid == "attr") FloatArray(95) { poison } else out.attr
                val outputPos = if (invalid == "alias") x else out.pos
                val ok = if (image) {
                    val call = if (regions) DagrGraphNative::runPoolWithImageOutputRegions else DagrGraphNative::runPoolWithImage
                    call(events, feature, pos, IntArray(n), packed, config, scales, out.inv, out.counts,
                        x, outputPos, out.edges, attr, out.summary, null)
                } else {
                    val call = if (regions) DagrGraphNative::runPoolOutputRegions else DagrGraphNative::runPool
                    call(cpu, pos, IntArray(n), packed, config, scales, out.inv, out.counts,
                        x, outputPos, out.edges, attr, out.summary)
                }
                if (invalid != null) {
                    assertFalse("$invalid must fail", ok)
                    assertTrue(DagrGraphNative.lastError().isNotEmpty())
                    compare(Output(), out)
                    return out
                }
                native(ok)
                val clusters = out.summary[0]; val edges = out.summary[1]
                assertEquals(0, out.summary[2])
                assertTrue(clusters in 1..n)
                if (n == 8) assertTrue("Fixture must exercise nonempty packed edge halves", edges > 0)
                fun floatTail(a: FloatArray, start: Int) {
                    for (i in start until a.size) assertEquals(poison.toRawBits(), a[i].toRawBits())
                }
                fun intTail(a: IntArray, start: Int) {
                    for (i in start until a.size) assertEquals(-7, a[i])
                }
                floatTail(out.x, clusters * 7); floatTail(out.pos, clusters * 3); floatTail(out.attr, edges * 3)
                intTail(out.edges, edges * 2); intTail(out.inv, n); intTail(out.counts, clusters)
                assertTrue(out.edges.take(edges * 2).all { it in 0 until clusters })
                return out
            }
            for (image in listOf(false, true)) for (fallback in listOf(false, true)) {
                for (n in listOf(8, 3, 1, 8)) compare(run(n, image, false, fallback), run(n, image, true, fallback))
                val reference = run(8, image, false, fallback)
                for (invalid in listOf("x", "attr", "alias", "scale")) {
                    run(8, image, true, fallback, invalid)
                    compare(reference, run(8, image, true, fallback))
                }
            }
        } finally { DagrGraphNative.destroy() }
    }

    @Test fun outputRegionsMatchEveryStageAcrossResidentWindowSizes() {
        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val fullPos = g.floats("event_pos"); val fullPolarity = g.floats("event_polarity")
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx")).use { it.run(g.floats("image")) }
        DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
            residentStages = true, residentDescriptors = true, batchHeads = true, poolImageSampling = true).use { pipeline ->
            for (n in listOf(1000, 0, 1, 20_000, fullPolarity.size, 1000)) {
                val pos = fullPos.copyOf(n * 3); val polarity = fullPolarity.copyOf(n)
                val stages = arrayListOf<DagrEventStageOutput>()
                val reference = pipeline.run(pos, polarity, rgb, poolOutputRegionMode = false) { s ->
                    stages.add(s.copy(values = s.values.copyOf(), positions = s.positions.copyOf(),
                        edges = s.edges?.copyOf(), clusterCounts = s.clusterCounts?.copyOf()))
                }
                var i = 0
                val actual = pipeline.run(pos, polarity, rgb, poolOutputRegionMode = true) { s ->
                    val r = stages[i++]
                    assertEquals(r.stage, s.stage); assertEquals(r.nodeCount, s.nodeCount)
                    assertEquals(r.channels, s.channels); assertEquals(r.edgeCount, s.edgeCount)
                    bits("N=$n ${s.stage} values", r.values, s.values); bits("N=$n ${s.stage} positions", r.positions, s.positions)
                    assertArrayEquals(r.edges, s.edges); assertArrayEquals(r.clusterCounts, s.clusterCounts)
                }
                assertEquals(stages.size, i); heads(reference, actual)
            }
        }
        println("DAGR_POOL_OUTPUT_BITS_JSON " + JSONObject().put("allStageRawBitsPassed", true))
    }

    @Test fun warmResidentPoolOutputsReportAbba() {
        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val pos = g.floats("event_pos"); val polarity = g.floats("event_polarity")
        // RGB is computed once outside timing; this measures event wall, not a multimodal deadline.
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx")).use { it.run(g.floats("image")) }
        val rows = JSONArray()
        DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
            residentStages = true, residentDescriptors = true, batchHeads = true, poolImageSampling = true).use { pipeline ->
            val reference = pipeline.run(pos, polarity, rgb)
            for ((leg, regions) in listOf(false, true, true, false).withIndex()) {
                repeat(2) { pipeline.run(pos, polarity, rgb, poolOutputRegionMode = regions) }
                val before = thermal()
                assertTrue("Cool phone before output transfer ABBA", before < PowerManager.THERMAL_STATUS_SEVERE)
                val samples = ArrayList<DagrEventResult>(5)
                val cpuBefore = Process.getElapsedCpuTime()
                repeat(5) { samples.add(pipeline.run(pos, polarity, rgb, poolOutputRegionMode = regions)) }
                val cpuMs = Process.getElapsedCpuTime() - cpuBefore
                val after = thermal()
                samples.forEach { heads(reference, it) }
                // Keep logcat below its per-record limit. Full stage arrays stay in the
                // report file; never infer performance from a truncated JSON row.
                fun medianMs(values: List<Long>): Double {
                    val sorted = values.sorted()
                    val middle = sorted.size / 2
                    val median = if (sorted.size % 2 != 0) sorted[middle].toDouble()
                    else (sorted[middle - 1].toDouble() + sorted[middle].toDouble()) / 2.0
                    return median / 1_000_000.0
                }
                val pools = samples.map { r -> r.timings.filter { t ->
                    t.stage == "pool1" || t.stage == "pool1_image" || t.stage == "pool2" ||
                        t.stage == "pool3" || t.stage == "pool4"
                } }
                val summary = JSONObject().put("leg", leg).put("poolOutputRegions", regions)
                    .put("sampleCount", samples.size).put("wallMsMedian", medianMs(samples.map { it.wallNs }))
                    .put("gpuMsMedian", medianMs(samples.map { it.gpuNs }))
                    .put("poolWallMsMedian", medianMs(pools.map { stages -> stages.sumOf { it.wallNs } }))
                    .put("processCpuMs", cpuMs).put("thermalBefore", before).put("thermalAfter", after)
                    .put("perfThermalStable", before == after)
                    .put("validation", "raw-head-bits-and-pool-counts-match-reference")
                    .put("fourPoolStagesPerSample", pools.all { it.size == 4 })
                    .put("gpuTimingsNonnegative", samples.all { r -> r.timings.all { it.gpuNs >= 0L } })
                val row = JSONObject().put("leg", leg).put("poolOutputRegions", regions)
                    .put("processCpuMs", cpuMs).put("thermalBefore", before).put("thermalAfter", after)
                    .put("perfThermalStable", before == after)
                    .put("summary", summary)
                    .put("samples", JSONArray(samples.map { r -> JSONObject().put("wallNs", r.wallNs).put("gpuNs", r.gpuNs)
                        .put("stages", JSONArray(r.timings.map { t -> JSONObject().put("stage", t.stage)
                            .put("wallNs", t.wallNs).put("engineWallNs", t.engineWallNs)
                            .put("prepareNs", t.prepareNs).put("dispatchWallNs", t.dispatchWallNs)
                            .put("gpuNs", t.gpuNs).put("readbackNs", t.readbackNs) })) }))
                rows.put(row)
                val report = JSONObject().put("nodeCount", polarity.size).put("legs", rows)
                    .put("scope", "event branch only; unchanged GPU kernels; output JNI elements/regions/regions/elements")
                File(context.filesDir, "dagr-pool-output-regions-abba.json").writeText(report.toString(2))
                println("DAGR_POOL_OUTPUT_SUMMARY_JSON $summary")
                assertTrue("Output ABBA reached severe thermal throttling", after < PowerManager.THERMAL_STATUS_SEVERE)
            }
        }
    }
}
