package com.example.handyevent

import android.os.Debug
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

/** Experimental pool1 sampler. All comparisons retain the original CPU taps/arithmetic oracle. */
@RunWith(AndroidJUnit4::class)
class DagrPoolImageGpuDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private val poison = Float.fromBits(0x7fc01337)
    private fun native(ok: Boolean) = assertTrue(DagrGraphNative.lastError(), ok)
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun bits(label: String, expected: FloatArray, actual: FloatArray) {
        assertEquals("$label length", expected.size, actual.size)
        for (i in expected.indices) if (expected[i].toRawBits() != actual[i].toRawBits()) {
            fail("$label raw bits differ at $i: ${expected[i].toRawBits()} vs ${actual[i].toRawBits()}")
        }
    }
    private fun save(name: String, value: JSONObject) {
        val file = File(context.filesDir, name)
        file.writeText(value.toString(2))
        println("DAGR_POOL_IMAGE_FILE $file")
    }
    private fun checkImageStats(label: String, stats: LongArray, gpuExpected: Boolean, requiredMask: Long = 0) {
        assertEquals("$label statistic ABI", 5, stats.size)
        assertTrue("$label tapsNs", stats[0] >= 0)
        assertTrue("$label activeHostWriteBytes", stats[1] > 0)
        assertEquals("$label gpuUsed", if (gpuExpected) 1L else 0L, stats[2])
        assertTrue("$label cpuSampleNs", stats[4] >= 0)
        if (gpuExpected) {
            assertEquals("$label no fallback", 0L, stats[3])
            assertEquals("$label no CPU sampling", 0L, stats[4])
        } else {
            assertTrue("$label fallback explains path", stats[3] != 0L)
            assertEquals("$label required fallback mask", requiredMask, stats[3] and requiredMask)
        }
    }
    private fun imageStatsJson(stats: LongArray) = JSONObject().put("tapsNs", stats[0])
        .put("activeHostWriteBytes", stats[1]).put("gpuUsed", stats[2])
        .put("fallbackReasonMask", stats[3]).put("cpuSampleNs", stats[4])
        .put("samplingPath", if (stats[2] == 1L) "gpu" else "cpu_reference")
    private fun runtimeCounter(name: String): Long? = runCatching { Debug.getRuntimeStat(name)?.toLongOrNull() }.getOrNull()
    private fun counterDelta(before: Long?, after: Long?): Long? =
        if (before != null && after != null && after >= before) after - before else null

    private data class PoolOutput(val inv: IntArray, val counts: IntArray, val x: FloatArray,
        val pos: FloatArray, val edges: IntArray, val attr: FloatArray, val summary: IntArray, val sampled: FloatArray)
    private fun output(capacity: Int, channels: Int, activeNodes: Int, spare: Int = 13) = PoolOutput(
        IntArray(capacity) { -7 }, IntArray(capacity) { -7 }, FloatArray(capacity * channels) { poison },
        FloatArray(capacity * 3) { poison }, IntArray(capacity * 2) { -7 }, FloatArray(capacity * 3) { poison },
        IntArray(3) { -7 }, FloatArray(activeNodes * channels + spare) { poison })
    private fun samePool(label: String, n: Int, channels: Int, expected: PoolOutput, actual: PoolOutput) {
        assertArrayEquals("$label summary", expected.summary, actual.summary)
        val clusters = expected.summary[0]
        val edges = expected.summary[1]
        assertEquals("$label error flag", 0, expected.summary[2])
        assertTrue("$label clusters", clusters in 1..n)
        assertArrayEquals("$label inv", expected.inv.copyOf(n), actual.inv.copyOf(n))
        assertArrayEquals("$label counts", expected.counts.copyOf(clusters), actual.counts.copyOf(clusters))
        bits("$label pool features", expected.x.copyOf(clusters * channels), actual.x.copyOf(clusters * channels))
        bits("$label pool positions", expected.pos.copyOf(clusters * 3), actual.pos.copyOf(clusters * 3))
        assertArrayEquals("$label pool edges", expected.edges.copyOf(edges * 2), actual.edges.copyOf(edges * 2))
        bits("$label pool attributes", expected.attr.copyOf(edges * 3), actual.attr.copyOf(edges * 3))
    }
    private fun untouched(label: String, out: PoolOutput) {
        for ((name, values) in listOf("inv" to out.inv, "counts" to out.counts,
            "edges" to out.edges, "summary" to out.summary)) assertTrue("$label $name", values.all { it == -7 })
        for ((name, values) in listOf("x" to out.x, "pos" to out.pos, "attr" to out.attr, "sampled" to out.sampled)) {
            assertTrue("$label $name", values.all { it.toRawBits() == poison.toRawBits() })
        }
    }
    private fun config(n: Int, channels: Int) = intArrayOf(n, 1, 1, channels, 128, 1, 4, 16, 64, 0)
    private fun scales() = floatArrayOf(1f, 1f, 1f, 1f, 1f / 320, 1f / 215, .1f)
    private val selfEdge get() = intArrayOf(0, 0)

    private fun configure(capacity: Int, eventChannels: Int, imageChannels: Int, h: Int, w: Int) {
        native(DagrGraphNative.configure(capacity, 16, 128, 215, 320, eventChannels, 1, 5))
        native(DagrGraphNative.configurePool(capacity, capacity, eventChannels + imageChannels, 128, capacity))
        native(DagrGraphNative.configurePoolImage(eventChannels, imageChannels, h, w, 215, 320))
    }

    private fun boundaryPositions(h: Int, w: Int): FloatArray {
        fun axis(model: Int, feature: Int): List<Float> {
            val values = linkedSetOf(-0f, 0f, Math.nextUp(0f), .25f, .5f, .75f, Math.nextDown(1f))
            if (feature > 1) for (pixel in listOf(1, (feature - 1) / 2, feature - 1).distinct()) {
                val center = pixel.toFloat() * (model - 1).toFloat() / ((feature - 1).toFloat() * model)
                for (candidate in floatArrayOf(Math.nextDown(center), center, Math.nextUp(center))) {
                    if (candidate >= 0f && candidate < 1f) values.add(candidate)
                }
            }
            return values.toList()
        }
        val xs = axis(320, w)
        val ys = axis(215, h)
        return FloatArray(xs.size * ys.size * 3).also { pos ->
            var node = 0
            for (x in xs) for (y in ys) {
                pos[3 * node] = x; pos[3 * node + 1] = y; pos[3 * node + 2] = 0f
                node++
            }
        }
    }

    @Test
    fun sampledInputsMatchCpuRawBitsAtLegalBoundariesAndThroughResize() {
        native(DagrGraphNative.create(context.assets))
        val rows = JSONArray()
        try {
            native(DagrGraphNative.setResidentDescriptors(true))
            native(DagrGraphNative.setPoolInputRegions(false))
            val eventValues = floatArrayOf(-0f, 0f, Float.MIN_VALUE, -Float.MIN_VALUE,
                Float.fromBits(0x007fffff), -Float.fromBits(0x007fffff), java.lang.Float.MIN_NORMAL,
                -java.lang.Float.MIN_NORMAL, 16_777_216f, 1f, -16_777_216f, -1f, .125f, -.125f)
            val normalValues = floatArrayOf(-0f, 0f, .125f, -.125f, 1f, -1f, 16_777_216f, -16_777_216f)
            val shapes = listOf(Triple(1, 1, 1), Triple(4, 1, 5), Triple(4, 5, 1), Triple(7, 3, 5),
                Triple(16, 108, 160), Triple(64, 54, 80), Triple(65, 3, 5))
            for (gpuExpected in listOf(true, false)) for ((channels, h, w) in shapes) {
                val profile = if (gpuExpected) "normal_features_gpu" else "subnormal_features_cpu_fallback"
                val eventChannels = 3
                val fullPos = boundaryPositions(h, w)
                val capacity = fullPos.size / 3
                val values = if (gpuExpected) normalValues else eventValues
                val feature = FloatArray(channels * h * w) { index -> values[(index + index / (h * w)) % values.size] }
                // Even the singleton fallback shape must contain a subnormal feature. Event
                // subnormals remain in both profiles and must be copied without forcing fallback.
                if (!gpuExpected) feature[0] = Float.MIN_VALUE
                configure(capacity, eventChannels, channels, h, w)
                for (n in listOf(capacity, 1, maxOf(2, capacity / 3), capacity)) {
                    // Same configure call must remain reusable; a later shape invalidates and rebuilds it.
                    native(DagrGraphNative.configurePoolImage(eventChannels, channels, h, w, 215, 320))
                    val pos = fullPos.copyOf(n * 3)
                    val events = FloatArray(n * eventChannels) { eventValues[it % eventValues.size] }
                    val eventBefore = events.copyOf(); val featureBefore = feature.copyOf(); val posBefore = pos.copyOf()
                    val total = eventChannels + channels
                    val cpu = FloatArray(n * total)
                    DagrImageNative.sampleAlignedInto(feature, channels, h, w, pos, 215, 320,
                        events, eventChannels, cpu, total, eventChannels)
                    val reference = output(capacity, total, n)
                    native(DagrGraphNative.runPool(cpu, pos, IntArray(n), selfEdge, config(n, total), scales(),
                        reference.inv, reference.counts, reference.x, reference.pos, reference.edges, reference.attr, reference.summary))
                    val actual = output(capacity, total, n)
                    native(DagrGraphNative.runPoolWithImage(events, feature, pos, IntArray(n), selfEdge,
                        config(n, total), scales(), actual.inv, actual.counts, actual.x, actual.pos,
                        actual.edges, actual.attr, actual.summary, actual.sampled))
                    bits("$channels/$h/$w N=$n complete sampled input", cpu, actual.sampled.copyOf(cpu.size))
                    assertTrue("Diagnostic sampled spare tail", actual.sampled.drop(cpu.size).all { it.toRawBits() == poison.toRawBits() })
                    samePool("$channels/$h/$w N=$n", n, total, reference, actual)
                    bits("Event input unchanged", eventBefore, events); bits("Feature input unchanged", featureBefore, feature)
                    bits("Position input unchanged", posBefore, pos)
                    val stats = DagrGraphNative.poolImageStats()
                    checkImageStats("$profile $channels/$h/$w N=$n", stats, gpuExpected, if (gpuExpected) 0L else 2L)
                    rows.put(JSONObject().put("channels", channels).put("height", h).put("width", w).put("nodes", n)
                        .put("profile", profile).put("rawBitsIdentical", true).put("nativeStats", imageStatsJson(stats)))
                }
            }
        } finally {
            DagrGraphNative.destroy()
            save("dagr-pool-image-boundaries.json", JSONObject().put("rows", rows)
                .put("scope", "pool-legal x/y in [0,1), image-pixel boundary neighbors; ordinary features require GPU sampling, subnormal features require original CPU sampling fallback; event signed zeros/subnormals are raw-copied in both paths; negative pool coordinates are rejected, not a GPU sampler oracle"))
        }
    }

    @Test
    fun numericGuardPreservesTinyValuesAndNormalOperandCancellationByCpuFallback() {
        data class Case(val name: String, val feature: FloatArray, val expectedBits: Int,
            val gpuExpected: Boolean, val requiredMask: Long, val inputsNormal: Boolean)
        val cases = listOf(
            Case("ordinary", floatArrayOf(1f, 3f), 2f.toRawBits(), true, 0, true),
            Case("feature_subnormal", floatArrayOf(Float.fromBits(2), Float.fromBits(2)), 2, false, 2, false),
            Case("tiny_normal_products", floatArrayOf(java.lang.Float.MIN_NORMAL, java.lang.Float.MIN_NORMAL),
                java.lang.Float.MIN_NORMAL.toRawBits(), false, 64, true),
            // Exactly .5/.5 taps: both products are normal, but their sequential sum is -2^-127.
            Case("normal_operand_cancellation", floatArrayOf(Float.fromBits(0x0c000000), Float.fromBits(0x8c000001.toInt())),
                0x80400000.toInt(), false, 64, true))
        val rows = JSONArray()
        native(DagrGraphNative.create(context.assets))
        try {
            native(DagrGraphNative.setResidentDescriptors(true))
            native(DagrGraphNative.setPoolInputRegions(false))
            configure(4, 1, 1, 1, 2)
            native(DagrGraphNative.configurePoolImage(1, 1, 1, 2, 2, 2))
            val pos = floatArrayOf(.25f, 0f, 0f)
            val event = floatArrayOf(-0f)
            for (case in cases) {
                val cpu = FloatArray(2)
                DagrImageNative.sampleAlignedInto(case.feature, 1, 1, 2, pos, 2, 2, event, 1, cpu, 2, 1)
                assertEquals("${case.name} exact CPU oracle", case.expectedBits, cpu[1].toRawBits())
                if (case.inputsNormal) assertTrue("${case.name} has normal feature operands", case.feature.all {
                    val exponent = (it.toRawBits() ushr 23) and 255
                    exponent in 1..254
                })
                val out = output(4, 2, 1)
                native(DagrGraphNative.runPoolWithImage(event, case.feature, pos, IntArray(1), selfEdge,
                    config(1, 2), scales(), out.inv, out.counts, out.x, out.pos, out.edges, out.attr, out.summary, out.sampled))
                bits("${case.name} entire sampled input", cpu, out.sampled.copyOf(2))
                assertTrue("${case.name} sampled tail", out.sampled.drop(2).all { it.toRawBits() == poison.toRawBits() })
                val stats = DagrGraphNative.poolImageStats()
                checkImageStats(case.name, stats, case.gpuExpected, case.requiredMask)
                if (case.inputsNormal) assertEquals("${case.name} is not feature-subnormal fallback", 0L, stats[3] and 2L)
                rows.put(JSONObject().put("case", case.name).put("rawBitsIdentical", true)
                    .put("featureRawBits", JSONArray(case.feature.map { it.toRawBits() }))
                    .put("sampledImageRawBits", cpu[1].toRawBits()).put("nativeStats", imageStatsJson(stats)))
            }
        } finally {
            DagrGraphNative.destroy()
            save("dagr-pool-image-numeric-guard.json", JSONObject().put("rows", rows)
                .put("scope", "model 2x2, feature 1x2, x=.25/y=0 gives two exact .5 taps; unsafe arithmetic is validated on the original CPU fallback, not claimed GPU denormal preservation"))
        }
    }

    @Test
    fun invalidLateInputsLeaveEveryOutputUntouchedAndRecover() {
        native(DagrGraphNative.create(context.assets))
        try {
            val capacity = 16; val eventChannels = 3; val imageChannels = 4; val total = 7; val n = 8
            configure(capacity, eventChannels, imageChannels, 3, 5)
            val baseEvents = FloatArray(n * eventChannels) { (it - 9) * .125f }
            val baseFeature = FloatArray(imageChannels * 3 * 5) { (it - 19) * .0625f }
            val basePos = FloatArray(n * 3) { if (it % 3 == 2) 0f else .125f + (it % 5) * .125f }
            val cpu = FloatArray(n * total)
            DagrImageNative.sampleAlignedInto(baseFeature, imageChannels, 3, 5, basePos, 215, 320,
                baseEvents, eventChannels, cpu, total, eventChannels)
            val invalidCases = listOf("eventNaN", "eventInf", "featureNaN", "featureInf", "positionNaN",
                "negativeTinyX", "negativeX", "oneX", "eventShort", "featureShort", "positionShort", "sampledShort", "channels")
            for (bad in invalidCases) {
                var events = baseEvents.copyOf(); var feature = baseFeature.copyOf(); var pos = basePos.copyOf()
                val cfg = config(n, total)
                var out = output(capacity, total, n)
                when (bad) {
                    "eventNaN" -> events[events.lastIndex] = Float.NaN
                    "eventInf" -> events[events.lastIndex] = Float.NEGATIVE_INFINITY
                    "featureNaN" -> feature[feature.lastIndex] = Float.NaN
                    "featureInf" -> feature[feature.lastIndex] = Float.POSITIVE_INFINITY
                    "positionNaN" -> pos[pos.lastIndex] = Float.NaN
                    "negativeTinyX" -> pos[3 * (n - 1)] = -Float.MIN_VALUE
                    "negativeX" -> pos[3 * (n - 1)] = -.01f
                    "oneX" -> pos[3 * (n - 1)] = 1f
                    "eventShort" -> events = events.copyOf(events.size - 1)
                    "featureShort" -> feature = feature.copyOf(feature.size - 1)
                    "positionShort" -> pos = pos.copyOf(pos.size - 1)
                    "sampledShort" -> out = out.copy(sampled = FloatArray(n * total - 1) { poison })
                    "channels" -> cfg[3] = total - 1
                }
                assertFalse("$bad must be rejected", DagrGraphNative.runPoolWithImage(events, feature, pos, IntArray(n),
                    selfEdge, cfg, scales(), out.inv, out.counts, out.x, out.pos, out.edges, out.attr, out.summary, out.sampled))
                assertTrue("$bad explains rejection", DagrGraphNative.lastError().isNotEmpty())
                untouched(bad, out)
                val recovered = output(capacity, total, n)
                native(DagrGraphNative.runPoolWithImage(baseEvents, baseFeature, basePos, IntArray(n), selfEdge,
                    config(n, total), scales(), recovered.inv, recovered.counts, recovered.x, recovered.pos,
                    recovered.edges, recovered.attr, recovered.summary, recovered.sampled))
                bits("Recovery after $bad", cpu, recovered.sampled.copyOf(cpu.size))
                assertEquals(0, recovered.summary[2])
            }
            save("dagr-pool-image-rejections.json", JSONObject().put("cases", JSONArray(invalidCases))
                .put("allCallerOutputsUntouched", true).put("recovered", true))
        } finally { DagrGraphNative.destroy() }
    }

    @Test
    fun recorded70773NodePool1InputMatchesEveryCpuElement() {
        val events = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val rgb = DagrGolden("golden_rgb_dsec0", File(root, "golden_rgb_dsec0"))
        val pos = events.floats("event_pos")
        val eventX = events.floats("block1_x")
        val feature = rgb.floats("feature_1")
        val n = 70_773; val eventChannels = 16; val imageChannels = 64; val total = 80
        assertArrayEquals(intArrayOf(n, eventChannels), events.shape("block1_x"))
        assertEquals(n * 3, pos.size)
        assertEquals(imageChannels * 54 * 80, feature.size)
        val expected = FloatArray(n * total)
        DagrImageNative.sampleAlignedInto(feature, imageChannels, 54, 80, pos, 215, 320,
            eventX, eventChannels, expected, total, eventChannels)
        native(DagrGraphNative.create(context.assets))
        try {
            native(DagrGraphNative.configure(n, 16, 128, 215, 320, eventChannels, 1, 5))
            // This test's large voxel only exercises sampling; one cluster avoids a quadratic
            // 70773-cluster bitmap. The full pipeline test separately checks the production graph.
            native(DagrGraphNative.configurePool(n, 1, total, 128, 1))
            native(DagrGraphNative.configurePoolImage(eventChannels, imageChannels, 54, 80, 215, 320))
            val sampled = FloatArray(n * total + 17) { poison }
            val summary = IntArray(3)
            val singleClusterScales = scales().also { it[2] = 2f }
            native(DagrGraphNative.runPoolWithImage(eventX, feature, pos, IntArray(n), selfEdge, config(n, total), singleClusterScales,
                null, null, FloatArray(total), FloatArray(3), IntArray(2), FloatArray(3), summary, sampled))
            assertArrayEquals(intArrayOf(1, 0, 0), summary)
            for (i in expected.indices) if (expected[i].toRawBits() != sampled[i].toRawBits()) {
                fail("Recorded 70773x80 sampled input differs at row ${i / total}, channel ${i % total}")
            }
            for (i in expected.size until sampled.size) assertEquals(poison.toRawBits(), sampled[i].toRawBits())
            val stats = DagrGraphNative.poolImageStats()
            checkImageStats("Recorded 70773-node input must exercise GPU sampling", stats, true)
            save("dagr-pool-image-recorded-input.json", JSONObject().put("nodes", n).put("channels", total)
                .put("elementsCompared", expected.size).put("rawBitsIdentical", true).put("spareTailUntouched", true)
                .put("nativeStats", imageStatsJson(stats))
                .put("scope", "real block1_x/event_pos plus recorded feature_1; CPU sampleAlignedInto vs GPU sampled input before pooling; one diagnostic cluster, not production pool graph"))
        } finally { DagrGraphNative.destroy() }
    }

    @Test
    fun rejectedExplicitEdgesRequireResidentGraphReloadBeforeRecovery() {
        native(DagrGraphNative.create(context.assets))
        try {
            val n = 8; val capacity = 16; val total = 7
            configure(capacity, 3, 4, 3, 5)
            val eventX = FloatArray(n * 3) { (it - 7) * .125f }
            val feature = FloatArray(4 * 3 * 5) { (it - 19) * .0625f }
            val pos = FloatArray(n * 3) { if (it % 3 == 2) 0f else .1f + (it % 4) * .15f }
            val graph = IntArray(2 * n) { i -> if (i < n) (i + n - 1) % n else i - n }
            fun run(edges: IntArray?, features: FloatArray = feature): Pair<Boolean, PoolOutput> {
                val out = output(capacity, total, n)
                val ok = DagrGraphNative.runPoolWithImage(eventX, features, pos, IntArray(n), edges,
                    config(n, total), scales(), out.inv, out.counts, out.x, out.pos, out.edges, out.attr,
                    out.summary, out.sampled)
                return ok to out
            }
            native(DagrGraphNative.uploadGraph(graph, n, n))
            val first = run(null)
            native(first.first)
            for (bad in listOf("endpoint", "lateFeatureNaN")) {
                native(DagrGraphNative.uploadGraph(graph, n, n))
                val badFeatures = feature.copyOf().also { if (bad == "lateFeatureNaN") it[it.lastIndex] = Float.NaN }
                val explicit = if (bad == "endpoint") intArrayOf(n, 0) else selfEdge
                val rejected = run(explicit, badFeatures)
                assertFalse("$bad explicit call must fail", rejected.first)
                untouched("$bad explicit failure", rejected.second)
                val staleResident = run(null)
                assertFalse("$bad must not reuse overwritten/invalidated resident graph", staleResident.first)
                untouched("$bad stale resident failure", staleResident.second)
                native(DagrGraphNative.uploadGraph(graph, n, n))
                val restored = run(null)
                native(restored.first)
                samePool("Reload after $bad", n, total, first.second, restored.second)
                bits("Reload sampled input after $bad", first.second.sampled, restored.second.sampled)
            }
            save("dagr-pool-image-resident-recovery.json", JSONObject().put("failedExplicitInvalidatesResidentGraph", true)
                .put("staleResidentRejected", true).put("reuploadRestoresRawBits", true))
        } finally { DagrGraphNative.destroy() }
    }

    private data class Inputs(val pos: FloatArray, val polarity: FloatArray, val rgb: DagrRgbResult)
    private fun inputs(): Inputs {
        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val polarity = g.floats("event_polarity")
        assertEquals(70_773, polarity.size)
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx"), requestedBackend = DagrRgbBackend.CPU).use {
            it.run(g.floats("image"), DagrRgbInputValidation.NATIVE, DagrRgbOutputCopy.REFERENCE)
        }
        return Inputs(g.floats("event_pos"), polarity, rgb)
    }
    private fun heads(expected: DagrEventResult, actual: DagrEventResult) {
        assertEquals(expected.poolNodeCounts, actual.poolNodeCounts); assertEquals(expected.poolEdgeCounts, actual.poolEdgeCounts)
        assertEquals(2, expected.heads.size); assertEquals(2, actual.heads.size)
        expected.heads.zip(actual.heads).forEachIndexed { i, (a, b) ->
            bits("head$i cls", a.cls, b.cls); bits("head$i reg", a.reg, b.reg); bits("head$i obj", a.obj, b.obj)
        }
    }
    private fun pipeline() = DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets),
        reuseBuffers = true, residentStages = true, reuseHostScratch = false, batchHeads = true)

    @Test
    fun wholePipelineStagesMatchWhenCandidateGrowsFirstAndAfterRejectedInput() {
        val input = inputs()
        val rows = JSONArray()
        repeat(2) { cycle ->
            pipeline().use { pipeline ->
                native(DagrGraphNative.setResidentDescriptors(true)); native(DagrGraphNative.setPoolInputRegions(false))
                for (n in listOf(1000, input.polarity.size, 1000, 0, 1, input.polarity.size)) {
                    val pos = input.pos.copyOf(n * 3); val polarity = input.polarity.copyOf(n)
                    val captured = ArrayList<DagrEventStageOutput>()
                    val candidate = pipeline.run(pos, polarity, input.rgb, batchHeadMode = true, poolImageMode = true) { s ->
                        captured.add(s.copy(values = s.values.copyOf(), positions = s.positions.copyOf(),
                            edges = s.edges?.copyOf(), clusterCounts = s.clusterCounts?.copyOf()))
                    }
                    val stats = DagrGraphNative.poolImageStats()
                    var index = 0
                    val reference = pipeline.run(pos, polarity, input.rgb, batchHeadMode = true, poolImageMode = false) { s ->
                        assertTrue("No extra reference callbacks", index < captured.size)
                        val a = captured[index++]
                        assertEquals(a.stage, s.stage); assertEquals(a.nodeCount, s.nodeCount); assertEquals(a.channels, s.channels)
                        assertEquals(a.edgeCount, s.edgeCount); bits("${s.stage} values", a.values, s.values)
                        bits("${s.stage} positions", a.positions, s.positions)
                        assertArrayEquals(a.edges, s.edges); assertArrayEquals(a.clusterCounts, s.clusterCounts)
                    }
                    assertEquals(if (n == 0) 0 else 21, captured.size); assertEquals(captured.size, index)
                    heads(reference, candidate)
                    assertArrayEquals("Ordinary later pools preserve last withImage stats", stats, DagrGraphNative.poolImageStats())
                    if (n > 0) {
                        checkImageStats("Pipeline N=$n", stats, true)
                        assertEquals(1, candidate.timings.count { it.stage == "pool1_image" })
                        assertFalse(candidate.timings.any { it.stage == "image_sample1" || it.stage == "pool1" })
                        assertEquals(1, reference.timings.count { it.stage == "image_sample1" })
                        assertEquals(1, reference.timings.count { it.stage == "pool1" })
                    }
                    rows.put(JSONObject().put("cycle", cycle).put("nodes", n).put("rawStageBitsIdentical", true)
                        .put("callbacks", JSONArray(captured.map { it.stage }))
                        .put("nativeStats", if (n > 0) imageStatsJson(stats) else JSONObject.NULL))
                }
                val invalid = input.pos.copyOf().also { it[it.size - 3] = -.01f }
                assertTrue(runCatching {
                    pipeline.run(invalid, input.polarity, input.rgb, batchHeadMode = true, poolImageMode = true)
                }.exceptionOrNull() is IllegalArgumentException)
                val restored = pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = true, poolImageMode = true)
                heads(pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = true, poolImageMode = false), restored)
            }
        }
        save("dagr-pool-image-pipeline-bits.json", JSONObject().put("rows", rows).put("rejectionRecovered", true))
    }

    @Test
    fun shortInterleavedAbbaReportsUploadTapsCpuAllocationAndGpu() {
        val input = inputs(); val groups = JSONArray()
        val order = listOf(false, true, true, false)
        var completed = false
        try {
            pipeline().use { pipeline ->
                native(DagrGraphNative.setResidentDescriptors(true)); native(DagrGraphNative.setPoolInputRegions(false))
                val reference = pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = true, poolImageMode = false)
                for (mode in listOf(false, true)) repeat(3) {
                    heads(reference, pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = true, poolImageMode = mode))
                    if (mode) checkImageStats("GPU warmup", DagrGraphNative.poolImageStats(), true)
                }
                repeat(8) { group ->
                    val beforeThermal = thermal()
                    assertTrue("Cool phone before pool-image group", beforeThermal < PowerManager.THERMAL_STATUS_SEVERE)
                    val results = arrayOfNulls<DagrEventResult>(4)
                    val walls = LongArray(4); val cpu = LongArray(4); val process = LongArray(4)
                    val stats = arrayOfNulls<LongArray>(4)
                    val bytesBefore = arrayOfNulls<Long>(4); val bytesAfter = arrayOfNulls<Long>(4)
                    val gcBefore = arrayOfNulls<Long>(4); val gcAfter = arrayOfNulls<Long>(4)
                    for (leg in order.indices) {
                        // Single-key ART reads and all JSON/raw-bit checks are outside CPU/wall
                        // timing. Counter deltas can include the lightweight counter bookkeeping.
                        gcBefore[leg] = runtimeCounter("art.gc.gc-count")
                        bytesBefore[leg] = runtimeCounter("art.gc.bytes-allocated")
                        val processBefore = Process.getElapsedCpuTime(); val cpuBefore = Debug.threadCpuTimeNanos()
                        val started = System.nanoTime()
                        val result = pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = true, poolImageMode = order[leg])
                        val finished = System.nanoTime()
                        val cpuAfter = Debug.threadCpuTimeNanos(); val processAfter = Process.getElapsedCpuTime()
                        bytesAfter[leg] = runtimeCounter("art.gc.bytes-allocated")
                        gcAfter[leg] = runtimeCounter("art.gc.gc-count")
                        results[leg] = result; walls[leg] = finished - started
                        cpu[leg] = if (cpuBefore >= 0 && cpuAfter >= cpuBefore) cpuAfter - cpuBefore else -1
                        process[leg] = processAfter - processBefore
                        if (order[leg]) stats[leg] = DagrGraphNative.poolImageStats()
                    }
                    val afterThermal = thermal()
                    val samples = JSONArray()
                    val combined = DoubleArray(4)
                    for (leg in order.indices) {
                        val result = requireNotNull(results[leg])
                        // Verify all measured heads only after the four timed legs have finished.
                        heads(reference, result)
                        combined[leg] = result.timings.filter { if (order[leg]) it.stage == "pool1_image"
                            else it.stage == "image_sample1" || it.stage == "pool1" }.sumOf { it.wallNs }.toDouble()
                        val nativeStats = stats[leg]
                        if (order[leg]) checkImageStats("ABBA group $group leg $leg", requireNotNull(nativeStats), true)
                        samples.put(JSONObject().put("leg", leg).put("poolImageMode", order[leg])
                            .put("wallNs", result.wallNs).put("callWallNs", walls[leg]).put("threadCpuNs", if (cpu[leg] >= 0) cpu[leg] else JSONObject.NULL)
                            .put("processCpuMs", process[leg]).put("gpuNs", result.gpuNs).put("pool1CombinedWallNs", combined[leg])
                            .put("nativeStats", nativeStats?.let { imageStatsJson(it) } ?: JSONObject.NULL)
                            .put("artBytesAllocatedBefore", bytesBefore[leg] ?: JSONObject.NULL)
                            .put("artBytesAllocatedAfter", bytesAfter[leg] ?: JSONObject.NULL)
                            .put("artBytesAllocatedDelta", counterDelta(bytesBefore[leg], bytesAfter[leg]) ?: JSONObject.NULL)
                            .put("artGcCountBefore", gcBefore[leg] ?: JSONObject.NULL)
                            .put("artGcCountAfter", gcAfter[leg] ?: JSONObject.NULL)
                            .put("artGcCountDelta", counterDelta(gcBefore[leg], gcAfter[leg]) ?: JSONObject.NULL)
                            .put("headRawBitsIdentical", true)
                            .put("stages", JSONArray(result.timings.map { t -> JSONObject().put("stage", t.stage).put("wallNs", t.wallNs)
                                .put("engineWallNs", t.engineWallNs).put("prepareNs", t.prepareNs).put("dispatchWallNs", t.dispatchWallNs)
                                .put("gpuNs", t.gpuNs).put("readbackNs", t.readbackNs) })))
                    }
                    groups.put(JSONObject().put("group", group).put("thermalBefore", beforeThermal).put("thermalAfter", afterThermal)
                        .put("thermalStatusUnchanged", beforeThermal == afterThermal).put("samples", samples)
                        .put("referenceCombinedMeanNs", (combined[0] + combined[3]) / 2)
                        .put("candidateCombinedMeanNs", (combined[1] + combined[2]) / 2)
                        .put("referenceCallWallMeanNs", (walls[0].toDouble() + walls[3]) / 2)
                        .put("candidateCallWallMeanNs", (walls[1].toDouble() + walls[2]) / 2))
                    assertTrue("Pool-image group reached severe thermal", afterThermal < PowerManager.THERMAL_STATUS_SEVERE)
                }
            }
            completed = true
        } finally {
            save("dagr-pool-image-interleaved-abba.json", JSONObject().put("groups", groups).put("nodes", input.polarity.size).put("completed", completed)
                .put("config", JSONObject().put("residentDescriptors", true).put("batchHeads", true).put("reuseHostScratch", false).put("poolInputRegions", false))
                .put("scope", "same warm pipeline/input; only pool1 sampling location changes; 3 warmups per mode then 8 mini ABBA groups (32 runs); no sampled-input diagnostic readback; all measured heads checked against reference after each group")
                .put("timingScope", "call wall encloses only pipeline.run; CPU intervals also exclude native stats, single-key ART reads, raw-bit validation and JSON; ART deltas bracket each leg and may include lightweight counter bookkeeping; missing or non-monotonic counters are null")
                .put("nativeStatsScope", "latest candidate tapsNs/activeHostWriteBytes/gpuUsed/fallbackReasonMask/cpuSampleNs; reference null avoids attributing sticky candidate stats; active host writes are not a measurement of all Vulkan transfers")
                .put("thermalScope", "unchanged thermal status does not establish fixed CPU/GPU frequency"))
        }
    }
}
