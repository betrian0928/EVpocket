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
import java.security.MessageDigest

/**
 * The RGB subnetwork on the NPU (ONNX Runtime QNN provider, Qualcomm HTP, fp16 execution of
 * the fp32 model). fp16 breaks the 1e-4 tensor contract by construction, so this path is
 * accepted at DETECTION level against the fp32 reference, with the tensor error reported
 * against documented bounds. Desktop bounds (paf/rgb_fp16_sensitivity.py, CUDA fp16 of the
 * same subnetwork inside fp32 DAGr, 40 DSEC frames): tensor normalized max error <= 7.6e-3,
 * 115/115 detections at 0.3 matched with IoU >= 0.938 and |score delta| <= 0.004. The HTP's
 * arithmetic is not CUDA's, so the device numbers are recorded, not assumed.
 *
 * Requires the external fixtures golden_rgb_dsec0 and golden_event_dsec0 and the model
 * under dagr-rgb/. No camera, no accuracy claim beyond agreement with the fp32 reference.
 */
@RunWith(AndroidJUnit4::class)
class DagrRgbQnnDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(InstrumentationRegistry.getArguments().getString("dagrRgbDir")
        ?: File(context.filesDir, "dagr-rgb").absolutePath)
    private val model get() = File(root, "dagr_rgb.onnx")
    private val cache get() = File(root, "dagr_rgb_qnn_ctx_test.onnx")
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus

    // Detection-level acceptance: same labels, IoU >= 0.9 per matched box, |score delta| <= 0.02,
    // nothing missed or extra at the deployment threshold.
    private val displayThreshold = 0.3f
    private val minIou = 0.9f
    private val maxScoreDelta = 0.02f
    private val tensorBound = 2e-2f   // 2.6x the desktop maximum; a layout/precision failure is orders above

    private fun golden(name: String): DagrGolden {
        val dir = File(root, name)
        assertTrue("Push required fixture: $dir", File(dir, "manifest.json").isFile)
        return DagrGolden(name, dir)
    }

    private fun checkedModel(rgb: DagrGolden): File {
        assertTrue("Push the DAGr RGB export: $model", model.isFile)
        val digest = MessageDigest.getInstance("SHA-256")
        model.inputStream().use { input ->
            val bytes = ByteArray(1 shl 18)
            while (true) { val n = input.read(bytes); if (n < 0) break; digest.update(bytes, 0, n) }
        }
        assertEquals("model identity", rgb.manifest.getString("model_sha256"),
            digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) })
        return model
    }

    private fun qnnRunner(mode: String, strict: Boolean, useCache: Boolean): DagrRgbRunner {
        DagrQnnEnvironment.prepare(context)
        assertTrue("QNN provider missing from this ONNX Runtime build",
            "QNN" in OrtProviders.available())
        return DagrRgbRunner(model, threads = 1, requestedBackend = DagrRgbBackend.QNN,
            qnn = DagrQnnOptions(performanceMode = mode, contextCache = if (useCache) cache else null, strict = strict))
    }

    private fun tensorErrors(result: DagrRgbResult, rgb: DagrGolden): JSONArray {
        val rows = JSONArray()
        fun row(name: String, got: FloatArray, ref: FloatArray) {
            assertEquals("$name length", ref.size, got.size)
            assertTrue("$name finite", DagrImageNative.allFinite(got))
            val (abs, index) = DagrGolden.maxAbsDiff(got, ref)
            val normalized = abs / maxOf(1f, DagrGolden.maxAbs(ref))
            rows.put(JSONObject().put("name", name).put("normalizedMaxAbs", normalized.toDouble())
                .put("maxAbs", abs.toDouble()).put("at", index).put("elements", ref.size))
            assertTrue("$name normalized fp16 error $normalized exceeds the documented bound $tensorBound",
                normalized < tensorBound)
        }
        result.features.forEachIndexed { i, f -> row("feature_$i", f.values, rgb.floats("feature_$i")) }
        result.heads.forEachIndexed { i, h ->
            row("cls_$i", h.cls, rgb.floats("cls_$i")); row("reg_$i", h.reg, rgb.floats("reg_$i")); row("obj_$i", h.obj, rgb.floats("obj_$i"))
        }
        return rows
    }

    private data class Box(val label: Int, val score: Float, val x1: Float, val y1: Float, val x2: Float, val y2: Float)
    private fun iou(a: Box, b: Box): Float {
        val w = maxOf(0f, minOf(a.x2, b.x2) - maxOf(a.x1, b.x1)); val h = maxOf(0f, minOf(a.y2, b.y2) - maxOf(a.y1, b.y1))
        val inter = w * h
        val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
        return if (union <= 0f) 0f else inter / union
    }
    private fun referenceBoxes(event: DagrGolden, threshold: Float): List<Box> {
        val labels = event.ints("filtered_labels"); val scores = event.floats("filtered_scores"); val boxes = event.floats("filtered_boxes")
        return labels.indices.filter { scores[it] >= threshold }.map { Box(labels[it], scores[it], boxes[4 * it], boxes[4 * it + 1], boxes[4 * it + 2], boxes[4 * it + 3]) }
    }
    private fun toBoxes(d: List<DagrDetection>) = d.map { Box(it.classId, it.score, it.x1, it.y1, it.x2, it.y2) }

    /** Greedy same-label matching; returns the JSON report and asserts the acceptance rule. */
    private fun assertDetectionsAgree(label: String, reference: List<Box>, got: List<Box>): JSONObject {
        val used = HashSet<Int>()
        val matches = JSONArray()
        var missed = 0
        for (r in reference) {
            var best = -1; var bestIou = 0f
            for ((j, g) in got.withIndex()) if (j !in used && g.label == r.label) { val v = iou(r, g); if (v > bestIou) { bestIou = v; best = j } }
            if (best >= 0 && bestIou >= 0.5f) {
                used.add(best)
                matches.put(JSONObject().put("label", r.label).put("iou", bestIou.toDouble())
                    .put("scoreRef", r.score.toDouble()).put("scoreGot", got[best].score.toDouble()))
            } else missed++
        }
        val extra = got.size - used.size
        val report = JSONObject().put("label", label).put("reference", reference.size).put("got", got.size)
            .put("matched", matches.length()).put("missed", missed).put("extra", extra).put("matches", matches)
        assertEquals("$label: reference detections missed", 0, missed)
        assertEquals("$label: detections not in the reference", 0, extra)
        for (i in 0 until matches.length()) {
            val m = matches.getJSONObject(i)
            assertTrue("$label: IoU ${m.getDouble("iou")} below $minIou", m.getDouble("iou") >= minIou)
            assertTrue("$label: score delta above $maxScoreDelta",
                Math.abs(m.getDouble("scoreGot") - m.getDouble("scoreRef")) <= maxScoreDelta)
        }
        return report
    }

    @Test
    fun strictHtpSessionCompilesThenLoadsFromTheContextCache() {
        val rgb = golden("golden_rgb_dsec0"); checkedModel(rgb)
        cache.delete()
        val cold = qnnRunner("sustained_high_performance", strict = true, useCache = true)
        val coldNs = cold.sessionCreateNs
        assertFalse(cold.contextCacheHit)
        val coldResult = cold.run(rgb.floats("image"))
        cold.close()
        assertTrue("context cache was not written: $cache", cache.isFile && cache.length() > 0)
        val warm = qnnRunner("sustained_high_performance", strict = true, useCache = true)
        assertTrue(warm.contextCacheHit)
        val warmResult = warm.run(rgb.floats("image"))
        warm.close()
        // The cached graph must reproduce the freshly compiled one exactly.
        coldResult.heads.zip(warmResult.heads).forEachIndexed { k, (a, b) ->
            listOf("cls" to (a.cls to b.cls), "reg" to (a.reg to b.reg), "obj" to (a.obj to b.obj)).forEach { (name,pair) ->
                assertArrayEquals("${name}_$k cold vs cached", pair.first.map { it.toRawBits() }.toIntArray(),
                    pair.second.map { it.toRawBits() }.toIntArray())
            }
        }
        coldResult.features.zip(warmResult.features).forEachIndexed { k, (a,b) ->
            assertArrayEquals("feature_$k cold vs cached",a.values.map { it.toRawBits() }.toIntArray(),
                b.values.map { it.toRawBits() }.toIntArray())
        }
        println("DAGR_RGB_QNN_SESSION_JSON " + JSONObject().put("strict", true).put("coldCreateNs", coldNs)
            .put("cachedCreateNs", warm.sessionCreateNs).put("cacheBytes", cache.length())
            .put("providers", JSONArray(cold.availableProviders)).put("nativeLibraryDir", DagrQnnEnvironment.nativeLibraryDir)
            .put("scope", "strict = every node on the HTP or session creation fails; cold = ONNX to HTP compile, cached = context load"))
    }

    @Test fun corruptContextIsRecompiledBeforeBackendFallback() {
        val rgb=golden("golden_rgb_dsec0"); checkedModel(rgb)
        qnnRunner("sustained_high_performance",strict=true,useCache=true).close()
        cache.writeText("broken compiled context") // retain matching identity to exercise load failure
        qnnRunner("sustained_high_performance",strict=true,useCache=true).use { runner ->
            assertFalse(runner.contextCacheHit)
            assertNotNull(runner.cacheRecoveryReason)
            tensorErrors(runner.run(rgb.floats("image")),rgb)
        }
    }

    @Test fun explicitBackendFallbackIsReportedAndRetainsTheFp32Contract() {
        val rgb=golden("golden_rgb_dsec0"); checkedModel(rgb)
        DagrQnnEnvironment.prepare(context)
        // An invalid cache destination must fail QNN before it can overwrite the model;
        // open() may then choose CPU, and must report that choice instead of claiming QNN.
        DagrRgbRunner.open(model,threads=4,preference=listOf(DagrRgbBackend.QNN,DagrRgbBackend.CPU),
            qnn=DagrQnnOptions(strict=true,contextCache=model)).use { runner ->
            assertEquals(DagrRgbBackend.CPU,runner.requestedBackend)
            assertEquals(1,runner.fallbackReasons.size)
            assertTrue(runner.fallbackReasons.single().startsWith("QNN:"))
            val result=runner.run(rgb.floats("image"))
            fun fp32(name: String, got: FloatArray) {
                val reference=rgb.floats(name)
                assertTrue(name,DagrGolden.maxAbsDiff(got,reference).first / maxOf(1f,DagrGolden.maxAbs(reference)) < 1e-4f)
            }
            result.features.forEachIndexed { i,f -> fp32("feature_$i",f.values) }
            result.heads.forEachIndexed { i,h -> fp32("cls_$i",h.cls); fp32("reg_$i",h.reg); fp32("obj_$i",h.obj) }
            println("DAGR_RGB_FALLBACK_JSON " + JSONObject().put("actual",runner.requestedBackend.name)
                .put("reasons",JSONArray(runner.fallbackReasons)).put("fp32ContractPassed",true))
        }
        checkedModel(rgb)
    }

    @Test
    fun fp16OutputsStayWithinDocumentedBoundsAndDetectionsMatchTheFp32Reference() {
        val rgb = golden("golden_rgb_dsec0"); val event = golden("golden_event_dsec0"); checkedModel(rgb)
        assertEquals("paired fixtures", rgb.manifest.getJSONObject("streams").getJSONObject("image").getString("sha256"),
            event.manifest.getJSONObject("streams").getJSONObject("image").getString("sha256"))
        qnnRunner("sustained_high_performance", strict = true, useCache = true).use { runner ->
            val result = runner.run(rgb.floats("image"))
            val tensors = tensorErrors(result, rgb)
            // fp16 RGB heads + fp32 event heads (golden), fused and decoded exactly as production does.
            val eventHeads = (0..1).map { k ->
                val h = if (k == 0) 10 else 5; val w = if (k == 0) 14 else 7
                DagrHeadScale(h, w, if (k == 0) 22 else 43, 2, event.floats("event_cls_$k"), event.floats("event_reg_$k"), event.floats("event_obj_$k"))
            }
            val fused = eventHeads.zip(result.heads).map { (e, i) -> DagrHeadPostprocessor.fuseAligned(e, i) }
            val got = toBoxes(DagrHeadPostprocessor.decode(fused, 320, 215, confidenceThreshold = displayThreshold))
            val agreement = assertDetectionsAgree("fp16 heads + fp32 event heads @$displayThreshold", referenceBoxes(event, displayThreshold), got)
            // Informative only: the eval threshold, where fp16 can legitimately add or drop tail boxes.
            val tail = DagrHeadPostprocessor.decode(fused, 320, 215)
            println("DAGR_RGB_QNN_ACCEPTANCE_JSON " + JSONObject().put("tensors", tensors).put("detections", agreement)
                .put("evalThresholdCounts", JSONObject().put("reference", event.ints("filtered_labels").size).put("got", tail.size))
                .put("rule", "same labels, IoU >= $minIou, |score delta| <= $maxScoreDelta, none missed/extra at $displayThreshold; tensors < $tensorBound normalized")
                .put("desktopBounds", "CUDA fp16, 40 DSEC frames: tensors <= 7.6e-3, IoU >= 0.938, |score delta| <= 0.004"))
        }
    }

    @Test
    fun endToEndEventBranchOnQnnFeaturesMatchesTheFp32ReferenceDetections() {
        val rgb = golden("golden_rgb_dsec0"); val event = golden("golden_event_dsec0"); checkedModel(rgb)
        qnnRunner("sustained_high_performance", strict = true, useCache = true).use { runner ->
            val image = runner.run(rgb.floats("image"))
            DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true, residentStages = true).use { pipeline ->
                // fp16 image features now feed the event branch (sampling at nodes); everything downstream is fp32.
                val events = pipeline.run(event.floats("event_pos"), event.floats("event_polarity"), image)
                val fused = events.heads.zip(image.heads).map { (e, i) -> DagrHeadPostprocessor.fuseAligned(e, i) }
                val got = toBoxes(DagrHeadPostprocessor.decode(fused, 320, 215, confidenceThreshold = displayThreshold))
                val agreement = assertDetectionsAgree("end-to-end on QNN features @$displayThreshold", referenceBoxes(event, displayThreshold), got)
                val headRows = JSONArray()
                events.heads.forEachIndexed { k, h ->
                    fun err(got: FloatArray, ref: FloatArray) = (DagrGolden.maxAbsDiff(got, ref).first / maxOf(1f, DagrGolden.maxAbs(ref))).toDouble()
                    headRows.put(JSONObject().put("scale", k).put("cls", err(h.cls, event.floats("event_cls_$k")))
                        .put("reg", err(h.reg, event.floats("event_reg_$k"))).put("obj", err(h.obj, event.floats("event_obj_$k"))))
                }
                println("DAGR_RGB_QNN_END_TO_END_JSON " + JSONObject().put("detections", agreement)
                    .put("eventHeadErrorFromFp16Features", headRows).put("eventWallNs", events.wallNs).put("eventGpuNs", events.gpuNs)
                    .put("scope", "fp16 RGB features and heads through the fp32 Vulkan event branch; detection-level rule as above"))
            }
        }
    }

    @Test
    fun abbaTimingQnnAgainstTheCpuReference() {
        val rgb = golden("golden_rgb_dsec0"); checkedModel(rgb)
        val input = rgb.floats("image")
        data class Leg(val name: String, val backend: DagrRgbBackend, val mode: String)
        val legs = listOf(Leg("cpu4", DagrRgbBackend.CPU, ""), Leg("qnn_sustained", DagrRgbBackend.QNN, "sustained_high_performance"),
            Leg("qnn_burst", DagrRgbBackend.QNN, "burst"), Leg("qnn_sustained", DagrRgbBackend.QNN, "sustained_high_performance"),
            Leg("cpu4", DagrRgbBackend.CPU, ""))
        val rows = JSONArray()
        for ((index, leg) in legs.withIndex()) {
            assertTrue("Cool the phone first", thermal() < PowerManager.THERMAL_STATUS_SEVERE)
            val runner = if (leg.backend == DagrRgbBackend.QNN) qnnRunner(leg.mode, strict = true, useCache = true)
                else DagrRgbRunner(model, threads = 4, requestedBackend = DagrRgbBackend.CPU)
            runner.use {
                val first = it.run(input)
                if (leg.backend == DagrRgbBackend.CPU) {
                    first.heads.forEachIndexed { k, h -> val (a, _) = DagrGolden.maxAbsDiff(h.cls, rgb.floats("cls_$k")); assertTrue("cpu reference cls_$k", a / maxOf(1f, DagrGolden.maxAbs(rgb.floats("cls_$k"))) < 1e-4f) }
                } else tensorErrors(first, rgb)
                repeat(2) { _ -> it.run(input) }
                val cpuBefore = Process.getElapsedCpuTime(); val thermalBefore = thermal()
                val samples = JSONArray()
                repeat(5) { _ ->
                    val r = it.run(input)
                    samples.put(JSONObject().put("inferenceNs", r.inferenceNs).put("totalNs", r.totalNs).put("prepareNs", r.prepareNs).put("copyNs", r.outputCopyNs))
                }
                rows.put(JSONObject().put("leg", index).put("name", leg.name).put("backend", leg.backend.name).put("mode", leg.mode)
                    .put("sessionCreateNs", it.sessionCreateNs).put("contextCacheHit", it.contextCacheHit).put("samples", samples)
                    .put("processCpuMs", Process.getElapsedCpuTime() - cpuBefore).put("thermalBefore", thermalBefore).put("thermalAfter", thermal()))
            }
        }
        println("DAGR_RGB_QNN_ABBA_JSON " + JSONObject().put("legs", rows)
            .put("scope", "frozen DSEC image; cpu4 = CPU provider 4 threads (XNNPACK is not in the QNN build); 2 warmups, 5 samples per leg; processCpuMs is the whole process, so QNN legs should show it collapse"))
        File(context.filesDir, "dagr-rgb-qnn-abba.json").writeText(JSONObject().put("legs", rows).toString(2))
    }
}

/** Small indirection so tests can ask ORT what it has without constructing a runner. */
internal object OrtProviders {
    fun available(): List<String> = ai.onnxruntime.OrtEnvironment.getAvailableProviders().map { it.toString() }
}
