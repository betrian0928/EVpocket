package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.MessageDigest

/** Required external RGB export fixture; run after pushing it into app-private dagr-rgb/. */
@RunWith(AndroidJUnit4::class)
class DagrRgbDeviceTest {
    private fun runner(golden: DagrGolden, label: String): DagrRgbRunner {
        val args = InstrumentationRegistry.getArguments()
        val backend = DagrRgbBackend.valueOf(args.getString("dagrRgbBackend") ?: "CPU")
        val profile = if (args.getString("dagrRgbProfile") == "true") File(root(), "profile-${backend.name}-$label") else null
        return DagrRgbRunner(checkedModel(golden), requestedBackend = backend, profilePrefix = profile)
    }

    private fun logProfile(runner: DagrRgbRunner) {
        runner.endProfiling()?.let { println("DAGR_RGB_PROFILE_JSON " + JSONObject().put("path", it)
            .put("requestedBackend", runner.requestedBackend.name)) }
    }

    private fun root(): File {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        return File(InstrumentationRegistry.getArguments().getString("dagrRgbDir") ?:
            File(instrumentation.targetContext.filesDir, "dagr-rgb").absolutePath)
    }

    private fun fixture(): DagrGolden {
        val name = InstrumentationRegistry.getArguments().getString("dagrRgbFixture") ?: "golden_rgb_synthetic"
        return DagrGolden(name, File(root(), name))
    }

    private fun checkedModel(golden: DagrGolden): File {
        val model = File(root(), "dagr_rgb.onnx")
        assertTrue("Push DAGr RGB export before running: $model", model.isFile)
        val hash = MessageDigest.getInstance("SHA-256")
        model.inputStream().use { input ->
            val buffer = ByteArray(1 shl 18)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                hash.update(buffer, 0, count)
            }
        }
        val hex = hash.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        assertEquals("model vs fixture SHA-256", golden.manifest.getString("model_sha256"), hex)
        return model
    }

    private fun assertTensor(name: String, got: FloatArray, expected: FloatArray) {
        val (absolute, index) = DagrGolden.maxAbsDiff(got, expected)
        val scale = maxOf(1f, DagrGolden.maxAbs(expected))
        assertTrue("$name non-finite or normalized max error ${absolute / scale} at $index (absolute=$absolute)",
            absolute.isFinite() && scale.isFinite() && absolute / scale < 1e-4f)
        println("DAGR_RGB_TENSOR_JSON " + JSONObject().put("name", name)
            .put("elements", got.size).put("maxAbs", absolute.toDouble())
            .put("normalizedMaxAbs", (absolute / scale).toDouble()))
    }

    private fun assertDetections(label: String, got: List<DagrDetection>, golden: DagrGolden) {
        val expectedLabels = golden.ints("${label}_labels")
        val expectedScores = golden.floats("${label}_scores")
        val expectedBoxes = golden.floats("${label}_boxes")
        assertEquals("$label count", expectedLabels.size, got.size)
        assertArrayEquals("$label labels", expectedLabels, got.map { it.classId }.toIntArray())
        assertTensor("${label}_scores", got.map { it.score }.toFloatArray(), expectedScores)
        val boxes = FloatArray(got.size * 4)
        for ((i, d) in got.withIndex()) {
            boxes[4 * i] = d.x1; boxes[4 * i + 1] = d.y1
            boxes[4 * i + 2] = d.x2; boxes[4 * i + 3] = d.y2
        }
        assertTensor("${label}_boxes", boxes, expectedBoxes)
    }

    @Test
    fun rgbFeaturesSamplingAndDetectionsMatchTorch() {
        val golden = fixture()
        runner(golden, "correctness").use { runner ->
            val result = runner.run(golden.floats("image"))
            for ((index, map) in result.features.withIndex()) {
                assertTensor("feature_$index", map.values, golden.floats("feature_$index"))
                val sampled = DagrImageSampling.sampleAligned(map.values, map.channels, map.height, map.width,
                    golden.floats("sample_pos"), DagrRgbRunner.MODEL_HEIGHT, DagrRgbRunner.MODEL_WIDTH)
                assertTensor("sampled_feature_$index", sampled, golden.floats("sampled_feature_$index"))
            }
            for ((index, head) in result.heads.withIndex()) {
                assertTensor("cls_$index", head.cls, golden.floats("cls_$index"))
                assertTensor("reg_$index", head.reg, golden.floats("reg_$index"))
                assertTensor("obj_$index", head.obj, golden.floats("obj_$index"))
            }
            for (filtered in listOf(false, true)) {
                val detections = DagrHeadPostprocessor.decode(result.heads, DagrRgbRunner.MODEL_WIDTH,
                    DagrRgbRunner.MODEL_HEIGHT, filtering = filtered)
                assertDetections(if (filtered) "filtered" else "unfiltered", detections, golden)
            }
            println("DAGR_RGB_CORRECTNESS_JSON " + JSONObject().put("requestedBackend", runner.requestedBackend.name)
                .put("availableProviders", JSONArray(runner.availableProviders))
                .put("modelSha256", golden.manifest.getString("model_sha256"))
                .put("inputSource", golden.manifest.optString("input_source", "export fixture"))
                .put("rgbOnly", true).put("inferenceNs", result.inferenceNs).put("totalNs", result.totalNs))
            logProfile(runner)
        }
    }

    @Test
    fun repeatedRgbInferenceReportsHostTimings() {
        val golden = fixture()
        val image = golden.floats("image")
        runner(golden, "timing").use { runner ->
            repeat(2) { runner.run(image) }
            val rows = JSONArray()
            repeat(5) {
                val result = runner.run(image)
                assertTensor("repeat_cls_0", result.heads[0].cls, golden.floats("cls_0"))
                rows.put(JSONObject().put("prepareNs", result.prepareNs).put("inferenceNs", result.inferenceNs)
                    .put("outputCopyNs", result.outputCopyNs).put("totalNs", result.totalNs))
            }
            println("DAGR_RGB_TIMING_JSON " + JSONObject().put("requestedBackend", runner.requestedBackend.name)
                .put("availableProviders", JSONArray(runner.availableProviders))
                .put("profiling", InstrumentationRegistry.getArguments().getString("dagrRgbProfile") == "true")
                .put("threads", 2).put("warmup", 2).put("samples", rows)
                .put("scope", "RGB subnetwork with input validation and output copies; excludes camera, event branch, detection decode"))
            logProfile(runner)
        }
    }
}
