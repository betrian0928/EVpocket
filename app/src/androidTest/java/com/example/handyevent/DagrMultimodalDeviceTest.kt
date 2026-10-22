package com.example.handyevent

import android.graphics.BitmapFactory
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.security.MessageDigest

/** Actual RGB inference + complete event pipeline, against an independent Torch CPU oracle.
 * The replay benchmark is already prepared in the model's plane; this is not an
 * uncalibrated camera association experiment. External fixtures are required, never skipped.
 */
@RunWith(AndroidJUnit4::class)
class DagrMultimodalDeviceTest {
    private val instrumentation get() = InstrumentationRegistry.getInstrumentation()
    private fun root() = File(instrumentation.targetContext.filesDir, "dagr-rgb")
    private fun external(name: String) = DagrGolden(name, File(root(), name))

    private class CheckpointSource : DagrTensorSource {
        private val bundles = HashMap<String, DagrGolden>()
        private fun bundle(name: String) = bundles.getOrPut(name) { DagrGolden(name) }
        private fun checkName(bundle: String, name: String) {
            val valid = when (bundle) {
                "golden_block1" -> name == "W_spline" || name == "W_root"
                "lut_layer1" -> name == "LUT_layer1"
                "block1_params" -> name in setOf("LUT_conv2", "R_conv2", "W_skip_lin", "BN1", "BN2", "BN_skip")
                "golden_deep", "golden_head" -> name.startsWith("W_") || name.startsWith("P_")
                else -> false
            }
            check(valid) { "Production inference requested a non-checkpoint tensor: $bundle/$name" }
        }
        override fun floats(bundle: String, name: String): FloatArray {
            checkName(bundle, name)
            return bundle(bundle).floats(name)
        }
        override fun shape(bundle: String, name: String): IntArray {
            checkName(bundle, name)
            return bundle(bundle).shape(name)
        }
    }

    private fun runner(golden: DagrGolden): DagrRgbRunner {
        val model = File(root(), "dagr_rgb.onnx")
        val digest = MessageDigest.getInstance("SHA-256")
        model.inputStream().use { input ->
            val bytes = ByteArray(1 shl 18)
            while (true) {
                val size = input.read(bytes)
                if (size < 0) break
                digest.update(bytes, 0, size)
            }
        }
        val hash = digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        assertEquals("RGB model identity", golden.manifest.getString("model_sha256"), hash)
        val backend = DagrRgbBackend.valueOf(InstrumentationRegistry.getArguments().getString("dagrRgbBackend") ?: "CPU")
        return DagrRgbRunner(model, requestedBackend = backend)
    }

    private fun near(name: String, actual: FloatArray, expected: FloatArray) {
        val (error, index) = DagrGolden.maxAbsDiff(actual, expected)
        val normalized = error / maxOf(1f, DagrGolden.maxAbs(expected))
        assertTrue("$name normalized max error=$normalized at $index (absolute=$error)",
            normalized.isFinite() && normalized < 1e-4f)
        println("DAGR_MULTIMODAL_TENSOR_JSON " + JSONObject().put("name", name)
            .put("elements", actual.size).put("normalizedMaxAbs", normalized.toDouble()))
    }

    private fun compareHeads(prefix: String, heads: List<DagrHeadScale>, golden: DagrGolden) {
        heads.forEachIndexed { scale, head ->
            near("${prefix}_cls_$scale", head.cls, golden.floats("${prefix}_cls_$scale"))
            near("${prefix}_reg_$scale", head.reg, golden.floats("${prefix}_reg_$scale"))
            near("${prefix}_obj_$scale", head.obj, golden.floats("${prefix}_obj_$scale"))
        }
    }

    private fun compareDetections(label: String, detections: List<DagrDetection>, golden: DagrGolden) {
        assertArrayEquals("$label labels/order", golden.ints("${label}_labels"), detections.map { it.classId }.toIntArray())
        near("${label}_scores", detections.map { it.score }.toFloatArray(), golden.floats("${label}_scores"))
        val boxes = FloatArray(detections.size * 4)
        detections.forEachIndexed { i, d ->
            boxes[4 * i] = d.x1; boxes[4 * i + 1] = d.y1
            boxes[4 * i + 2] = d.x2; boxes[4 * i + 3] = d.y2
        }
        near("${label}_boxes", boxes, golden.floats("${label}_boxes"))
    }

    @Test
    fun eventBackboneAndHeadsMatchIndependentCpuReference() {
        val fixtureName = InstrumentationRegistry.getArguments().getString("dagrEventFixture") ?: "golden_event_singleton"
        val golden = external(fixtureName)
        val pos = golden.floats("event_pos")
        val polarity = golden.floats("event_polarity")
        val paired = if (fixtureName == "golden_event_dsec0") pairedReplayImage() else null
        val image = paired?.input?.bgrChw ?: golden.floats("image")
        assertArrayEquals("Selected source image vs independent reference", golden.floats("image"), image, 0f)
        val expectedStages = setOf("block1", "pool1", "layer2", "pool2", "layer3", "pool3", "layer4", "pool4", "layer5") +
            (1..2).flatMap { k -> listOf("stem$k", "cls_conv$k", "reg_conv$k", "cls_pred$k", "reg_pred$k", "obj_pred$k") }
        runner(golden).use { rgbRunner ->
            val rgb = rgbRunner.run(image)
            DagrEventPipeline(instrumentation.targetContext.assets, DagrCheckpointSource(instrumentation.targetContext.assets), reuseBuffers=true, residentStages=true).use { pipeline ->
                val seen = HashSet<String>()
                val event = pipeline.run(pos, polarity, rgb) { stage ->
                    assertTrue("Unexpected/repeated stage ${stage.stage}", stage.stage in expectedStages && seen.add(stage.stage))
                    near("${stage.stage}_x", stage.values, golden.floats("${stage.stage}_x"))
                    near("${stage.stage}_pos", stage.positions, golden.floats("${stage.stage}_pos"))
                    stage.edges?.let { assertArrayEquals("${stage.stage}_edges", golden.ints("${stage.stage}_edges"), it) }
                    stage.clusterCounts?.let { counts ->
                        if (golden.has("${stage.stage}_counts")) assertArrayEquals(golden.ints("${stage.stage}_counts"), counts)
                    }
                }
                assertEquals(expectedStages, seen)
                compareHeads("event", event.heads, golden)
                val fused = event.heads.zip(rgb.heads) { e, i -> DagrHeadPostprocessor.fuseAligned(e, i) }
                compareHeads("fused", fused, golden)
                val detections = DagrHeadPostprocessor.decode(fused, 320, 215)
                compareDetections("filtered", detections, golden)
                compareDetections("unfiltered", DagrHeadPostprocessor.decode(fused, 320, 215, filtering = false), golden)
                paired?.let { assertTrue("Stream/clock changed during inference", it.pairing.isCurrent(it.match)) }
                println("DAGR_MULTIMODAL_CORRECTNESS_JSON " + JSONObject().put("fixture", fixtureName)
                    .put("eventNodes", polarity.size).put("stages", seen.size).put("detections", detections.size)
                    .put("rgbBackend", rgbRunner.requestedBackend.name).put("rgbNs", rgb.totalNs)
                    .put("eventWallNs", event.wallNs).put("observerNs", event.observerNs).put("eventGpuNs", event.gpuNs)
                    .put("poolNodes", JSONArray(event.poolNodeCounts)).put("poolEdges", JSONArray(event.poolEdgeCounts))
                    .put("scope", "actual RGB + event baseline in prepared benchmark plane; correctness run includes observer checks"))
                // Persistent owners; setup/file checks are outside the repeated wall measurement.
                repeat(2) {
                    val start = System.nanoTime()
                    val repeatedRgb = rgbRunner.run(image)
                    val repeatedEvent = pipeline.run(pos, polarity, repeatedRgb)
                    val decoded = DagrHeadPostprocessor.decode(repeatedEvent.heads.zip(repeatedRgb.heads) { e, i ->
                        DagrHeadPostprocessor.fuseAligned(e, i)
                    }, 320, 215)
                    val end = System.nanoTime()
                    compareHeads("event", repeatedEvent.heads, golden)
                    compareDetections("filtered", decoded, golden)
                    paired?.let { assertTrue(it.pairing.isCurrent(it.match)) }
                    println("DAGR_MULTIMODAL_TIMING_JSON " + JSONObject().put("fixture", fixtureName)
                        .put("iteration", it).put("rgbNs", repeatedRgb.totalNs).put("eventWallNs", repeatedEvent.wallNs)
                        .put("eventGpuNs", repeatedEvent.gpuNs).put("totalNs", end - start).put("detections", decoded.size)
                        .put("stages", JSONArray(repeatedEvent.timings.map { row -> JSONObject().put("stage", row.stage)
                            .put("wallNs", row.wallNs).put("gpuNs", row.gpuNs) }))
                        .put("scope", "prepared image tensor through detections; includes host graph/weight work; excludes camera/USB/preprocessing"))
                }
            }
        }
    }

    @Test
    fun changingWindowSizesAndEmptyWindowDoNotReuseState() {
        val large = external("golden_event_dsec0")
        val small = external("golden_event_singleton")
        val image = large.floats("image")
        assertArrayEquals("Both cases use the same paired image", image, small.floats("image"), 0f)
        runner(large).use { rgbRunner ->
            val rgb = rgbRunner.run(image)
            DagrEventPipeline(instrumentation.targetContext.assets, DagrCheckpointSource(instrumentation.targetContext.assets), reuseBuffers=true, residentStages=true).use { pipeline ->
                for ((index, fixture) in listOf(large, null, small, large).withIndex()) {
                    val event = pipeline.run(fixture?.floats("event_pos") ?: FloatArray(0),
                        fixture?.floats("event_polarity") ?: FloatArray(0), rgb)
                    val fused = event.heads.zip(rgb.heads) { e, i -> DagrHeadPostprocessor.fuseAligned(e, i) }
                    val detections = DagrHeadPostprocessor.decode(fused, 320, 215)
                    if (fixture == null) {
                        assertEquals(0L, event.gpuNs)
                        assertTrue(event.timings.isEmpty())
                        assertEquals(DagrHeadPostprocessor.decode(rgb.heads, 320, 215), detections)
                    } else {
                        compareHeads("event", event.heads, fixture)
                        compareDetections("filtered", detections, fixture)
                    }
                    println("DAGR_MULTIMODAL_TRANSITION_JSON " + JSONObject().put("step", index)
                        .put("nodes", fixture?.shape("event_pos")?.get(0) ?: 0)
                        .put("detections", detections.size).put("gpuNs", event.gpuNs))
                }
            }
        }
    }

    @Test
    fun emptyEventsProduceExactlyRgbOnlyDetections() {
        val golden = external("golden_rgb_dsec0")
        runner(golden).use { rgbRunner ->
            val rgb = rgbRunner.run(golden.floats("image"))
            DagrEventPipeline(instrumentation.targetContext.assets, DagrCheckpointSource(instrumentation.targetContext.assets), reuseBuffers=true, residentStages=true).use { pipeline ->
                val result = pipeline.run(FloatArray(0), FloatArray(0), rgb)
                assertTrue(result.timings.isEmpty())
                assertEquals(0L, result.gpuNs)
                val fused = result.heads.zip(rgb.heads) { e, i -> DagrHeadPostprocessor.fuseAligned(e, i) }
                assertEquals(DagrHeadPostprocessor.decode(rgb.heads, 320, 215), DagrHeadPostprocessor.decode(fused, 320, 215))
            }
        }
    }

    @Test
    fun realReplayPngPreprocessingMatchesDesktop() {
        val paired = pairedReplayImage()
        assertTrue(paired.pairing.isCurrent(paired.match))
        paired.pairing.reset(3, 4)
        assertFalse("An in-flight result survived a stream reset", paired.pairing.isCurrent(paired.match))
        println("DAGR_PAIRING_RESET_JSON " + JSONObject().put("resetInvalidatesMatch", true))
    }

    private class ReplayPair(val input: DagrImageInput, val pairing: EventRgbTimePairing,
        val match: EventRgbTimePairing.Match)

    private fun pairedReplayImage(): ReplayPair {
        val golden = external("dsec_replay_0")
        val bitmap = requireNotNull(BitmapFactory.decodeFile(File(root(), "dsec_replay_0/image_source.png").absolutePath))
        try {
            val pixels = IntArray(bitmap.width * bitmap.height)
            bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
            val bytes = ByteArray(pixels.size * 3)
            for (i in pixels.indices) {
                bytes[3 * i] = (pixels[i] ushr 16).toByte()
                bytes[3 * i + 1] = (pixels[i] ushr 8).toByte()
                bytes[3 * i + 2] = pixels[i].toByte()
            }
            val replay = external("dsec_replay_0").manifest
            val imageUs = replay.getLong("image_timestamp_us")
            val firstUs = replay.getLong("first_event_timestamp_us")
            val lastUs = replay.getLong("last_event_timestamp_us")
            // Translate this recorded shared dataset clock into a synthetic phone epoch.
            // This tests temporal selection, not physical phone/event synchronization.
            val phoneAnchor = 10_000_000_000L
            val frame = OwnedRgbFrame.takeOwnership(bytes, bitmap.width, bitmap.height,
                bitmap.width, bitmap.height, 0, 0, 0, phoneAnchor, RgbTimestampSource.REALTIME, 2)
            val pairing = EventRgbTimePairing().also { it.reset(1, 2) }
            assertEquals(EventRgbTimePairing.Admission.ACCEPTED, pairing.offer(frame))
            val nextNs = phoneAnchor + (replay.getLong("next_image_timestamp_us") - imageUs) * 1000
            val decoy = OwnedRgbFrame.takeOwnership(byteArrayOf(0, 0, 0), 1, 1,
                1, 1, 0, 0, 0, nextNs, RgbTimestampSource.REALTIME, 2)
            pairing.offer(decoy)
            val window = EventWindowTime(1, firstUs, lastUs, imageUs)
            assertEquals(EventRgbTimePairing.Unpaired.NO_CLOCK_RELATION,
                pairing.select(window, nextNs).unpaired)
            pairing.setClockRelation(EventRgbClockRelation(1, 2, imageUs, phoneAnchor,
                firstUs, lastUs, 0, "DSEC replay manifest shared clock; synthetic phone epoch"))
            val match = pairing.select(window, nextNs).match
                ?: throw AssertionError("Recorded image/event reference did not pair")
            assertSame("Window-start image must win over the next timestamp", frame, match.frame)
            assertEquals(0L, match.worstCaseSkewNs)
            val input = DagrImagePreprocessor.prepare(match.frame, DagrImageRoi(0, 0, bitmap.width, 430))
            assertArrayEquals("Pinned OpenCV uint8 preprocessing", golden.floats("image"), input.bgrChw, 0f)
            assertTrue(pairing.isCurrent(match))
            println("DAGR_REPLAY_PAIRING_JSON " + JSONObject().put("eventReferenceUs", imageUs)
                .put("firstEventUs", firstUs).put("lastEventUs", lastUs)
                .put("selectedImageNs", match.frame.timestampNs).put("decoyNextImageNs", nextNs)
                .put("syntheticPhoneEpoch", true).put("physicalSynchronizationMeasured", false)
                .put("preprocessingBitwiseEqual", true))
            return ReplayPair(input, pairing, match)
        } finally { bitmap.recycle() }
    }
}
