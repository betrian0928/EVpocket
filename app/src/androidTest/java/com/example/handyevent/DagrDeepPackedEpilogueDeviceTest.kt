package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Scheduling-only candidate: every changed activation must retain its original bits. */
@RunWith(AndroidJUnit4::class)
class DagrDeepPackedEpilogueDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    private fun native(ok: Boolean) = assertTrue(DagrGraphNative.lastError(), ok)
    private fun bits(label: String, expected: FloatArray, actual: FloatArray) {
        assertEquals("$label shape", expected.size, actual.size)
        for (i in expected.indices) if (expected[i].toRawBits() != actual[i].toRawBits())
            fail("$label differs at $i: ${expected[i]} vs ${actual[i]}")
        assertTrue("$label finite", actual.all { it.isFinite() })
    }

    @Test fun onlineResidualTailPreservesBitsAcrossOddNodesAndEngineSlots() {
        val source = DagrCheckpointSource(context.assets)
        val prefix = "backbone_layer2_conv_block"
        val cin = source.shape("golden_deep", "W_${prefix}1_conv_weight")[1]
        val cout = 64
        fun tensor(bundle: String, key: String) = source.floats(bundle, key)
        fun bn(key: String) = tensor("golden_deep", "${key}_running_mean") +
            tensor("golden_deep", "${key}_running_var") + tensor("golden_deep", "${key}_weight") +
            tensor("golden_deep", "${key}_bias")
        fun configure(n: Int) {
            native(DagrGraphNative.configure(n, 16, 1, 215, 320, cin, cout, 5))
            native(DagrGraphNative.uploadWeights(tensor("golden_deep", "W_${prefix}1_conv_weight"),
                tensor("golden_deep", "W_${prefix}1_conv_lin_weight")))
            native(DagrGraphNative.uploadLayerParams(
                tensor("golden_deep", "W_${prefix}2_conv_weight"),
                tensor("golden_deep", "W_${prefix}2_conv_lin_weight"),
                tensor("golden_head", "W_${prefix}2_lin_mlp_weight"),
                bn("P_${prefix}1_norm_module"), bn("P_${prefix}2_norm_module"),
                bn("P_${prefix}2_norm_skip_module"), cout, cout, 1e-5f))
        }
        native(DagrGraphNative.create(context.assets))
        try {
            assertFalse("Invalid lanes must be rejected", DagrGraphNative.setDeepPackedEpilogue(32))
            for ((index, n) in listOf(1, 2, 3, 63, 64, 65, 127, 129, 257, 3).withIndex()) {
                native(DagrGraphNative.selectSlot(index % 2))
                configure(n)
                val x = FloatArray(n * cin) { ((it * 19 % 211) - 105) / 67f }
                val pos = FloatArray(n * 3) { i -> when (i % 3) {
                    0 -> .1f + (i / 3 % 100) * .001f
                    1 -> .1f + (i / 3 / 100) * .001f
                    else -> (i / 3) * .0001f
                } }
                val edgeCount = 2 * n - 1
                val edges = IntArray(edgeCount * 2)
                var edge = 0
                for (node in 0 until n) {
                    edges[edge] = node; edges[edgeCount + edge] = node; edge++
                    if (node > 0) { edges[edge] = node - 1; edges[edgeCount + edge] = node; edge++ }
                }
                fun run(lanes: Int): FloatArray {
                    native(DagrGraphNative.setDeepPackedEpilogue(lanes))
                    // Switch away and back after setting the mode: the experiment is
                    // owned by the engine, never accidentally restored from slot state.
                    native(DagrGraphNative.selectSlot((index + 1) % 2))
                    native(DagrGraphNative.selectSlot(index % 2))
                    native(DagrGraphNative.poisonOutputs())
                    return FloatArray(n * cout).also {
                        native(DagrGraphNative.runLayer(edges, edgeCount, x, pos, n, .0625f, false, it))
                    }
                }
                val reference = run(0)
                for (lanes in listOf(64, 128, 0)) bits("n=$n lanes=$lanes", reference, run(lanes))
                assertFalse(DagrGraphNative.setDeepPackedEpilogue(-1))
            }
        } finally { DagrGraphNative.destroy() }
        assertFalse("Destroyed engine must reject the setter", DagrGraphNative.setDeepPackedEpilogue(64))
    }

    @Test fun realDsecPipelinePreservesStageAndHeadBitsThroughGrowthAndEmptyWindows() {
        val root = File(context.filesDir, "dagr-rgb")
        val golden = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val positions = golden.floats("event_pos")
        val polarity = golden.floats("event_polarity")
        DagrQnnEnvironment.prepare(context)
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx"), 1, DagrRgbBackend.QNN,
            qnn = DagrQnnOptions(strict = true, contextCache = File(root, "dagr_rgb_qnn_ctx_test.onnx")))
            .use { it.run(golden.floats("image")) }
        val rows = JSONArray()
        DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
            residentStages = true, residentDescriptors = true, batchHeads = true, poolImageSampling = true,
            nativeBlockInput = true, nativeBlockBridge = true).use { pipeline ->
            for (n in listOf(1000, 0, 1, 65, 20000, polarity.size, 1000)) {
                val pos = positions.copyOf(3 * n); val pol = polarity.copyOf(n)
                val reference = linkedMapOf<String, DagrEventStageOutput>()
                val a = pipeline.run(pos, pol, rgb, deepPackedEpilogueMode = 0) { stage ->
                    reference[stage.stage] = stage.copy(values = stage.values.copyOf(),
                        positions = stage.positions.copyOf(), edges = stage.edges?.copyOf(),
                        clusterCounts = stage.clusterCounts?.copyOf())
                }
                // The repeat controls the existing tiny t-coordinate variation caused
                // by atomic pool member ordering. Features/heads never use a tolerance.
                for (lanes in listOf(0, 64, 128, 0)) {
                    var maxPositionAbs = 0f
                    val seen = mutableSetOf<String>()
                    val b = pipeline.run(pos, pol, rgb, deepPackedEpilogueMode = lanes) { stage ->
                        assertTrue(seen.add(stage.stage))
                        val r = reference.getValue(stage.stage)
                        bits("n=$n lanes=$lanes ${stage.stage}", r.values, stage.values)
                        assertArrayEquals(r.edges, stage.edges)
                        assertArrayEquals(r.clusterCounts, stage.clusterCounts)
                        // Existing end-to-end direct-input conformance bound; only t
                        // reduction order may vary. Spatial coordinates remain exact.
                        assertEquals(r.positions.size, stage.positions.size)
                        for (i in r.positions.indices) {
                            val difference = kotlin.math.abs(r.positions[i] - stage.positions[i])
                            maxPositionAbs = maxOf(maxPositionAbs, difference)
                            if (i % 3 != 2) assertEquals("Spatial position bits", r.positions[i].toRawBits(), stage.positions[i].toRawBits())
                            else assertTrue("Pool t must stay within existing 1e-6 bound", difference <= 1e-6f)
                        }
                    }
                    assertEquals(reference.keys, seen)
                    a.heads.zip(b.heads).forEachIndexed { k, (x, y) ->
                        bits("head$k cls", x.cls, y.cls); bits("head$k reg", x.reg, y.reg)
                        bits("head$k obj", x.obj, y.obj)
                    }
                    assertEquals(a.poolNodeCounts, b.poolNodeCounts)
                    assertEquals(a.poolEdgeCounts, b.poolEdgeCounts)
                    rows.put(JSONObject().put("nodes", n).put("lanes", lanes)
                        .put("stageCount", seen.size).put("featureAndHeadBitsMatch", true)
                        .put("positionMaxAbs", maxPositionAbs.toDouble())
                        .put("poolNodeCounts", JSONArray(b.poolNodeCounts)))
                }
            }
        }
        File(context.filesDir, "dagr-deep-packed-epilogue-checks.json").writeText(
            JSONObject().put("scope", "Conformance only; instrumentation/observer timings are not performance evidence")
                .put("rows", rows).toString(2))
    }
}
