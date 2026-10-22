package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/** Conformance of serialized diagnostic gates/timestamps, not production performance. */
@RunWith(AndroidJUnit4::class)
class DagrKernelProfileDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private fun native(ok: Boolean) = assertTrue(DagrGraphNative.lastError(), ok)
    private fun profile() = LongArray(DagrGraphNative.KERNEL_PROFILE_COUNT).also {
        native(DagrGraphNative.readDetailedKernelProfile(it))
    }
    private fun bits(a: FloatArray, b: FloatArray) {
        assertEquals(a.size, b.size)
        for (i in a.indices) {
            assertTrue("Non-finite output at $i", b[i].isFinite())
            assertEquals("Profiling changed output at $i", a[i].toRawBits(), b[i].toRawBits())
        }
    }
    private fun check(path: Int, slot: Int, nodes: Int, ids: List<Int>): LongArray {
        val p = profile()
        assertEquals(DagrGraphNative.KERNEL_PROFILE_COUNT, DagrGraphNative.KERNEL_PROFILE_NAMES.size)
        assertEquals(1L, p[1]); assertEquals(path.toLong(), p[4])
        assertEquals(slot.toLong(), p[5]); assertEquals(nodes.toLong(), p[6])
        assertTrue(p[3] > 0)
        if (p[7] == 0L) {
            assertEquals("Unsupported GPU is explicit", 2L, p[2]); assertEquals(0L, p[0])
            return p
        }
        assertEquals("Completed queries must be available", 1L, p[0]); assertEquals(1L, p[2])
        assertEquals(ids.size.toLong(), p[8])
        val coarse = LongArray(DagrGraphNative.TIMING_COUNT).also {
            native(DagrGraphNative.readTimings(DagrGraphNative.TIMING_BLOCK, it))
        }
        assertEquals("Parent uses the unmodified coarse timestamp pair", coarse[3], p[9])
        assertTrue(p[10] >= 0)
        if (p[12] == 1L) assertTrue(p[11] >= 0) else assertEquals(-1L, p[11])
        for (i in 0 until 5) {
            assertEquals(if (i < ids.size) ids[i].toLong() else 0L, p[13 + 2 * i])
            if (i < ids.size) {
                val duration = p[14 + 2 * i]
                assertTrue("Kernel $i has elapsed diagnostic GPU time", duration >= 0)
                if (p[9] >= 0) assertTrue("An isolated child must remain inside its coarse parent", duration <= p[9])
            }
            else assertEquals("Unused query must not leak old stamps", -1L, p[14 + 2 * i])
        }
        // No parent=sum(children) assertion. Diagnostic gates/timestamps perturb this
        // run, original memory dependencies remain, and fused arithmetic is indivisible.
        return p
    }
    private fun row(p: LongArray) = JSONObject().also { out ->
        DagrGraphNative.KERNEL_PROFILE_NAMES.forEachIndexed { i, name -> out.put(name, p[i]) }
    }

    @Test fun block1RealDispatchesPreserveBitsAndDoNotLeakAcrossFailuresOrEngineLifetimes() {
        val source = DagrCheckpointSource(context.assets)
        val cache = HashMap<String, FloatArray>()
        fun tensor(bundle: String, key: String) = cache.getOrPut("$bundle/$key") { source.floats(bundle, key) }
        val n = 65
        val pi = IntArray(n * 3) { i -> when (i % 3) {
            0 -> 100 + (i / 3) % 8
            1 -> 80 + (i / 3) / 8
            else -> (i / 3) * 100
        } }
        val pos = FloatArray(n * 3) { i -> pi[i] / when (i % 3) { 0 -> 320f; 1 -> 215f; else -> 1_000_000f } }
        val x = FloatArray(n * 19) { ((it * 19 % 211) - 105) / 67f }
        val rows = JSONArray()
        repeat(2) { cycle ->
            native(DagrGraphNative.create(context.assets))
            try {
                assertEquals("New engine is OFF", 0L, profile()[1])
                native(DagrGraphNative.selectSlot(7))
                native(DagrGraphNative.configure(n, 16, 128, 215, 320, 19, 16, 5))
                native(DagrGraphNative.uploadWeights(tensor("golden_block1", "W_spline"), tensor("golden_block1", "W_root")))
                native(DagrGraphNative.uploadOffsetLut(tensor("lut_layer1", "LUT_layer1"), 4))
                native(DagrGraphNative.uploadBlock1Params(tensor("block1_params", "LUT_conv2"),
                    tensor("block1_params", "R_conv2"), tensor("block1_params", "W_skip_lin"),
                    tensor("block1_params", "BN1"), tensor("block1_params", "BN2"),
                    tensor("block1_params", "BN_skip"), 4, 16, 16, 1e-5f))
                for ((lanes, fused) in listOf(128 to true, 128 to false, 0 to false)) {
                    fun run() = FloatArray(n * 16).also {
                        native(DagrGraphNative.poisonOutputs())
                        native(DagrGraphNative.runBlock1(pi, x, pos, n, 4, 10_000, 320f, 215f, 4, it, lanes, fused))
                    }
                    native(DagrGraphNative.setDetailedKernelProfiling(false))
                    val reference = run()
                    assertEquals(0L, profile()[0]); assertEquals(0L, profile()[1])
                    native(DagrGraphNative.setDetailedKernelProfiling(true))
                    assertEquals(0L, profile()[0])
                    repeat(2) {
                        bits(reference, run())
                        val p = check(if (fused) 1 else if (lanes > 0) 2 else 3, 7, n,
                            if (fused) listOf(1, 6, 7) else listOf(1, 2, 3, 4, 5))
                        rows.put(row(p).put("cycle", cycle))
                        assertFalse(DagrGraphNative.readDetailedKernelProfile(LongArray(DagrGraphNative.KERNEL_PROFILE_COUNT - 1)))
                        assertArrayEquals("Invalid read must retain the labelled snapshot", p, profile())
                    }
                    assertFalse(DagrGraphNative.runBlock1(pi, x, pos, 0, 4, 10_000, 320f, 215f, 4, FloatArray(n * 16), lanes, fused))
                    assertEquals(0L, profile()[0]); assertEquals(4L, profile()[2]); assertEquals(0L, profile()[8])
                    native(DagrGraphNative.setDetailedKernelProfiling(false))
                    bits(reference, run())
                    assertEquals(0L, profile()[0]); assertEquals(0L, profile()[1])
                }
            } finally { DagrGraphNative.destroy() }
        }
        assertFalse(DagrGraphNative.setDetailedKernelProfiling(true))
        File(context.filesDir, "dagr-kernel-profile-checks.json").writeText(JSONObject()
            .put("scope", "Diagnostic conformance only; tiny synthetic inputs are not speed evidence")
            .put("measurement", DagrGraphNative.KERNEL_PROFILE_MEASUREMENT)
            .put("diagnosticGateAndTimestampEffectsIncluded", true)
            .put("productionPerformanceEvidence", false)
            .put("rows", rows).toString(2))
    }

    @Test fun layer2ProfilesFourRealKernelsThroughSlotSwitchesAndGrowth() {
        val source = DagrCheckpointSource(context.assets)
        val prefix = "backbone_layer2_conv_block"
        val cin = source.shape("golden_deep", "W_${prefix}1_conv_weight")[1]
        val cache = HashMap<String, FloatArray>()
        fun tensor(bundle: String, key: String) = cache.getOrPut("$bundle/$key") { source.floats(bundle, key) }
        fun bn(key: String) = tensor("golden_deep", "${key}_running_mean") +
            tensor("golden_deep", "${key}_running_var") + tensor("golden_deep", "${key}_weight") +
            tensor("golden_deep", "${key}_bias")
        native(DagrGraphNative.create(context.assets))
        try {
            for ((index, n) in listOf(1, 65, 129, 3).withIndex()) {
                val slot = index % 2
                native(DagrGraphNative.selectSlot(slot))
                native(DagrGraphNative.configure(n, 16, 1, 215, 320, cin, 64, 5))
                native(DagrGraphNative.uploadWeights(tensor("golden_deep", "W_${prefix}1_conv_weight"),
                    tensor("golden_deep", "W_${prefix}1_conv_lin_weight")))
                native(DagrGraphNative.uploadLayerParams(tensor("golden_deep", "W_${prefix}2_conv_weight"),
                    tensor("golden_deep", "W_${prefix}2_conv_lin_weight"), tensor("golden_head", "W_${prefix}2_lin_mlp_weight"),
                    bn("P_${prefix}1_norm_module"), bn("P_${prefix}2_norm_module"), bn("P_${prefix}2_norm_skip_module"), 64, 64, 1e-5f))
                val x = FloatArray(n * cin) { ((it * 17 % 203) - 100) / 71f }
                val pos = FloatArray(n * 3) { i -> when (i % 3) {
                    0 -> .1f + (i / 3 % 100) * .001f
                    1 -> .1f + (i / 3 / 100) * .001f
                    else -> (i / 3) * .0001f
                } }
                val e = n * 2 - 1
                val edges = IntArray(e * 2)
                var k = 0
                for (node in 0 until n) {
                    edges[k] = node; edges[e + k++] = node
                    if (node > 0) { edges[k] = node - 1; edges[e + k++] = node }
                }
                for ((lanes, convOnly) in listOf(0 to false, 128 to false, 0 to true)) {
                    native(DagrGraphNative.setDeepPackedEpilogue(lanes))
                    fun run() = FloatArray(n * 64).also {
                        native(DagrGraphNative.poisonOutputs())
                        native(DagrGraphNative.runLayer(edges, e, x, pos, n, .0625f, convOnly, it))
                    }
                    native(DagrGraphNative.setDetailedKernelProfiling(false))
                    val reference = run()
                    native(DagrGraphNative.setDetailedKernelProfiling(true))
                    bits(reference, run())
                    val p = check(if (convOnly) 5 else 4, slot, n, if (convOnly) listOf(2, 3) else listOf(2, 3, 4, 5))
                    native(DagrGraphNative.selectSlot(1 - slot))
                    assertArrayEquals("Snapshot belongs to its producer, not the newly selected slot", p, profile())
                    native(DagrGraphNative.selectSlot(slot))
                    bits(reference, run())
                    assertTrue(profile()[3] > p[3])
                    assertFalse(DagrGraphNative.runLayer(edges, -1, x, pos, n, .0625f, convOnly, FloatArray(n * 64)))
                    assertEquals(0L, profile()[0]); assertEquals(4L, profile()[2])
                }
            }
        } finally { DagrGraphNative.destroy() }
    }
}
