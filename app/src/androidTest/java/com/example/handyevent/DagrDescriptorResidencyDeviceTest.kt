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

/** Descriptor bindings only: no change to weights, shader dispatches or public arrays. */
@RunWith(AndroidJUnit4::class)
class DagrDescriptorResidencyDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private fun native(ok: Boolean) = assertTrue(DagrGraphNative.lastError(), ok)
    private fun stats() = LongArray(7).also { native(DagrGraphNative.readDescriptorStats(it)) }
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun bits(label: String, expected: FloatArray, actual: FloatArray) {
        assertEquals("$label length", expected.size, actual.size)
        for (i in expected.indices) if (expected[i].toRawBits() != actual[i].toRawBits()) {
            fail("$label raw bits differ at $i")
        }
    }

    @Test fun descriptorCountersDistinguishSwitchesAndResetAcrossEngineLifetimes() {
        repeat(2) {
            native(DagrGraphNative.create(context.assets))
            try {
                assertEquals("Private pools start empty", 0L, stats()[6])
                for (slot in 0..1) {
                    native(DagrGraphNative.selectSlot(slot))
                    native(DagrGraphNative.configure(8, 16, 128, 215, 320, 1, 1, 5))
                }
                native(DagrGraphNative.setResidentDescriptors(true))
                native(DagrGraphNative.selectSlot(0))
                native(DagrGraphNative.selectSlot(1))
                native(DagrGraphNative.resetDescriptorStats())
                native(DagrGraphNative.selectSlot(0))
                native(DagrGraphNative.selectSlot(1))
                native(DagrGraphNative.selectSlot(1))
                val cached = stats()
                assertEquals(3L, cached[0]); assertEquals(2L, cached[1])
                assertTrue(cached[2] > 0)
                assertEquals("Cached switches do not rewrite descriptors", 0L, cached[3])
                assertEquals(0L, cached[4]); assertEquals(2L, cached[6])
                native(DagrGraphNative.setResidentDescriptors(false))
                native(DagrGraphNative.resetDescriptorStats())
                native(DagrGraphNative.selectSlot(0))
                native(DagrGraphNative.selectSlot(1))
                val shared = stats()
                assertEquals(2L, shared[0]); assertEquals(2L, shared[1])
                assertEquals(2L, shared[3]); assertEquals(42L, shared[4])
                assertTrue(shared[5] > 0)
                assertFalse(DagrGraphNative.readDescriptorStats(LongArray(6)))
                native(DagrGraphNative.resetDescriptorStats())
                assertTrue(stats().take(6).all { value -> value == 0L })
            } finally {
                DagrGraphNative.destroy()
            }
        }
    }

    @Test fun residentDescriptorsMatchRawBitsAfterSharedModeGrowthAndRestarts() {
        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val fullPos = g.floats("event_pos"); val fullPolarity = g.floats("event_polarity")
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx")).use { it.run(g.floats("image")) }
        repeat(2) { cycle ->
            DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
                residentStages = true, reuseHostScratch = false).use { pipeline ->
                native(DagrGraphNative.setPoolInputRegions(false))
                // The full run grows buffers in SHARED mode after private sets saw a small run.
                // Re-enabling residency must invalidate every cached binding, including head slots.
                // The second cycle also grows 1000 -> full continuously in RESIDENT mode:
                // no epoch change may hide a missing configure/growth descriptor update.
                if (cycle == 1) {
                    native(DagrGraphNative.setResidentDescriptors(true))
                    pipeline.run(fullPos.copyOf(3000), fullPolarity.copyOf(1000), rgb)
                }
                val sizes = if (cycle == 0) listOf(1000, fullPolarity.size, 1, 0, 1000)
                    else listOf(fullPolarity.size, 1, 0, 1000)
                for (n in sizes) {
                    val pos = fullPos.copyOf(3 * n); val polarity = fullPolarity.copyOf(n)
                    val referenceStages = arrayListOf<DagrEventStageOutput>()
                    native(DagrGraphNative.setResidentDescriptors(cycle == 1))
                    val reference = pipeline.run(pos, polarity, rgb) { s ->
                        referenceStages.add(s.copy(values = s.values.copyOf(), positions = s.positions.copyOf(),
                            edges = s.edges?.copyOf(), clusterCounts = s.clusterCounts?.copyOf()))
                    }
                    native(DagrGraphNative.setResidentDescriptors(cycle == 0))
                    var stageIndex = 0
                    val actual = pipeline.run(pos, polarity, rgb) { s ->
                        val r = referenceStages[stageIndex++]
                        assertEquals(r.stage, s.stage); assertEquals(r.nodeCount, s.nodeCount)
                        assertEquals(r.channels, s.channels); assertEquals(r.edgeCount, s.edgeCount)
                        bits("cycle=$cycle N=$n ${s.stage} values", r.values, s.values)
                        bits("cycle=$cycle N=$n ${s.stage} pos", r.positions, s.positions)
                        assertArrayEquals(r.edges, s.edges); assertArrayEquals(r.clusterCounts, s.clusterCounts)
                    }
                    assertEquals(referenceStages.size, stageIndex)
                    assertEquals(reference.poolNodeCounts, actual.poolNodeCounts)
                    assertEquals(reference.poolEdgeCounts, actual.poolEdgeCounts)
                    assertEquals(reference.heads.size, actual.heads.size)
                    reference.heads.zip(actual.heads).forEachIndexed { k, (a, b) ->
                        bits("head$k cls", a.cls, b.cls); bits("head$k reg", a.reg, b.reg)
                        bits("head$k obj", a.obj, b.obj)
                    }
                }
            }
        }
        println("DAGR_DESCRIPTOR_BITS_JSON " + JSONObject().put("rawBitsPassed", true).put("restarts", 2))
    }

    @Test fun failedDescriptorActivationKeepsPreviousSlotUsableAndRetryIsIsolated() {
        val g = DagrGolden("golden_block1_small")
        val n = g.shape("00_x_in")[0]
        val cin = g.shape("00_x_in")[1]
        val cout = g.shape("06_conv_official")[1]
        val x = g.floats("00_x_in"); val pos = g.floats("00_pos")
        val edges = g.ints("01_edge_index")
        val spline = g.floats("W_spline"); val rootWeight = g.floats("W_root")
        native(DagrGraphNative.create(context.assets))
        try {
            fun configure(zeroWeights: Boolean) {
                native(DagrGraphNative.configure(n, 16, 128, 215, 320, cin, cout, 5))
                native(DagrGraphNative.uploadWeights(
                    if (zeroWeights) FloatArray(spline.size) else spline,
                    if (zeroWeights) FloatArray(rootWeight.size) else rootWeight))
                native(DagrGraphNative.uploadGraph(edges, edges.size / 2, n))
            }
            fun run() = FloatArray(n * cout).also { out ->
                native(DagrGraphNative.runSpline(x, pos, n, 0.03125f, out, null, null))
            }
            configure(false)
            native(DagrGraphNative.setResidentDescriptors(true))
            val original = run()
            assertTrue("Fixture must distinguish the two slots", original.any { it != 0f })
            native(DagrGraphNative.resetDescriptorStats())
            native(DagrGraphNative.failNextDescriptorAllocationForTest())
            assertFalse("First activation of slot 1 must fail", DagrGraphNative.selectSlot(1))
            assertTrue(DagrGraphNative.lastError().contains("injected descriptor allocation failure"))
            val failed = stats()
            assertEquals("Failed activation is not a completed switch", 0L, failed[1])
            assertEquals("A null map entry is not an allocated pool", 1L, failed[6])
            // No intervening selectSlot: failure must have restored the CURRENT slot itself.
            bits("Previous slot immediately after failed activation", original, run())
            native(DagrGraphNative.selectSlot(1))
            configure(true)
            assertTrue("Retried slot has its own zero weights", run().all { it == 0f })
            assertEquals(2L, stats()[6])
            native(DagrGraphNative.selectSlot(0))
            bits("New-slot configure must not overwrite previous private bindings", original, run())
            native(DagrGraphNative.selectSlot(1))
            assertTrue(run().all { it == 0f })
        } finally {
            DagrGraphNative.destroy()
        }
    }

    @Test fun warmResidentDescriptorsReportAbba() {
        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val pos = g.floats("event_pos"); val polarity = g.floats("event_polarity")
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx")).use { it.run(g.floats("image")) }
        val rows = JSONArray()
        DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
            residentStages = true, reuseHostScratch = false).use { pipeline ->
            native(DagrGraphNative.setPoolInputRegions(false))
            for ((leg, resident) in listOf(false, true, true, false).withIndex()) {
                native(DagrGraphNative.setResidentDescriptors(resident))
                repeat(2) { pipeline.run(pos, polarity, rgb) }
                native(DagrGraphNative.resetDescriptorStats())
                val thermalBefore = thermal()
                assertTrue("Cool phone before descriptor ABBA", thermalBefore < PowerManager.THERMAL_STATUS_SEVERE)
                val samples = ArrayList<DagrEventResult>(5)
                val cpuBefore = Process.getElapsedCpuTime()
                repeat(5) { samples.add(pipeline.run(pos, polarity, rgb)) }
                val cpuAfter = Process.getElapsedCpuTime()
                val thermalAfter = thermal()
                val descriptor = stats()
                val row = JSONObject().put("leg", leg).put("residentDescriptors", resident)
                    .put("residentStages", true).put("reuseHostScratch", false).put("poolInputRegions", false)
                    .put("thermalBefore", thermalBefore).put("thermalAfter", thermalAfter)
                    .put("perfThermalStable", thermalBefore == thermalAfter)
                    .put("processCpuMs", cpuAfter - cpuBefore).put("selectSlotCalls", descriptor[0])
                    .put("selectSlotSwitches", descriptor[1]).put("selectSlotNs", descriptor[2])
                    .put("descriptorUpdateCalls", descriptor[3]).put("descriptorBindingsWritten", descriptor[4])
                    .put("descriptorUpdateNs", descriptor[5]).put("privateDescriptorPools", descriptor[6])
                    .put("samples", JSONArray(samples.map { r -> JSONObject().put("wallNs", r.wallNs)
                        .put("gpuNs", r.gpuNs).put("observerNs", r.observerNs)
                        .put("stages", JSONArray(r.timings.map { t -> JSONObject().put("stage", t.stage)
                            .put("wallNs", t.wallNs).put("engineWallNs", t.engineWallNs)
                            .put("prepareNs", t.prepareNs).put("gpuNs", t.gpuNs)
                            .put("dispatchWallNs", t.dispatchWallNs).put("readbackNs", t.readbackNs) })) }))
                rows.put(row)
                val report = JSONObject().put("legs", rows).put("nodeCount", polarity.size)
                    .put("scope", "same warm pipeline; shared/resident/resident/shared descriptor sets only")
                File(context.filesDir, "dagr-descriptor-abba.json").writeText(report.toString(2))
                println("DAGR_DESCRIPTOR_ROW_JSON $row")
                assertTrue("Descriptor ABBA reached severe thermal throttling",
                    thermalAfter < PowerManager.THERMAL_STATUS_SEVERE)
                assertTrue("Warm pipeline must switch stage slots", descriptor[1] > 0)
                if (resident) assertEquals("Warm resident sets require no writes", 0L, descriptor[4])
                else assertTrue("Shared sets must be rewritten", descriptor[4] > 0)
            }
        }
        println("DAGR_DESCRIPTOR_ABBA_JSON " + JSONObject().put("legs", rows).put("nodeCount", polarity.size))
    }
}
