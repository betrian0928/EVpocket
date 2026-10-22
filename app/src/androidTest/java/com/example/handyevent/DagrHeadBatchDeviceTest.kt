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

/** Same shaders/weights/graph: compare six submitted stages with one submission per head. */
@RunWith(AndroidJUnit4::class)
class DagrHeadBatchDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private fun native(ok: Boolean) = assertTrue(DagrGraphNative.lastError(), ok)
    private fun stageNames(k: Int) = listOf("stem$k", "cls_conv$k", "reg_conv$k", "cls_pred$k", "reg_pred$k", "obj_pred$k")
    private val observerOrder get() = listOf("block1", "pool1", "layer2", "pool2", "layer3", "pool3",
        "layer4", "pool4", "layer5") + stageNames(1) + stageNames(2)

    private data class Inputs(val pos: FloatArray, val polarity: FloatArray, val rgb: DagrRgbResult)
    private fun inputs(): Inputs {
        val g = DagrGolden("golden_event_dsec0", File(root, "golden_event_dsec0"))
        val pos = g.floats("event_pos")
        val polarity = g.floats("event_polarity")
        assertEquals(70_773, polarity.size)
        assertEquals(polarity.size * 3, pos.size)
        val rgb = DagrRgbRunner(File(root, "dagr_rgb.onnx"), requestedBackend = DagrRgbBackend.CPU).use {
            it.run(g.floats("image"), DagrRgbInputValidation.NATIVE, DagrRgbOutputCopy.REFERENCE)
        }
        return Inputs(pos, polarity, rgb)
    }

    private fun bits(label: String, expected: FloatArray, actual: FloatArray) {
        assertEquals("$label length", expected.size, actual.size)
        for (i in expected.indices) if (expected[i].toRawBits() != actual[i].toRawBits()) {
            fail("$label raw bits differ at $i")
        }
    }

    private fun heads(expected: DagrEventResult, actual: DagrEventResult) {
        assertEquals(expected.poolNodeCounts, actual.poolNodeCounts)
        assertEquals(expected.poolEdgeCounts, actual.poolEdgeCounts)
        assertEquals(2, expected.heads.size)
        assertEquals(2, actual.heads.size)
        expected.heads.zip(actual.heads).forEachIndexed { k, (left, right) ->
            assertEquals(listOf(left.height, left.width, left.stride, left.classes),
                listOf(right.height, right.width, right.stride, right.classes))
            bits("head$k cls", left.cls, right.cls)
            bits("head$k reg", left.reg, right.reg)
            bits("head$k obj", left.obj, right.obj)
        }
    }

    private fun headSnapshot(result: DagrEventResult) = result.copy(heads = result.heads.map {
        it.copy(cls = it.cls.copyOf(), reg = it.reg.copyOf(), obj = it.obj.copyOf())
    })

    private fun stage(expected: DagrEventStageOutput, actual: DagrEventStageOutput) {
        assertEquals(expected.stage, actual.stage)
        assertEquals(expected.nodeCount, actual.nodeCount)
        assertEquals(expected.channels, actual.channels)
        assertEquals(expected.edgeCount, actual.edgeCount)
        bits("${actual.stage} values", expected.values, actual.values)
        bits("${actual.stage} positions", expected.positions, actual.positions)
        assertArrayEquals("${actual.stage} edges", expected.edges, actual.edges)
        assertArrayEquals("${actual.stage} cluster counts", expected.clusterCounts, actual.clusterCounts)
    }

    private fun gpuAccounting(result: DagrEventResult, batch: Boolean, empty: Boolean = false) {
        if (empty) {
            assertTrue("Empty windows run no GPU stages", result.timings.isEmpty())
            assertEquals(0L, result.gpuNs)
            return
        }
        for (k in 1..2) {
            val aggregate = result.timings.filter { it.stage == "head${k}_batch" }
            assertEquals("One aggregate only in batched mode", if (batch) 1 else 0, aggregate.size)
            if (batch) assertTrue("Head $k must publish its measured GPU duration", aggregate.single().gpuNs > 0)
            for (name in stageNames(k)) {
                val rows = result.timings.filter { it.stage == name }
                assertEquals("Keep stage $name timing row", 1, rows.size)
                if (batch) assertEquals("$name must not count aggregate GPU time again", 0L, rows.single().gpuNs)
            }
        }
    }

    @Test
    fun allStagesAndCallbacksMatchThroughGrowthEmptyWindowsAndRecreation() {
        val input = inputs()
        val sizes = listOf(1000, input.polarity.size, 1000, 0, 1, input.polarity.size)
        val stableHeads = HashMap<Int, DagrEventResult>()
        val rows = JSONArray()
        repeat(2) { cycle ->
            // Cycle 1 executes the growing batch first, before the reference can grow its slots.
            val order = if (cycle == 0) listOf(false, true) else listOf(true, false)
            val pipeline = DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets),
                reuseBuffers = true, residentStages = true, reuseHostScratch = false, batchHeads = cycle == 1)
            pipeline.use {
                native(DagrGraphNative.setPoolInputRegions(false))
                native(DagrGraphNative.setResidentDescriptors(true))
                for (n in sizes) {
                    val pos = input.pos.copyOf(3 * n)
                    val polarity = input.polarity.copyOf(n)
                    val firstStages = ArrayList<DagrEventStageOutput>()
                    val first = pipeline.run(pos, polarity, input.rgb, batchHeadMode = order[0]) { output ->
                        firstStages.add(output.copy(values = output.values.copyOf(), positions = output.positions.copyOf(),
                            edges = output.edges?.copyOf(), clusterCounts = output.clusterCounts?.copyOf()))
                    }
                    var index = 0
                    val secondNames = ArrayList<String>()
                    val second = pipeline.run(pos, polarity, input.rgb, batchHeadMode = order[1]) { output ->
                        assertTrue("Unexpected extra callback ${output.stage}", index < firstStages.size)
                        stage(firstStages[index++], output)
                        secondNames.add(output.stage)
                    }
                    val expectedOrder = if (n == 0) emptyList() else observerOrder
                    assertEquals("First mode callback order", expectedOrder, firstStages.map { it.stage })
                    assertEquals("Second mode callback order", expectedOrder, secondNames)
                    assertEquals(firstStages.size, index)
                    heads(first, second)
                    gpuAccounting(first, order[0], n == 0)
                    gpuAccounting(second, order[1], n == 0)
                    val reference = if (order[0]) second else first
                    stableHeads[n]?.let { heads(it, reference) } ?: run { stableHeads[n] = headSnapshot(reference) }
                    if (n == 0) second.heads.forEach { head ->
                        bits("Empty cls", FloatArray(head.cls.size), head.cls)
                        bits("Empty reg", FloatArray(head.reg.size), head.reg)
                        bits("Empty obj", FloatArray(head.obj.size), head.obj)
                    }
                    rows.put(JSONObject().put("cycle", cycle).put("nodes", n).put("firstBatch", order[0])
                        .put("callbacks", JSONArray(secondNames)).put("rawStageBitsIdentical", true)
                        .put("headBitsIdentical", true).put("gpuCountedOnce", true))
                }
                // In batched mode the callback follows the completed head fence. An observer
                // exception must leave no queued work or running flag that poisons the next run.
                val observerFailure = IllegalStateException("head batch observer test")
                val thrown = runCatching {
                    pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = true) { output ->
                        if (output.stage == "stem1") throw observerFailure
                    }
                }.exceptionOrNull()
                assertSame("Observer exception must propagate", observerFailure, thrown)
                val restored = pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = true)
                heads(stableHeads.getValue(input.polarity.size), restored)
                gpuAccounting(restored, true)
            }
            pipeline.close()
            assertTrue(runCatching {
                pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = true)
            }.exceptionOrNull() is IllegalStateException)
        }
        val report = JSONObject().put("rows", rows).put("pipelineRecreations", 2).put("observerRecovery", true)
            .put("scope", "same graph and all stage raw bits; callback values and order preserved, no promise of old callback latency")
        File(context.filesDir, "dagr-head-batch-bits.json").writeText(report.toString(2))
        println("DAGR_HEAD_BATCH_BITS_JSON $report")
    }

    @Test
    fun oneWarmPipelineReportsHeadBatchAbbaWithDescriptorsFixedOn() {
        val input = inputs()
        val rows = JSONArray()
        DagrEventPipeline(context.assets, DagrCheckpointSource(context.assets), reuseBuffers = true,
            residentStages = true, reuseHostScratch = false, batchHeads = false).use { pipeline ->
            native(DagrGraphNative.setPoolInputRegions(false))
            native(DagrGraphNative.setResidentDescriptors(true))
            val reference = pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = false)
            for ((leg, batch) in listOf(false, true, true, false).withIndex()) {
                val checked = pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = batch)
                heads(reference, checked)
                gpuAccounting(checked, batch)
                repeat(2) { pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = batch) }
                val thermalBefore = thermal()
                assertTrue("Cool phone before head batch ABBA", thermalBefore < PowerManager.THERMAL_STATUS_SEVERE)
                val gcBefore = Debug.getRuntimeStats()
                val samples = ArrayList<DagrEventResult>(5)
                val callWall = LongArray(5)
                val processBefore = Process.getElapsedCpuTime()
                val threadBefore = Debug.threadCpuTimeNanos()
                repeat(5) { sample ->
                    val start = System.nanoTime()
                    samples.add(pipeline.run(input.pos, input.polarity, input.rgb, batchHeadMode = batch))
                    callWall[sample] = System.nanoTime() - start
                }
                val threadAfter = Debug.threadCpuTimeNanos()
                val processAfter = Process.getElapsedCpuTime()
                val gcAfter = Debug.getRuntimeStats()
                val thermalAfter = thermal()
                for (sample in samples) gpuAccounting(sample, batch)
                val gcDelta = JSONObject()
                for (name in listOf("art.gc.gc-count", "art.gc.gc-time", "art.gc.blocking-gc-count",
                    "art.gc.blocking-gc-time", "art.gc.bytes-allocated", "art.gc.bytes-freed")) {
                    val before = gcBefore[name]?.toLongOrNull()
                    val after = gcAfter[name]?.toLongOrNull()
                    gcDelta.put(name, if (before != null && after != null && after >= before) after - before else JSONObject.NULL)
                }
                val row = JSONObject().put("leg", leg).put("batchHeads", batch).put("residentDescriptors", true)
                    .put("reuseHostScratch", false).put("poolInputRegions", false).put("thermalBefore", thermalBefore)
                    .put("thermalAfter", thermalAfter).put("perfThermalStable", thermalBefore == thermalAfter)
                    .put("processCpuMs", processAfter - processBefore)
                    .put("threadCpuNs", if (threadBefore >= 0 && threadAfter >= threadBefore) threadAfter - threadBefore else JSONObject.NULL)
                    .put("artDelta", gcDelta).put("samples", JSONArray(samples.mapIndexed { i, result ->
                        val headRows = result.timings.filter { timing ->
                            timing.stage in stageNames(1) || timing.stage in stageNames(2) ||
                                timing.stage == "head1_batch" || timing.stage == "head2_batch"
                        }
                        JSONObject().put("wallNs", result.wallNs).put("callWallNs", callWall[i])
                            .put("gpuNs", result.gpuNs).put("headGpuNs", headRows.sumOf { it.gpuNs })
                            .put("observerNs", result.observerNs).put("stages", JSONArray(result.timings.map { timing ->
                                JSONObject().put("stage", timing.stage).put("wallNs", timing.wallNs)
                                    .put("engineWallNs", timing.engineWallNs).put("prepareNs", timing.prepareNs)
                                    .put("dispatchWallNs", timing.dispatchWallNs).put("gpuNs", timing.gpuNs)
                                    .put("readbackNs", timing.readbackNs)
                            }))
                    }))
                rows.put(row)
                println("DAGR_HEAD_BATCH_ROW_JSON $row")
                assertTrue("Head batch ABBA reached severe thermal", thermalAfter < PowerManager.THERMAL_STATUS_SEVERE)
            }
        }
        val report = JSONObject().put("legs", rows).put("nodes", input.polarity.size)
            .put("scope", "same warm pipeline/input; descriptors on, scratch/regions off; only head submission mode changes; 2 warmups and 5 samples per leg")
            .put("cpuScope", "five synchronous runs and timing storage; JSON, correctness and runtime stats are outside CPU interval")
            .put("timingScope", "head batch aggregate GPU counted once; six stage GPU entries are zero in batch mode; callback work excluded from measured samples")
        val output = File(context.filesDir, "dagr-head-batch-abba.json")
        output.writeText(report.toString(2))
        println("DAGR_HEAD_BATCH_ABBA_FILE $output")
    }
}
