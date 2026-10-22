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

/** Same frozen inputs, correctness before timing. No camera, no accuracy claim. */
@RunWith(AndroidJUnit4::class)
class DagrLiveOptimizationDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val root get() = File(context.filesDir, "dagr-rgb")
    private fun tensor(label: String, got: FloatArray, ref: FloatArray) {
        assertEquals(label, ref.size, got.size)
        val error = DagrGolden.maxAbsDiff(got, ref).first / maxOf(1f, DagrGolden.maxAbs(ref))
        assertTrue("$label normalized error $error", error.isFinite() && error < 1e-4f)
    }
    private fun checkRgb(r: DagrRgbResult, g: DagrGolden) {
        r.features.forEachIndexed { i,f -> tensor("feature_$i",f.values,g.floats("feature_$i")) }
        r.heads.forEachIndexed { i,h ->
            tensor("cls_$i",h.cls,g.floats("cls_$i")); tensor("reg_$i",h.reg,g.floats("reg_$i"))
            tensor("obj_$i",h.obj,g.floats("obj_$i"))
        }
    }
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus

    @Test fun rgbWorkersMatchGoldenAndReportPairedTimings() {
        val golden = DagrGolden("golden_rgb_dsec0",File(root,"golden_rgb_dsec0"))
        val input = golden.floats("image")
        data class Option(val backend: DagrRgbBackend, val threads: Int, val spin: Boolean = false)
        // XNNPACK exists only in the non-QNN ONNX Runtime package; QNN only in the QNN one.
        val providers = OrtProviders.available()
        val options = listOf(Option(DagrRgbBackend.CPU,2,true),Option(DagrRgbBackend.CPU,2),
            Option(DagrRgbBackend.CPU,1),Option(DagrRgbBackend.CPU,4)) +
            (if ("XNNPACK" in providers) listOf(Option(DagrRgbBackend.XNNPACK,2),Option(DagrRgbBackend.XNNPACK,4)) else emptyList())
        val rows = JSONArray()
        repeat(2) { round ->
            for (opt in if(round==0)options else options.reversed()) {
                assertTrue("Cool phone before benchmark",thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                DagrRgbRunner(File(root,"dagr_rgb.onnx"),opt.threads,opt.backend,allowSpinning=opt.spin).use { runner ->
                    checkRgb(runner.run(input),golden)
                    repeat(2) { runner.run(input) }
                    val cpuBefore = Process.getElapsedCpuTime()
                    val samples = JSONArray()
                    repeat(5) {
                        val result = runner.run(input)
                        samples.put(JSONObject().put("inferenceNs",result.inferenceNs)
                            .put("totalNs",result.totalNs).put("copyNs",result.outputCopyNs)
                            .put("prepareNs",result.prepareNs))
                    }
                    val row = JSONObject().put("round",round).put("backend",opt.backend.name)
                        .put("threads",opt.threads).put("spin",opt.spin).put("samples",samples)
                        .put("processCpuMs",Process.getElapsedCpuTime()-cpuBefore).put("thermal",thermal())
                    rows.put(row)
                    println("DAGR_RGB_WORKER_ROW_JSON $row")
                }
            }
        }
        println("DAGR_RGB_WORKERS_JSON " + JSONObject().put("rounds",rows).put("goldenPassed",true))
        File(context.filesDir,"dagr-rgb-workers.json").writeText(JSONObject().put("rounds",rows).put("goldenPassed",true).toString(2))
    }

    /** Resident engine slots (weights/buffers kept per stage across windows) against the
     * per-stage reconfigure path: every stage's raw bits identical, heads vs golden, and one
     * paired ABBA of the host wall. Window-size transitions inside each leg exercise slot regrowth. */
    @Test fun residentSlotsMatchReconfigurePathBitwiseAndReportAbba() = compareBuffers(false)

    @Test fun hostScratchMatchesFreshInputsBitwiseAndReportsAbba() = compareBuffers(true)

    private fun compareBuffers(hostScratch: Boolean) {
        val g = DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos = g.floats("event_pos"); val polarity = g.floats("event_polarity")
        val rgb = DagrRgbRunner(File(root,"dagr_rgb.onnx")).use { it.run(g.floats("image")) }
        val reference = linkedMapOf<String,Pair<FloatArray,FloatArray>>()
        val referenceEdges = linkedMapOf<String,IntArray?>()
        val rows = JSONArray()
        for ((leg,resident) in listOf(false,true,true,false).withIndex()) {
            if (hostScratch) assertTrue("Cool phone before host scratch ABBA",thermal()<PowerManager.THERMAL_STATUS_SEVERE)
            DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
                residentStages=hostScratch || resident, reuseHostScratch=hostScratch && resident).use { pipeline ->
                fun check(iteration: Int) = pipeline.run(pos,polarity,rgb) { stage ->
                    if (leg==0 && iteration==0) {
                        reference[stage.stage]=stage.values.copyOf() to stage.positions.copyOf()
                        referenceEdges[stage.stage]=stage.edges?.copyOf()
                    } else {
                        val r=reference.getValue(stage.stage)
                        assertArrayEquals("${stage.stage} values raw bits (leg $leg)",r.first.map { it.toRawBits() }.toIntArray(),
                            stage.values.map { it.toRawBits() }.toIntArray())
                        assertArrayEquals("${stage.stage} positions",r.second,stage.positions,0f)
                        assertArrayEquals("${stage.stage} edges",referenceEdges[stage.stage],stage.edges)
                    }
                }.also { result -> result.heads.forEachIndexed { k,h ->
                    tensor("event_cls_$k",h.cls,g.floats("event_cls_$k"))
                    tensor("event_reg_$k",h.reg,g.floats("event_reg_$k"))
                    tensor("event_obj_$k",h.obj,g.floats("event_obj_$k"))
                } }
                // small -> empty -> singleton -> prefix -> full: slots must regrow, never reuse stale state
                pipeline.run(pos.copyOf(3*1000),polarity.copyOf(1000),rgb)
                assertTrue(pipeline.run(FloatArray(0),FloatArray(0),rgb).heads.all { h -> h.obj.all { it==0f } })
                pipeline.run(pos.copyOf(3),polarity.copyOf(1),rgb)
                pipeline.run(pos.copyOf(3*20_000),polarity.copyOf(20_000),rgb)
                check(0) // First full window follows small -> empty -> singleton -> prefix: exercise real growth.
                check(1)
                // Reuse a large allocation for a smaller window, then restore the full window.
                pipeline.run(pos.copyOf(3*1000),polarity.copyOf(1000),rgb)
                check(1)
                val growthBefore = pipeline.hostScratchGrowths
                val thermalBefore = thermal()
                val cpuBefore=Process.getElapsedCpuTime()
                val samples=JSONArray()
                repeat(5) {
                    val r=pipeline.run(pos,polarity,rgb)
                    samples.put(JSONObject().put("wallNs",r.wallNs).put("gpuNs",r.gpuNs)
                        .put("stages",JSONArray(r.timings.map { t -> JSONObject().put("stage",t.stage)
                            .put("wallNs",t.wallNs).put("prepareNs",t.prepareNs).put("gpuNs",t.gpuNs)
                            .put("dispatchWallNs",t.dispatchWallNs).put("readbackNs",t.readbackNs) })))
                }
                val cpuAfter = Process.getElapsedCpuTime()
                val thermalAfter = thermal()
                check(2)
                if (hostScratch) assertTrue("Host scratch ABBA reached severe thermal throttling",thermal()<PowerManager.THERMAL_STATUS_SEVERE)
                if (hostScratch && resident) {
                    assertTrue("Host scratch was allocated", growthBefore > 0)
                    assertEquals("Repeated full windows must not grow scratch",growthBefore,pipeline.hostScratchGrowths)
                    assertTrue("Host scratch remains bounded",pipeline.hostScratchBytes <= 61_200_000L)
                }
                val row=JSONObject().put("leg",leg).put("residentStages",hostScratch || resident)
                    .put("reuseHostScratch",hostScratch && resident).put("samples",samples)
                    .put("varyHostScratch",hostScratch).put("hostScratchBytes",pipeline.hostScratchBytes)
                    .put("hostScratchGrowths",pipeline.hostScratchGrowths)
                    .put("processCpuMs",cpuAfter-cpuBefore).put("thermal",thermal())
                    .put("thermalBefore",thermalBefore).put("thermalAfter",thermalAfter)
                    .put("perfThermalStable",thermalBefore==thermalAfter)
                    .put("allocator",DagrGraphNative.memoryTypeReport())
                rows.put(row); println((if(hostScratch) "DAGR_HOST_SCRATCH_ROW_JSON " else "DAGR_RESIDENT_ROW_JSON ")+row)
                pipeline.close()
                assertEquals("Close releases scratch",0L,pipeline.hostScratchBytes)
            }
        }
        val result=JSONObject().put("legs",rows).put("rawStageBitsPassed",true)
            .put("scope",if(hostScratch) "resident GPU fixed; CPU inputs fresh/reused/reused/fresh"
                else "event branch wall with real RGB features; legs reconfigure/resident/resident/reconfigure")
        println((if(hostScratch) "DAGR_HOST_SCRATCH_ABBA_JSON " else "DAGR_RESIDENT_ABBA_JSON ")+result)
        File(context.filesDir,if(hostScratch) "dagr-host-scratch-abba.json" else "dagr-resident-abba.json").writeText(result.toString(2))
    }

    @Test fun allocationReuseMatchesEveryStageAndReportsHostTimings() {
        val g = DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos = g.floats("event_pos"); val polarity = g.floats("event_polarity")
        val rgb = DagrRgbRunner(File(root,"dagr_rgb.onnx")).use { it.run(g.floats("image")) }
        val reference = linkedMapOf<String,Pair<FloatArray,FloatArray>>()
        val referenceEdges = linkedMapOf<String,IntArray?>()
        val rows = JSONArray()
        for ((leg,reuse) in listOf(false,true,true,false).withIndex()) {
            DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=reuse).use { pipeline ->
                repeat(2) { iteration ->
                    val result = pipeline.run(pos,polarity,rgb) { stage ->
                        if (leg==0 && iteration==0) {
                            reference[stage.stage]=stage.values.copyOf() to stage.positions.copyOf()
                            referenceEdges[stage.stage]=stage.edges?.copyOf()
                        } else {
                            val r=reference.getValue(stage.stage)
                            assertArrayEquals("${stage.stage} values raw bits",r.first.map { it.toRawBits() }.toIntArray(),
                                stage.values.map { it.toRawBits() }.toIntArray())
                            assertArrayEquals("${stage.stage} positions",r.second,stage.positions,0f)
                            assertArrayEquals("${stage.stage} edges",referenceEdges[stage.stage],stage.edges)
                        }
                    }
                    result.heads.forEachIndexed { k,h ->
                        tensor("event_cls_$k",h.cls,g.floats("event_cls_$k"))
                        tensor("event_reg_$k",h.reg,g.floats("event_reg_$k"))
                        tensor("event_obj_$k",h.obj,g.floats("event_obj_$k"))
                    }
                }
                // Reconfiguration after empty and singleton windows must not reuse old outputs.
                assertTrue(pipeline.run(FloatArray(0),FloatArray(0),rgb).heads.all { h -> h.obj.all { it==0f } })
                pipeline.run(pos.copyOf(3),polarity.copyOf(1),rgb)
                pipeline.run(pos,polarity,rgb)
                val cpuBefore=Process.getElapsedCpuTime()
                val samples=JSONArray()
                repeat(5) {
                    val r=pipeline.run(pos,polarity,rgb)
                    samples.put(JSONObject().put("wallNs",r.wallNs).put("gpuNs",r.gpuNs)
                        .put("stages",JSONArray(r.timings.map { t -> JSONObject().put("stage",t.stage)
                            .put("wallNs",t.wallNs).put("prepareNs",t.prepareNs).put("gpuNs",t.gpuNs)
                            .put("dispatchWallNs",t.dispatchWallNs).put("readbackNs",t.readbackNs) })))
                }
                val row=JSONObject().put("leg",leg).put("reuse",reuse).put("samples",samples)
                    .put("processCpuMs",Process.getElapsedCpuTime()-cpuBefore).put("thermal",thermal())
                    .put("allocator",DagrGraphNative.memoryTypeReport())
                rows.put(row); println("DAGR_ALLOCATION_ROW_JSON $row")
            }
        }
        println("DAGR_ALLOCATION_ABBA_JSON "+JSONObject().put("legs",rows).put("rawStageBitsPassed",true))
        File(context.filesDir,"dagr-allocation-abba.json").writeText(JSONObject().put("legs",rows).put("rawStageBitsPassed",true).toString(2))
    }
}
