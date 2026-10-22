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

@RunWith(AndroidJUnit4::class)
class DagrImageGridCacheDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private fun bits(a: FloatArray, b: FloatArray) {
        assertEquals(a.size,b.size)
        a.indices.forEach { i -> if(a[i].toRawBits()!=b[i].toRawBits()) fail("Bits differ at $i: ${a[i]} vs ${b[i]}") }
    }
    @Test fun cachePreservesBordersSubpixelsTailsAndNewFeatureMaps() {
        val n = 20000
        val feature = FloatArray(16*108*160) { ((it % 193)-96)/31f }
        val pos = FloatArray(n*3) { i -> when(i%3) {
            0 -> (i/3%37)/320f
            1 -> (i/3%21)/215f
            else -> (i/3%50000)/1e6f
        } }
        // Mixed exact pixels, subpixels, borders, signed zero and finite out-of-range.
        val probes = floatArrayOf(-0f, 0f, 1f/320, .1234567f, .999f, 1f, -1f, Float.MAX_VALUE)
        for(i in probes.indices) { pos[3*i]=probes[i]; pos[3*i+1]=probes[probes.lastIndex-i] }
        repeat(2) { pass ->
            if(pass==1) feature.indices.forEach { feature[it] *= -2f }
            val a=FloatArray(n*19+29){Float.fromBits(0x7fc12345)}; val b=a.copyOf()
            DagrImageNative.sampleAlignedIntoScratch(feature,16,108,160,pos,215,320,null,0,a,19,1)
            DagrImageNative.sampleAlignedIntoGridCached(feature,16,108,160,pos,215,320,b,19,1)
            bits(a,b)
        }
    }

    @Test fun everyStageMatchesAndReportsFixedInputAbba() {
        val root=File(context.filesDir,"dagr-rgb")
        val g=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val pos=g.floats("event_pos"); val pol=g.floats("event_polarity")
        DagrQnnEnvironment.prepare(context)
        val rgb=DagrRgbRunner(File(root,"dagr_rgb.onnx"),1,DagrRgbBackend.QNN,
            qnn=DagrQnnOptions(strict=true,contextCache=File(root,"dagr_rgb_qnn_ctx_test.onnx"))).use { it.run(g.floats("image")) }
        val power=context.getSystemService(PowerManager::class.java)
        val reference=linkedMapOf<String,DagrEventStageOutput>()
        val rows=JSONArray()
        DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
            residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true).use { pipeline ->
            pipeline.run(pos,pol,rgb) { reference[it.stage]=it.copy(values=it.values.copyOf(),positions=it.positions.copyOf(),edges=it.edges?.copyOf(),clusterCounts=it.clusterCounts?.copyOf()) }
            pipeline.run(pos,pol,rgb,imageGridCacheMode=true) { stage ->
                val ref=reference.getValue(stage.stage)
                bits(ref.values,stage.values); bits(ref.positions,stage.positions)
                assertArrayEquals(ref.edges,stage.edges); assertArrayEquals(ref.clusterCounts,stage.clusterCounts)
            }
            for((leg,cache) in listOf(false,true,true,false).withIndex()) {
                repeat(2) { pipeline.run(pos,pol,rgb,imageGridCacheMode=cache) }
                val before=power.currentThermalStatus
                assertTrue("Need phone below severe",before<3)
                val cpu=Process.getElapsedCpuTime(); val samples=JSONArray()
                repeat(15) {
                    val r=pipeline.run(pos,pol,rgb,imageGridCacheMode=cache)
                    samples.put(JSONObject().put("wallNs",r.wallNs).put("gpuNs",r.gpuNs)
                        .put("sample0Ns",r.timings.first { t->t.stage=="image_sample0" }.wallNs))
                }
                rows.put(JSONObject().put("leg",leg).put("cache",cache).put("samples",samples)
                    .put("cpuMs",Process.getElapsedCpuTime()-cpu).put("thermalBefore",before).put("thermalAfter",power.currentThermalStatus))
                File(context.filesDir,"dagr-grid-cache-abba.json").writeText(JSONObject().put("nodes",pol.size)
                    .put("allStageRawBitsMatch",true).put("legs",rows).toString(2))
            }
        }
    }
}
