package com.example.handyevent

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class DagrPoolArithmeticVectorDeviceTest {
    private fun native(ok:Boolean) = assertTrue(DagrGraphNative.lastError(),ok)
    private fun bits(a:FloatArray,b:FloatArray) {
        assertEquals(a.size,b.size)
        for(i in a.indices) assertEquals("head value $i",a[i].toRawBits(),b[i].toRawBits())
    }
    @Test fun actualResidentGuardPreservesHeadsFallbackGrowthAndLegacyCounters() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val root=File(context.filesDir,"dagr-rgb")
        val golden=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val positions=golden.floats("event_pos");val polarity=golden.floats("event_polarity")
        DagrQnnEnvironment.prepare(context)
        val rgb=DagrRgbRunner(File(root,"dagr_rgb.onnx"),1,DagrRgbBackend.QNN,
            qnn=DagrQnnOptions(strict=true,contextCache=File(root,"dagr_rgb_qnn_ctx_test.onnx")))
            .use { it.run(golden.floats("image")) }
        val fallback=rgb.copy(features=rgb.features.mapIndexed { i,f ->
            if(i==1) f.copy(values=f.values.copyOf().also { it[0]=Float.MIN_VALUE }) else f })
        val rows=JSONArray()
        DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
            residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true,
            nativeBlockInput=true,nativeBlockBridge=true).use { pipeline ->
            for((n,tiny) in listOf(1000 to false,0 to false,1 to false,65 to false,
                20000 to false,polarity.size to false,1000 to true,1000 to false)) {
                val pos=positions.copyOf(n*3);val pol=polarity.copyOf(n)
                val image=if(tiny) fallback else rgb
                val a=pipeline.run(pos,pol,image,block1StaticChannelsMode=true,deepPackedEpilogueMode=128)
                for(enabled in listOf(true,false,true)) {
                    val before=LongArray(11);native(DagrGraphNative.readFollowThroughUsage(before))
                    val b=pipeline.run(pos,pol,image,block1StaticChannelsMode=true,deepPackedEpilogueMode=128,
                        poolArithmeticVectorizedMode=enabled)
                    val after=LongArray(11);native(DagrGraphNative.readFollowThroughUsage(after))
                    assertArrayEquals(LongArray(11) { if(it==10 && enabled && n>0) 1 else 0 },
                        LongArray(11) { after[it]-before[it] })
                    for(length in 6..10) {
                        val legacy=LongArray(length);native(DagrGraphNative.readFollowThroughUsage(legacy))
                        assertArrayEquals(after.copyOf(length),legacy)
                    }
                    assertEquals(a.heads.size,b.heads.size)
                    a.heads.zip(b.heads).forEach { (x,y) -> bits(x.cls,y.cls);bits(x.reg,y.reg);bits(x.obj,y.obj) }
                    assertEquals(a.poolNodeCounts,b.poolNodeCounts);assertEquals(a.poolEdgeCounts,b.poolEdgeCounts)
                    if(n>0) {
                        assertEquals(a.poolImageStats!!.fallbackReasonMask,b.poolImageStats!!.fallbackReasonMask)
                        assertEquals(a.poolImageStats!!.gpuUsed,b.poolImageStats!!.gpuUsed)
                        if(tiny) {
                            assertFalse(b.poolImageStats!!.gpuUsed)
                            assertEquals(2L,b.poolImageStats!!.fallbackReasonMask and 2L)
                        }
                    }
                    rows.put(JSONObject().put("nodes",n).put("tinyFeatures",tiny).put("enabled",enabled)
                        .put("exactHeads",true).put("actualUsageBefore",JSONArray(before))
                        .put("actualUsageAfter",JSONArray(after)).put("fallbackMask",b.poolImageStats?.fallbackReasonMask))
                }
            }
        }
        assertFalse(DagrGraphNative.setVectorizedPoolArithmetic(true))
        File(context.filesDir,"dagr-pool-arithmetic-vector-correctness.json").writeText(
            JSONObject().put("completed",true).put("rows",rows)
                .put("scope","Untimed real DSEC conformance, original CPU fallback and actual resident activation; no performance acceptance").toString(2))
    }
}
