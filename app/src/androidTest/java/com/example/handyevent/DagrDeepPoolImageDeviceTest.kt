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
class DagrDeepPoolImageDeviceTest {
    private fun native(ok:Boolean)=assertTrue(DagrGraphNative.lastError(),ok)
    private fun bits(label:String,a:FloatArray,b:FloatArray) {
        assertEquals(label,a.size,b.size)
        for(i in a.indices) assertEquals("$label $i",a[i].toRawBits(),b[i].toRawBits())
    }
    @Test fun deepSamplingPreservesStagesHeadsFallbackAndModeSwitches() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val root=File(context.filesDir,"dagr-rgb")
        val golden=DagrGolden("golden_event_dsec0",File(root,"golden_event_dsec0"))
        val positions=golden.floats("event_pos");val polarity=golden.floats("event_polarity")
        DagrQnnEnvironment.prepare(context)
        val rgb=DagrRgbRunner(File(root,"dagr_rgb.onnx"),1,DagrRgbBackend.QNN,
            qnn=DagrQnnOptions(strict=true,contextCache=File(root,"dagr_rgb_qnn_ctx_test.onnx")))
            .use { it.run(golden.floats("image")) }
        val rows=JSONArray()
        val cases=listOf(1000 to -1,0 to -1,1 to -1,65 to -1,20000 to -1,polarity.size to -1,
            1000 to 2,1000 to 3,1000 to 4,1000 to -1)
        DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
            residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true,
            nativeBlockInput=true,nativeBlockBridge=true).use { pipeline ->
            for((n,tinyLayer) in cases) {
                val pos=positions.copyOf(n*3);val pol=polarity.copyOf(n)
                val image=rgb.copy(features=rgb.features.mapIndexed { i,f ->
                    if(i==tinyLayer) f.copy(values=f.values.copyOf().also { it[0]=Float.MIN_VALUE }) else f })
                val reference=linkedMapOf<String,DagrEventStageOutput>()
                val a=pipeline.run(pos,pol,image,block1StaticChannelsMode=true,deepPackedEpilogueMode=128) { stage ->
                    reference[stage.stage]=stage.copy(values=stage.values.copyOf(),positions=stage.positions.copyOf(),
                        edges=stage.edges?.copyOf(),clusterCounts=stage.clusterCounts?.copyOf())
                }
                for(enabled in listOf(true,false,true)) {
                    val before=LongArray(13);native(DagrGraphNative.readFollowThroughUsage(before))
                    val seen=mutableSetOf<String>();val routes=JSONArray()
                    val b=pipeline.run(pos,pol,image,block1StaticChannelsMode=true,deepPackedEpilogueMode=128,
                        deepPoolImageMode=enabled) { stage ->
                        assertTrue(seen.add(stage.stage));val r=reference.getValue(stage.stage)
                        bits(stage.stage,r.values,stage.values)
                        assertArrayEquals(r.edges,stage.edges);assertArrayEquals(r.clusterCounts,stage.clusterCounts)
                        assertEquals(r.positions.size,stage.positions.size)
                        for(i in r.positions.indices) {
                            if(i%3!=2) assertEquals(r.positions[i].toRawBits(),stage.positions[i].toRawBits())
                            else assertTrue(kotlin.math.abs(r.positions[i]-stage.positions[i])<=1e-6f)
                        }
                        if(enabled && stage.stage in listOf("pool2","pool3","pool4")) {
                            val k=stage.stage.last().digitToInt();val stats=DagrGraphNative.poolImageStats()
                            assertTrue(stats.size>=5)
                            if(k==tinyLayer) {
                                assertEquals(0L,stats[2]);assertEquals(2L,stats[3] and 2L)
                            } else { assertEquals(1L,stats[2]);assertEquals(0L,stats[3]) }
                            routes.put(JSONObject().put("pool",k).put("gpuUsed",stats[2]==1L).put("fallbackMask",stats[3]))
                        }
                    }
                    assertEquals(reference.keys,seen)
                    val after=LongArray(13);native(DagrGraphNative.readFollowThroughUsage(after))
                    assertArrayEquals(LongArray(13) { if(it==12 && enabled && n>0) 3 else 0 },
                        LongArray(13) { after[it]-before[it] })
                    assertEquals(a.heads.size,b.heads.size)
                    a.heads.zip(b.heads).forEach { (x,y) -> bits("cls",x.cls,y.cls);bits("reg",x.reg,y.reg);bits("obj",x.obj,y.obj) }
                    assertEquals(a.poolNodeCounts,b.poolNodeCounts);assertEquals(a.poolEdgeCounts,b.poolEdgeCounts)
                    rows.put(JSONObject().put("nodes",n).put("tinyLayer",tinyLayer).put("enabled",enabled)
                        .put("exactStagesAndHeads",true).put("routes",routes)
                        .put("actualUsageBefore",JSONArray(before)).put("actualUsageAfter",JSONArray(after)))
                }
            }
        }
        File(context.filesDir,"dagr-deep-pool-image-correctness.json").writeText(JSONObject().put("completed",true)
            .put("scope","Observed real DSEC conformance only; deep layer feature readback retained, original CPU fallback preserved; not performance acceptance")
            .put("rows",rows).toString(2))
    }
}
