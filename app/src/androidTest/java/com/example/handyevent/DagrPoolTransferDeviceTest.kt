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
import java.io.RandomAccessFile

/** Original phone RAW -> production decoder/window builder -> real QNN+Vulkan DAGr.
 * Fixed-window measurements separate native transfers and GPU lane mapping; never live/UI acceptance.
 * All overflow, unavailable RGB and heat-suppressed windows remain in the denominator. */
@RunWith(AndroidJUnit4::class)
class DagrPoolTransferDeviceTest {
    private val context get()=InstrumentationRegistry.getInstrumentation().targetContext
    @Test fun recordedWindowCandidates() {
        val id="20260907_175739"
        val folder=File(context.filesDir,"recordings/$id")
        val meta=JSONObject(File(folder,"meta.json").readText()); val anchor=meta.getLong("event_ts_at_start_us")
        val saved=(SavedCommonRoiStore(context).load() as SavedCommonRoiLoadResult.Loaded).profile
        val roi=DagrLiveRoi(CommonViewRoi(1,1,saved.geometry.rgb.source,saved.geometry.event,saved.rgb,saved.event),saved.geometry.eventRotation)
        val builder=DagrLiveWindowBuilder().also { it.reset(1) }; val decoder=Evt3Decoder(anchor)
        var chosen:DagrLiveWindow?=null
        newRaw(folder).use { raw ->
            val bytes=ByteArray(16384); val xy=IntArray(150000); val ts=IntArray(150000)
            while(chosen==null) {
                val n=raw.read(bytes); check(n>0)
                val count=decoder.decode(bytes,n,xy,ts)
                builder.offer(xy,ts,count,roi,System.nanoTime()) { w -> if(chosen==null && w.startUs>=anchor+1_000_000) chosen=w }
            }
        }
        val w=requireNotNull(chosen)
        val index=JSONObject(File(folder,"rgb-timing-index.json").readText()); val times=index.getJSONArray("pts_ms")
        val target=(w.startUs+25000-anchor)/1000.0-200
        val ix=(0 until times.length()).last { times.getDouble(it)<=target }
        val bytes=ByteArray(320*215*3); val chw=FloatArray(bytes.size)
        RandomAccessFile(File(folder,"rgb-timing-input.u8"),"r").use { it.seek(ix.toLong()*bytes.size); it.readFully(bytes) }
        for(p in 0 until 320*215) for(c in 0..2) chw[c*320*215+p]=(bytes[3*p+c].toInt() and 255)/255f
        DagrQnnEnvironment.prepare(context); val root=File(context.filesDir,"dagr-rgb")
        val rgb=DagrRgbRunner(File(root,"dagr_rgb.onnx"),1,DagrRgbBackend.QNN,
            qnn=DagrQnnOptions(strict=true,contextCache=File(root,"dagr_rgb_qnn_ctx_test.onnx"))).use { it.run(chw) }
        val power=context.getSystemService(PowerManager::class.java); val rows=JSONArray(); val comparisons=JSONArray(); val pairs=JSONArray()
        fun bits(a:FloatArray,b:FloatArray) { assertEquals(a.size,b.size); a.indices.forEach { i->if(a[i].toRawBits()!=b[i].toRawBits()) fail("Stage bits differ at $i") } }
        DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
            residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true,
            nativeBlockInput=true,nativeBlockBridge=true).use { pipeline ->
            val reference=linkedMapOf<String,DagrEventStageOutput>()
            pipeline.run(w.positions,w.polarity,rgb) { reference[it.stage]=it.copy(values=it.values.copyOf(),positions=it.positions.copyOf(),edges=it.edges?.copyOf(),clusterCounts=it.clusterCounts?.copyOf()) }
            fun compare(label:String,s:DagrEventStageOutput) {
                val r=reference.getValue(s.stage)
                assertArrayEquals(r.edges,s.edges); assertArrayEquals(r.clusterCounts,s.clusterCounts)
                fun difference(a:FloatArray,b:FloatArray):JSONObject {
                    assertEquals(a.size,b.size)
                    var changed=0; var maxAbs=0f; var scale=1f
                    for(i in a.indices) { if(a[i].toRawBits()!=b[i].toRawBits()) changed++; maxAbs=maxOf(maxAbs,kotlin.math.abs(a[i]-b[i])); scale=maxOf(scale,kotlin.math.abs(a[i])) }
                    assertTrue("$label ${s.stage} finite",DagrImageNative.allFinite(b))
                    assertTrue("$label ${s.stage} exceeds frozen 1e-4 tensor contract",maxAbs/scale<1e-4f)
                    return JSONObject().put("changedBits",changed).put("maxAbs",maxAbs.toDouble()).put("normalizedMax",(maxAbs/scale).toDouble())
                }
                if(s.stage=="block1") { bits(r.values,s.values); bits(r.positions,s.positions) }
                comparisons.put(JSONObject().put("arm",label).put("stage",s.stage).put("values",difference(r.values,s.values)).put("positions",difference(r.positions,s.positions)))
            }
            // Pool Kahan sums use atomic-scatter member order. Real screen events expose
            // small baseline/baseline differences in t; measure them instead of claiming
            // every downstream float is deterministic. Changed block1 remains bit-exact.
            repeat(3) { n -> pipeline.run(w.positions,w.polarity,rgb) { compare("baseline_repeat_$n",it) } }
            val requested=InstrumentationRegistry.getArguments().getString("dagrFollowupCandidates")
            val candidates=if(requested.isNullOrBlank()) listOf("resident_pool1_regions","all_pool_regions","deep_epilogue64","deep_epilogue128") else requested.split(',')
            require(candidates.all { it in listOf("resident_pool1_regions","all_pool_regions","deep_epilogue64","deep_epilogue128","combined") })
            for(candidate in candidates) {
                fun run(enabled:Boolean,observer:((DagrEventStageOutput)->Unit)?=null)=pipeline.run(w.positions,w.polarity,rgb,
                    poolOutputRegionMode=enabled && candidate=="all_pool_regions",
                    residentPoolOutputRegionMode=enabled && candidate in listOf("resident_pool1_regions","all_pool_regions","combined"),
                    deepPackedEpilogueMode=if(!enabled) 0 else when(candidate) { "deep_epilogue64","combined"->64; "deep_epilogue128"->128; else->0 },
                    observer=observer)
                fun stageRows(r:DagrEventResult)=JSONArray(r.timings.map { t-> JSONObject().put("stage",t.stage)
                    .put("wallNs",t.wallNs).put("gpuNs",t.gpuNs).put("engineWallNs",t.engineWallNs)
                    .put("prepareNs",t.prepareNs).put("dispatchWallNs",t.dispatchWallNs).put("readbackNs",t.readbackNs) })
                run(true) { s -> compare(candidate,s) }
                repeat(10) { run(false) } // Warm allocation and CPU scheduling before both arms.
                for((leg,enabled) in listOf(false,true,true,false).withIndex()) {
                    repeat(3) { run(enabled) }
                    val thermal=power.currentThermalStatus; assertTrue("Need below severe",thermal<3)
                    val cpu=Process.getElapsedCpuTime()
                    val gc=android.os.Debug.getRuntimeStat("art.gc.gc-count")?.toLongOrNull()?:-1
                    val samples=JSONArray()
                    repeat(15) {
                        assertTrue("Need below severe throughout paired test",power.currentThermalStatus<3)
                        val r=run(enabled)
                        samples.put(JSONObject().put("wallNs",r.wallNs).put("gpuNs",r.gpuNs)
                            .put("sample0Ns",r.timings.firstOrNull { t->t.stage=="image_sample0" }?.wallNs ?: 0L)
                            .put("directPrepareNs",r.timings.firstOrNull { t->t.stage=="block1_native_prepare" }?.wallNs ?: 0L)
                            .put("block1Ns",r.timings.first { t->t.stage=="block1" }.wallNs).put("stages",stageRows(r)))
                    }
                    rows.put(JSONObject().put("candidate",candidate).put("enabled",enabled).put("leg",leg).put("samples",samples)
                        .put("cpuMs",Process.getElapsedCpuTime()-cpu).put("thermalBefore",thermal).put("thermalAfter",power.currentThermalStatus)
                        .put("gcCount",(android.os.Debug.getRuntimeStat("art.gc.gc-count")?.toLongOrNull()?:-1)-gc))
                    File(context.filesDir,"dagr-followup-pool-candidates.json").writeText(JSONObject().put("session",id).put("windowStartUs",w.startUs)
                        .put("nodes",w.polarity.size).put("block1BitsMatch",true).put("topologyAndCountsMatch",true)
                        .put("downstreamNormalizedErrorBound",1e-4).put("comparisons",comparisons).put("legs",rows).toString(2))
                }
                // Short alternating pairs reduce the drift seen between long ABBA legs.
                // A/A controls quantify ordinary adjacent-window variation on this phone.
                for(control in listOf(false,true)) repeat(if(control) 15 else 40) { pair ->
                    val arms=if(control) listOf(false,false) else if(pair%2==0) listOf(false,true) else listOf(true,false)
                    val samples=JSONArray()
                    for(enabled in arms) {
                        assertTrue("Need below severe throughout paired test",power.currentThermalStatus<3)
                        val r=run(enabled)
                        samples.put(JSONObject().put("enabled",enabled).put("wallNs",r.wallNs).put("gpuNs",r.gpuNs)
                            .put("block1Ns",r.timings.first { t->t.stage=="block1" }.wallNs).put("stages",stageRows(r)).put("thermal",power.currentThermalStatus))
                    }
                    pairs.put(JSONObject().put("candidate",candidate).put("controlAA",control).put("pair",pair).put("samples",samples))
                }
                File(context.filesDir,"dagr-followup-pool-candidates.json").writeText(JSONObject().put("session",id).put("windowStartUs",w.startUs)
                    .put("nodes",w.polarity.size).put("block1BitsMatch",true).put("topologyAndCountsMatch",true)
                    .put("downstreamNormalizedErrorBound",1e-4).put("comparisons",comparisons).put("legs",rows).put("pairedSamples",pairs).toString(2))
            }
        }
    }
    private fun newRaw(folder:File):RandomAccessFile = RandomAccessFile(File(folder,"events.raw"),"r").also { f ->
        while(f.readLine()!="% end") check(f.filePointer<4096) { "Invalid RAW header" }
    }
}
