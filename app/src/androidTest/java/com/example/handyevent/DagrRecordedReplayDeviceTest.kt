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
 * Serial offline timing is an upper bound on achievable rate, never live/UI acceptance.
 * All overflow, unavailable RGB and heat-suppressed windows remain in the denominator. */
@RunWith(AndroidJUnit4::class)
class DagrRecordedReplayDeviceTest {
    private val context get()=InstrumentationRegistry.getInstrumentation().targetContext
    @Test fun recordedWindowCandidateAbba() {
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
            residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true).use { pipeline ->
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
            for(candidate in listOf("native_block_direct")) {
                fun run(enabled:Boolean,observer:((DagrEventStageOutput)->Unit)?=null)=pipeline.run(w.positions,w.polarity,rgb,
                    imageGridCacheMode=enabled && candidate=="pixel_cache",blockOutputRegionMode=enabled && candidate=="block_output_regions",
                    nativeBlockBridgeMode=enabled && candidate in listOf("native_block_bridge","native_block_direct"),
                    nativeBlockInputMode=enabled && candidate=="native_block_direct",observer=observer)
                run(true) { s -> compare(candidate,s) }
                repeat(30) { run(false) } // Warm allocation and CPU scheduling before both arms.
                for((leg,enabled) in listOf(false,true,true,false).withIndex()) {
                    repeat(3) { run(enabled) }
                    val thermal=power.currentThermalStatus; assertTrue("Need below severe",thermal<3)
                    val cpu=Process.getElapsedCpuTime()
                    val gc=android.os.Debug.getRuntimeStat("art.gc.gc-count")?.toLongOrNull()?:-1
                    val samples=JSONArray()
                    repeat(15) {
                        val r=run(enabled)
                        samples.put(JSONObject().put("wallNs",r.wallNs).put("gpuNs",r.gpuNs)
                            .put("sample0Ns",r.timings.firstOrNull { t->t.stage=="image_sample0" }?.wallNs ?: 0L)
                            .put("directPrepareNs",r.timings.firstOrNull { t->t.stage=="block1_native_prepare" }?.wallNs ?: 0L)
                            .put("block1Ns",r.timings.first { t->t.stage=="block1" }.wallNs))
                    }
                    rows.put(JSONObject().put("candidate",candidate).put("enabled",enabled).put("leg",leg).put("samples",samples)
                        .put("cpuMs",Process.getElapsedCpuTime()-cpu).put("thermalBefore",thermal).put("thermalAfter",power.currentThermalStatus)
                        .put("gcCount",(android.os.Debug.getRuntimeStat("art.gc.gc-count")?.toLongOrNull()?:-1)-gc))
                    File(context.filesDir,"dagr-recorded-candidates.json").writeText(JSONObject().put("session",id).put("windowStartUs",w.startUs)
                        .put("nodes",w.polarity.size).put("block1BitsMatch",true).put("topologyAndCountsMatch",true)
                        .put("downstreamNormalizedErrorBound",1e-4).put("comparisons",comparisons).put("legs",rows).toString(2))
                }
                // Short alternating pairs reduce the drift seen between long ABBA legs.
                // A/A controls quantify ordinary adjacent-window variation on this phone.
                for(control in listOf(false,true)) repeat(if(control) 15 else 40) { pair ->
                    val arms=if(control) listOf(false,false) else if(pair%2==0) listOf(false,true) else listOf(true,false)
                    val samples=JSONArray()
                    for(enabled in arms) {
                        val r=run(enabled)
                        samples.put(JSONObject().put("enabled",enabled).put("wallNs",r.wallNs).put("gpuNs",r.gpuNs)
                            .put("block1Ns",r.timings.first { t->t.stage=="block1" }.wallNs).put("thermal",power.currentThermalStatus))
                    }
                    pairs.put(JSONObject().put("controlAA",control).put("pair",pair).put("samples",samples))
                }
                File(context.filesDir,"dagr-recorded-candidates.json").writeText(JSONObject().put("session",id).put("windowStartUs",w.startUs)
                    .put("nodes",w.polarity.size).put("block1BitsMatch",true).put("topologyAndCountsMatch",true)
                    .put("downstreamNormalizedErrorBound",1e-4).put("comparisons",comparisons).put("legs",rows).put("pairedSamples",pairs).toString(2))
            }
        }
    }
    @Test fun firstUserClip()=runClip("20260907_175621",227651331L,12500000,51439999)
    @Test fun secondUserClip()=runClip("20260907_175739",149527776L,90656000,117294521)
    @Test fun firstUserClipDirect()=runClip("20260907_175621",227651331L,12500000,51439999,true)
    @Test fun secondUserClipDirect()=runClip("20260907_175739",149527776L,90656000,117294521,true)
    @Test fun firstUserClipOptimized()=runClip("20260907_175621",227651331L,12500000,51439999,true,true)
    @Test fun secondUserClipOptimized()=runClip("20260907_175739",149527776L,90656000,117294521,true,true)

    private fun runClip(id:String,expectedEvents:Long,expectedFirst:Int,expectedLast:Int,direct:Boolean=false,optimized:Boolean=false) {
        val folder=File(context.filesDir,"recordings/$id")
        val meta=JSONObject(File(folder,"meta.json").readText())
        val index=JSONObject(File(folder,"rgb-timing-index.json").readText())
        val times=index.getJSONArray("pts_ms").let { a -> DoubleArray(a.length()){a.getDouble(it)} }
        val power=context.getSystemService(PowerManager::class.java)
        val saved=(SavedCommonRoiStore(context).load() as? SavedCommonRoiLoadResult.Loaded)?.profile
            ?: error("Saved event ROI is required; do not substitute a smaller crop")
        val roi=DagrLiveRoi(CommonViewRoi(1,1,saved.geometry.rgb.source,saved.geometry.event,saved.rgb,saved.event),saved.geometry.eventRotation)
        val builder=DagrLiveWindowBuilder(roiLookup=optimized).also { it.reset(1) }
        val rows=JSONArray()
        val anchor=meta.getLong("event_ts_at_start_us")
        val decoder=Evt3Decoder(anchor)
        var total=0L; var first=-1; var last=-1; var regression=0L
        var unpaired=0; var thermalSkipped=0; var thermalStopped=false
        var decodeNs=0L; var postNs=0L
        val begin=System.nanoTime(); val cpu=Process.getElapsedCpuTime()
        val raw=newRaw(folder)
        val rgbFile=RandomAccessFile(File(folder,"rgb-timing-input.u8"),"r")
        assertEquals(times.size.toLong()*320*215*3,rgbFile.length())
        val bytes=ByteArray(320*215*3)
        val chw=FloatArray(bytes.size)
        var frameIndex=-1
        DagrQnnEnvironment.prepare(context)
        val modelRoot=File(context.filesDir,"dagr-rgb")
        fun save(complete:Boolean) {
            val report=JSONObject().put("session",id).put("completeRawAudit",complete).put("decodedEvents",total)
                .put("nativeBlockDirect",direct)
                .put("roiLookup",optimized).put("deepPackedEpilogueLanes",if(optimized) 128 else 0)
                .put("firstEventUs",first).put("lastEventUs",last).put("timestampRegressions",regression)
                .put("windowUs",50000).put("capacity",150000).put("overflowWindows",builder.rejectedWindows)
                .put("emittedWindows",builder.stats().windowsEmitted).put("unpairedWindows",unpaired)
                .put("thermalSkippedWindows",thermalSkipped).put("thermalStopped",thermalStopped)
                .put("rows",rows).put("decodeNs",decodeNs).put("builderNs",builder.stats().offerNs-builder.stats().emitNs)
                .put("postprocessNs",postNs).put("elapsedNs",System.nanoTime()-begin).put("cpuMs",Process.getElapsedCpuTime()-cpu)
                .put("savedRoi",SavedCommonRoiCodec.encode(saved)).put("rgbInput",index)
                .put("timingScope","serial offline RAW decode + production 50ms ROI windows + QNN RGB + Vulkan event + fusion; no live USB, sensor exposure, UI, or concurrent-stage acceptance")
                .put("spatialEvidence","current saved event ROI; RGB inspected screen crop is uncalibrated; no detection accuracy claim")
                .put("continuousRealtimeAccepted",false)
            File(context.filesDir,"dagr-recorded-$id${if(optimized) "-optimized" else if(direct) "-direct" else ""}.json").writeText(report.toString(2))
        }
        try {
            DagrRgbRunner(File(modelRoot,"dagr_rgb.onnx"),1,DagrRgbBackend.QNN,
                qnn=DagrQnnOptions(strict=true,contextCache=File(modelRoot,"dagr_rgb_qnn_ctx_test.onnx"))).use { rgb ->
                DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),reuseBuffers=true,
                    residentStages=true,residentDescriptors=true,batchHeads=true,poolImageSampling=true).use { pipeline ->
                    val buf=ByteArray(16384); val xy=IntArray(150000); val ts=IntArray(150000)
                    while(true) {
                        val n=raw.read(buf); if(n<0) break
                        val ds=System.nanoTime(); val count=decoder.decode(buf,n,xy,ts); decodeNs+=System.nanoTime()-ds
                        if(count==0) continue
                        if(first<0) first=ts[0]
                        if(last>=0 && ts[0]<last) regression++
                        for(i in 1 until count) if(ts[i]<ts[i-1]) regression++
                        last=ts[count-1]; total+=count
                        builder.offer(xy,ts,count,roi,System.nanoTime()) { w ->
                            val thermal=power.currentThermalStatus
                            if(thermal>=3) thermalStopped=true
                            if(thermalStopped) { thermalSkipped++; return@offer }
                            val targetMs=(w.startUs+25000-anchor)/1000.0-index.getDouble("estimated_event_minus_rgb_ms")
                            var ix=times.binarySearch(targetMs)
                            if(ix<0) ix=-ix-2
                            if(ix<0 || targetMs>times.last()+100) { unpaired++; return@offer }
                            val prep=System.nanoTime()
                            if(ix!=frameIndex) {
                                rgbFile.seek(ix.toLong()*bytes.size); rgbFile.readFully(bytes)
                                for(p in 0 until 320*215) for(c in 0..2) chw[c*320*215+p]=(bytes[3*p+c].toInt() and 255)/255f
                                frameIndex=ix
                            }
                            val prepared=System.nanoTime()
                            val r=rgb.run(chw)
                            val e=pipeline.run(w.positions,w.polarity,r,nativeBlockInputMode=direct,nativeBlockBridgeMode=direct,
                                deepPackedEpilogueMode=if(optimized) 128 else 0)
                            val ps=System.nanoTime()
                            val heads=e.heads.zip(r.heads).map { (a,b)->DagrHeadPostprocessor.fuseAligned(a,b) }
                            val detections=DagrHeadPostprocessor.decode(heads,320,215,confidenceThreshold=.3f)
                            val pe=System.nanoTime(); postNs+=pe-ps
                            rows.put(JSONObject().put("windowStartUs",w.startUs).put("nodes",w.polarity.size)
                                .put("rgbIndex",ix).put("rgbPtsMs",times[ix]).put("thermal",thermal)
                                .put("inputPrepareNs",prepared-prep).put("rgbNs",r.totalNs).put("eventWallNs",e.wallNs)
                                .put("gpuNs",e.gpuNs).put("serialComputeNs",pe-prepared).put("detections",detections.size)
                                .put("stages",JSONArray(e.timings.map { t->JSONObject().put("stage",t.stage).put("wallNs",t.wallNs).put("gpuNs",t.gpuNs) })))
                            if(rows.length()%100==0) { save(false); println("RECORDED_PROGRESS $id inferred=${rows.length()} overflow=${builder.rejectedWindows} thermal=$thermal") }
                        }
                    }
                }
            }
            save(true)
            assertEquals("Decode every original event",expectedEvents,total)
            assertEquals("RAW first epoch",expectedFirst,first); assertEquals("RAW final epoch",expectedLast,last)
            assertEquals(0L,regression)
            assertEquals(builder.stats().windowsEmitted,rows.length().toLong()+unpaired+thermalSkipped)
            println("RECORDED_RESULT $id events=$total inferred=${rows.length()} overflow=${builder.rejectedWindows} thermalSkipped=$thermalSkipped")
        } finally { raw.close(); rgbFile.close() }
    }

    private fun newRaw(folder:File):RandomAccessFile = RandomAccessFile(File(folder,"events.raw"),"r").also { f ->
        while(f.readLine()!="% end") check(f.filePointer<4096) { "Invalid RAW header" }
    }
}
