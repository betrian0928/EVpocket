package com.example.handyevent

import android.os.Debug
import android.os.PowerManager
import android.app.ActivityManager
import android.content.pm.ApplicationInfo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.IdentityHashMap
import kotlin.math.abs

/** Isolated default-off CPU-taps/GPU-sampling experiment. No production mode changes.
 * Timed arms include original validations, configuration, transfers, GPU work, fences,
 * output ownership and checks. Extra audit/JSON/file work runs after the buffered batch. */
@RunWith(AndroidJUnit4::class)
class DagrBlock1GpuPrepareDeviceTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val args get() = InstrumentationRegistry.getArguments()
    private fun direct(bytes: Int) = ByteBuffer.allocateDirect(maxOf(16, bytes)).order(ByteOrder.nativeOrder())
    private fun thermal() = context.getSystemService(PowerManager::class.java).currentThermalStatus
    private data class State(val importance: Int,val resumed: Boolean,val interactive: Boolean,val epoch: Long,val thermal: Int) {
        fun json()=JSONObject().put("processImportance",importance).put("activityResumed",resumed)
            .put("interactive",interactive).put("lifecycleEpoch",epoch).put("thermalStatus",thermal)
    }
    private fun state(): State {
        val process=ActivityManager.RunningAppProcessInfo();ActivityManager.getMyMemoryState(process)
        val power=context.getSystemService(PowerManager::class.java)
        return State(process.importance,DagrBenchmarkActivity.resumed,power.isInteractive,DagrBenchmarkActivity.lifecycleEpoch,power.currentThermalStatus)
    }
    private fun bits(a: FloatArray, b: FloatArray, label: String) {
        require(a.size == b.size) { "$label shape changed" }
        for (i in a.indices) check(a[i].toRawBits() == b[i].toRawBits()) { "$label first differing float word $i: ${a[i]} / ${b[i]}" }
    }
    private fun heads(a: List<DagrHeadScale>, b: List<DagrHeadScale>, label: String) {
        check(a.size == b.size)
        a.zip(b).forEachIndexed { i, (x,y) -> bits(x.cls,y.cls,"$label head$i cls"); bits(x.reg,y.reg,"$label head$i reg"); bits(x.obj,y.obj,"$label head$i obj") }
    }
    private data class Fixtures(val pos: FloatArray, val polarity: FloatArray, val features: List<DagrFeatureMap>) {
        val rgb get() = DagrRgbResult(features, emptyList(), 0L, 0L, 0L, 0L)
    }
    private fun fixtures(): Fixtures {
        val base = File(context.filesDir,"dagr-rgb")
        val event = DagrGolden("golden_event_dsec0",File(base,"golden_event_dsec0"))
        val image = DagrGolden("golden_rgb_dsec0",File(base,"golden_rgb_dsec0"))
        return Fixtures(event.floats("event_pos"),event.floats("event_polarity"),(0..4).map { i ->
            val shape=image.shape("feature_$i"); DagrFeatureMap(shape[1],shape[2],shape[3],image.floats("feature_$i")) })
    }
    private fun pipeline() = DagrEventPipeline(context.assets,DagrCheckpointSource(context.assets),
        reuseBuffers=true,residentStages=true,residentDescriptors=true,batchHeads=true,
        poolImageSampling=true,nativeBlockInput=true,nativeBlockBridge=true,deepPackedEpilogueLanes=128)

    @Test fun tapPreparationRetainsCoordinatesAndRejectsUnsafeArithmetic() {
        val feature=FloatArray(16*108*160) { .25f }
        for(n in listOf(0,1,31,257,8193)) {
            val pos=FloatArray(n*3); val polarity=FloatArray(n) { if(it%2==0) -1f else 1f }
            for(i in 0 until n) { pos[i*3]=(i%319)/320f;pos[i*3+1]=(i%214)/215f;pos[i*3+2]=(i%1000)/1000f }
            if(n>0) pos[0]=-0f
            val packed=direct(n*19*4); val ints=direct(n*3*4); val expectedInts=direct(n*3*4); val taps=direct(n*32)
            DagrImageNative.prepareBlock1Direct(feature,pos,polarity,packed,expectedInts)
            check(DagrImageNative.prepareBlock1GpuTaps(feature,pos,polarity,ints,taps)==0)
            for(i in 0 until n*3) check(ints.getInt(i*4)==expectedInts.getInt(i*4))
            if(n>0) {
                feature[0]=Float.MIN_VALUE
                check(DagrImageNative.prepareBlock1GpuTaps(feature,pos,polarity,ints,taps) and 2 != 0)
                feature[0]=.25f
                feature[1]=Float.MAX_VALUE
                check(DagrImageNative.prepareBlock1GpuTaps(feature,pos,polarity,ints,taps)!=0)
                feature[1]=.25f
            }
        }
        val empty=direct(32)
        try { DagrImageNative.prepareBlock1GpuTaps(feature,FloatArray(0),FloatArray(0),empty,empty); error("Aliased GPU buffers accepted") }
        catch(_: IllegalArgumentException) { }
    }

    @Test fun exactInputsAndPairedTotalWall() = study(false)

    @Test fun foregroundExactInputsAndPairedTotalWall() {
        androidx.test.core.app.ActivityScenario.launch(DagrBenchmarkActivity::class.java).use {
            InstrumentationRegistry.getInstrumentation().waitForIdleSync()
            check(DagrBenchmarkActivity.resumed) { "Benchmark activity is not resumed" }
            study(true)
        }
        check(!DagrBenchmarkActivity.resumed) { "Benchmark activity did not close" }
    }

    private fun study(foreground: Boolean) {
        val resultName=if(foreground) "foreground-result.json" else "result.json"
        val file=File(context.filesDir,"dagr_block1_gpu_prepare/$resultName").apply { parentFile!!.mkdirs() }
        val report=JSONObject().put("schema_version",3).put("status","running")
            .put("foregroundHarness",foreground).put("diagnosticOnly",!foreground)
            .put("debuggableApplication",context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0)
            .put("executionEnvironment","Android instrumentation test; dedicated debug benchmark activity for foreground mode")
            .put("callerCpuScope","CPU execution time of the instrumentation calling thread only; not process or device CPU, and not additive with GPU time")
            .put("thermalStopPolicy","Before and after every audit, warmup and measured arm require status < 3; stop immediately on a violation")
            .put("candidate","CPU original taps/guard + GPU feature0 sample and 19-channel pack in original block1 submit")
            .put("mode","accepted static/mode6; production constructor settings including poolOutputRegions=false, reuseHostScratch=false")
            .put("graphAndWeightsChanged",false).put("cpuFallbackPreserved",true)
            .put("timingScope","Whole pipeline caller wall/CPU. Buffered alternating same-window arms; diagnostics and JSON excluded; no RGB inference or sensor queue work.")
        var failure: Throwable?=null
        try {
            val initial=state();val epoch=initial.epoch
            report.put("foregroundBefore",initial.json())
            fun requireState(current: State,label: String) {
                val valid=current.thermal<3 && (!foreground || (current.importance==100 && current.resumed && current.interactive && current.epoch==epoch))
                if(!valid) {
                    report.put("stoppedAt",label).put("stopState",current.json())
                    error("Benchmark state changed at $label: thermal=${current.thermal}, importance=${current.importance}, resumed=${current.resumed}, interactive=${current.interactive}, epoch=${current.epoch}/$epoch")
                }
            }
            requireState(initial,"initial")
            file.writeText(report.toString(2))
            val fixture=fixtures()
            pipeline().use { pipeline ->
                check(DagrGraphNative.block1ImageGpuAvailable()) { "Required RTE float32 GPU preparation unavailable" }
                fun rawRun(f: Fixtures, candidate: Boolean, observer: ((DagrEventStageOutput)->Unit)?=null) =
                    pipeline.run(f.pos,f.polarity,f.rgb,block1StaticChannelsMode=true,layer2ShaderMode=6,
                        deepPackedEpilogueMode=128,block1GpuPrepareMode=candidate,observer=observer)
                var guardedCalls=0
                fun run(f: Fixtures,candidate: Boolean,observer: ((DagrEventStageOutput)->Unit)?=null): DagrEventResult {
                    requireState(state(),"audit/warmup call $guardedCalls before candidate=$candidate")
                    val output=rawRun(f,candidate,observer)
                    requireState(state(),"audit/warmup call $guardedCalls after candidate=$candidate")
                    guardedCalls++
                    return output
                }
                val audits=JSONArray()
                for(n in listOf(1,31,fixture.polarity.size,257,1)) {
                    val f=Fixtures(fixture.pos.copyOf(n*3),fixture.polarity.copyOf(n),fixture.features)
                    val source=linkedMapOf<String,DagrEventStageOutput>()
                    val originalRawEdges=IntArray(2*n*16);val originalRawCounts=IntArray(n)
                    val a=run(f,false) { stage ->
                        source[stage.stage]=stage.copy(values=stage.values.copyOf(),
                            positions=stage.positions.copyOf(),edges=stage.edges?.copyOf(),clusterCounts=stage.clusterCounts?.copyOf())
                        if(stage.stage=="block1") check(DagrGraphNative.copyGraphRaw(n,originalRawEdges,originalRawCounts)) { DagrGraphNative.lastError() }
                    }
                    val packed=direct(n*19*4); val intPos=direct(n*3*4)
                    DagrImageNative.prepareBlock1Direct(f.features[0].values,f.pos,f.polarity,packed,intPos)
                    val expected=FloatArray(n*19);packed.asFloatBuffer().get(expected)
                    var observedInput=false; val before=DagrGraphNative.block1ImageGpuStats()
                    val b=run(f,true) { stage ->
                        val old=source.getValue(stage.stage);bits(old.values,stage.values,"n=$n ${stage.stage}")
                        require(old.edges.contentEquals(stage.edges)) { "${stage.stage} edges changed" }
                        require(old.clusterCounts.contentEquals(stage.clusterCounts)) { "${stage.stage} memberships changed" }
                        var maximum=0.0;var scale=1.0
                        for(i in old.positions.indices) { maximum=maxOf(maximum,abs(old.positions[i].toDouble()-stage.positions[i]));scale=maxOf(scale,abs(old.positions[i].toDouble())) }
                        require(maximum/scale<=1e-4) { "${stage.stage} pooled positions exceed existing bound" }
                        if(stage.stage=="block1") {
                            val actualRawEdges=IntArray(2*n*16);val actualRawCounts=IntArray(n)
                            check(DagrGraphNative.copyGraphRaw(n,actualRawEdges,actualRawCounts)) { DagrGraphNative.lastError() }
                            check(originalRawEdges.contentEquals(actualRawEdges)) { "block1 original ordered neighbor slots changed at n=$n" }
                            check(originalRawCounts.contentEquals(actualRawCounts)) { "block1 original neighbor counts changed at n=$n" }
                            val actual=FloatArray(n*19)
                            check(DagrGraphNative.copyBlock1PreparedInput(n,actual)) { DagrGraphNative.lastError() }
                            bits(expected,actual,"GPU packed input n=$n");observedInput=true
                        }
                    }
                    check(observedInput)
                    val after=DagrGraphNative.block1ImageGpuStats()
                    check(after[0]-before[0]==1L) { "Expected actual GPU sampler invocation; fallback=${pipeline.block1GpuPrepareLastMask}" }
                    heads(a.heads,b.heads,"n=$n")
                    audits.put(JSONObject().put("nodes",n).put("packedInputBitsMatch",true).put("allStagesAndHeadsMatch",true)
                        .put("block1RawSlotsAndCountsMatch",true).put("block1RawEdgeWordsCompared",originalRawEdges.size)
                        .put("block1RawCountsCompared",originalRawCounts.size))
                }
                // Normal arithmetic case with signed-zero coordinate; copying x/y must keep their bits.
                val signed=Fixtures(floatArrayOf(-0f,0f,.5f),floatArrayOf(1f),fixture.features)
                val signedExpected=direct(19*4);DagrImageNative.prepareBlock1Direct(fixture.features[0].values,signed.pos,signed.polarity,signedExpected,direct(12))
                run(signed,true) { stage -> if(stage.stage=="block1") {
                    val actual=FloatArray(19);check(DagrGraphNative.copyBlock1PreparedInput(1,actual));
                    val expected=FloatArray(19);signedExpected.asFloatBuffer().get(expected);bits(expected,actual,"signed-zero coordinates") } }
                val fallbackFeatures=fixture.features.toMutableList()
                val modified=fallbackFeatures[0].values.copyOf();modified[0]=Float.MIN_VALUE
                fallbackFeatures[0]=fallbackFeatures[0].copy(values=modified)
                val fallback=Fixtures(fixture.pos.copyOf(31*3),fixture.polarity.copyOf(31),fallbackFeatures)
                val fa=run(fallback,false);val usageBefore=DagrGraphNative.block1ImageGpuStats()[0]
                val fb=run(fallback,true)
                check(DagrGraphNative.block1ImageGpuStats()[0]==usageBefore && pipeline.block1GpuPrepareLastMask and 2 != 0)
                heads(fa.heads,fb.heads,"subnormal fallback")
                val warmups=(args.getString("dagrGpuPrepareWarmups")?:"8").toInt()
                val samples=(args.getString("dagrGpuPrepareSamples")?:"20").toInt()
                val first=args.getString("dagrGpuPrepareFirst")?:"baseline"
                require(warmups in 1..30 && samples in 2..100 && first in listOf("baseline","candidate"))
                report.put("audits",audits).put("warmupCount",warmups).put("sampleCount",samples).put("firstArm",first)
                report.put("phase","warmups");file.writeText(report.toString(2))
                repeat(warmups) { if(first=="baseline") { run(fixture,false);run(fixture,true) } else { run(fixture,true);run(fixture,false) } }
                report.put("guardedAuditAndWarmupCalls",guardedCalls).put("phase","buffered_pairs")
                file.writeText(report.toString(2))
                data class Sample(val candidate: Boolean,val wallNs: Long,val cpuNs: Long,val before: State,val after: State,val result: DagrEventResult)
                val buffered=ArrayList<Sample>(samples*2)
                val startUsage=DagrGraphNative.block1ImageGpuStats()
                fun measured(candidate: Boolean) {
                    val index=buffered.size
                    val before=state();requireState(before,"measured $index before candidate=$candidate")
                    val cpu=Debug.threadCpuTimeNanos();val start=System.nanoTime()
                    val output=rawRun(fixture,candidate)
                    val finish=System.nanoTime();val cpuFinish=Debug.threadCpuTimeNanos();val after=state()
                    buffered.add(Sample(candidate,finish-start,cpuFinish-cpu,before,after,output))
                    requireState(after,"measured $index after candidate=$candidate")
                }
                repeat(samples) { pair -> val candidateFirst=(pair%2==0)==(first=="candidate")
                    measured(candidateFirst);measured(!candidateFirst) }
                val endUsage=DagrGraphNative.block1ImageGpuStats()
                check(endUsage[0]-startUsage[0]==samples.toLong()) { "GPU sampler did not execute once per candidate" }
                check(endUsage[1]-startUsage[1]==samples.toLong()*fixture.polarity.size)
                val ownedArrays=IdentityHashMap<FloatArray,String>()
                val ownedTimingLists=IdentityHashMap<List<DagrEventTiming>,Int>()
                buffered.forEachIndexed { i,s ->
                    check(ownedTimingLists.put(s.result.timings,i)==null) { "Timing lists alias across buffered runs" }
                    s.result.heads.forEachIndexed { h,head -> listOf(head.cls,head.reg,head.obj).forEachIndexed { c,values ->
                        val label="run$i head$h tensor$c"
                        check(ownedArrays.put(values,label)==null) { "Head output arrays alias across buffered runs: $label" }
                    } }
                }
                report.put("bufferedOutputArraysIndependent",true).put("outputArrayIdentitiesChecked",ownedArrays.size)
                    .put("bufferedTimingListsIndependent",true)
                val rows=JSONArray()
                for(i in buffered.indices step 2) {
                    val firstSample=buffered[i];val secondSample=buffered[i+1]
                    heads(firstSample.result.heads,secondSample.result.heads,"paired $i")
                    val pair=JSONObject().put("index",i/2).put("order",if(firstSample.candidate) "candidate,baseline" else "baseline,candidate")
                    for(s in listOf(firstSample,secondSample)) pair.put(if(s.candidate) "candidate" else "baseline",
                        JSONObject().put("callerWallNs",s.wallNs).put("callerCpuNs",s.cpuNs).put("pipelineWallNs",s.result.wallNs)
                            .put("gpuNs",s.result.gpuNs).put("thermalBefore",s.before.thermal).put("thermalAfter",s.after.thermal)
                            .put("foregroundBefore",s.before.json()).put("foregroundAfter",s.after.json())
                            .put("stages",JSONArray(s.result.timings.map { t -> JSONObject().put("stage",t.stage).put("wallNs",t.wallNs)
                                .put("gpuNs",t.gpuNs).put("prepareNs",t.prepareNs).put("dispatchWallNs",t.dispatchWallNs).put("readbackNs",t.readbackNs) })))
                    rows.put(pair)
                }
                report.put("samples",rows).put("gpuSamplerCalls",endUsage[0]-startUsage[0])
                    .put("gpuSamplerNodes",endUsage[1]-startUsage[1]).put("lastLogicalGpuInputBytes",endUsage[2])
                    .put("thermalGatePassed",buffered.all { it.before.thermal<3 && it.after.thermal<3 }).put("allPairedHeadsBitExact",true)
                    .put("status","completed")
            }
            val finalState=state();report.put("foregroundAfter",finalState.json());requireState(finalState,"final")
        } catch(t: Throwable) { failure=t;report.put("status","failed").put("failure",t.toString()) }
        finally { file.writeText(report.toString(2));println("DAGR_BLOCK1_GPU_PREP_JSON $report") }
        if(failure!=null) throw AssertionError("GPU block1 preparation experiment failed: $file",failure)
    }
}
